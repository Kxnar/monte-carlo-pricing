#include "kernel.hpp"
#include "inv_norm.hpp"
#include "philox.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#include <intrin.h>
#elif (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace mcpricing {

PrecomputedSchedule build_schedule(
    double spot, double rate, double dividend, double volatility,
    double strike, double maturity, const std::vector<double>& fixing_times) {
    PrecomputedSchedule s;
    s.spot = spot;
    s.strike = strike;
    s.discount = std::exp(-rate * maturity);
    s.n_fixings = fixing_times.size();
    s.inv_m = 1.0 / static_cast<double>(s.n_fixings);
    s.strike_scaled = strike * static_cast<double>(s.n_fixings) / spot;
    s.disc_spot_inv_m = s.discount * spot * s.inv_m;

    s.drift_dt.resize(s.n_fixings);
    s.vol_sqrt_dt.resize(s.n_fixings);
    s.det_level.resize(s.n_fixings);
    s.log_drift_t.resize(s.n_fixings);

    const double drift = rate - dividend - 0.5 * volatility * volatility;
    const double log_spot = std::log(spot);
    double prev = 0.0;
    double max_abs_drift_t = 0.0;
    for (size_t j = 0; j < s.n_fixings; ++j) {
        const double t = fixing_times[j];
        const double dt = t - prev;
        s.drift_dt[j] = drift * dt;
        s.vol_sqrt_dt[j] = volatility * std::sqrt(dt);
        max_abs_drift_t = std::max(max_abs_drift_t, std::fabs(drift * t));
        s.det_level[j] = std::exp(drift * t);
        s.log_drift_t[j] = log_spot + drift * t;
        prev = t;
    }
    s.safe_antithetic_recip = (max_abs_drift_t < 300.0) && (volatility * std::sqrt(maturity) < 30.0);
    return s;
}

bool cpu_supports_avx2_fma() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx     = (info[2] & (1 << 28)) != 0;
    const bool fma     = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    return avx2;
#elif (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx     = (ecx & (1u << 28)) != 0;
    const bool fma     = (ecx & (1u << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool avx2 = (ebx & (1u << 5)) != 0;
    return avx2;
#else
    return false;
#endif
}

bool has_avx2_compiled() noexcept {
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
    return true;
#else
    return false;
#endif
}

Backend resolve_backend(Backend requested) {
    if (requested == Backend::Scalar) return Backend::Scalar;
    const bool can_avx2 = has_avx2_compiled() && cpu_supports_avx2_fma();
    if (requested == Backend::Avx2) {
        if (!can_avx2) {
            throw std::runtime_error("AVX2 backend requested but not available on this build/CPU.");
        }
        return Backend::Avx2;
    }
    return can_avx2 ? Backend::Avx2 : Backend::Scalar;
}

const char* backend_name(Backend b) noexcept {
    switch (b) {
        case Backend::Scalar: return "scalar";
        case Backend::Avx2: return "avx2";
        default: return "auto";
    }
}

namespace {

inline ChunkMoments1D summarize_1d(const double* values, size_t n) noexcept {
    ChunkMoments1D out;
    out.n = static_cast<uint64_t>(n);
    if (n == 0) return out;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += values[i];
    const double mean = sum / static_cast<double>(n);
    double m2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = values[i] - mean;
        m2 += d * d;
    }
    out.mean = mean;
    out.m2 = m2;
    return out;
}

inline ChunkMoments2D summarize_2d(const double* xs, const double* ys, size_t n) noexcept {
    ChunkMoments2D out;
    out.n = static_cast<uint64_t>(n);
    if (n == 0) return out;
    double sx = 0.0;
    double sy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sx += xs[i];
        sy += ys[i];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    const double mx = sx * inv_n;
    const double my = sy * inv_n;
    double m2_yy = 0.0;
    double m2_xy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = xs[i] - mx;
        const double dy = ys[i] - my;
        m2_yy += dy * dy;
        m2_xy += dx * dy;
    }
    out.mean_x = mx;
    out.mean_y = my;
    out.m2_yy = m2_yy;
    out.m2_xy = m2_xy;
    return out;
}

}  // namespace

ChunkMoments1D run_price_chunk_scalar(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric) {
    const uint32_t k0 = static_cast<uint32_t>(seed);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();

    std::vector<double> values(static_cast<size_t>(obs_count));

    for (uint64_t idx = 0; idx < obs_count; ++idx) {
        const uint64_t obs = obs_start + idx;
        const uint32_t c0 = static_cast<uint32_t>(obs);
        const uint32_t c1 = static_cast<uint32_t>(obs >> 32);

        if (method == Method::IID) {
            double log_rel = 0.0;
            double arith_sum = 0.0;
            for (size_t j = 0; j < m; j += 2) {
                const auto r = philox4x32_10(c0, c1, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, k0, k1);
                const double z0 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[0], r[1]));
                log_rel += drift_dt[j] + vol_sqrt_dt[j] * z0;
                arith_sum += std::exp(log_rel);
                if (j + 1 < m) {
                    const double z1 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[2], r[3]));
                    log_rel += drift_dt[j + 1] + vol_sqrt_dt[j + 1] * z1;
                    arith_sum += std::exp(log_rel);
                }
            }
            const double diff = sched.strike_scaled - arith_sum;
            values[static_cast<size_t>(idx)] = (diff > 0.0) ? (sched.disc_spot_inv_m * diff) : 0.0;
        } else if (method == Method::Antithetic) {
            double log_pos = 0.0;
            double log_neg = 0.0;
            double arith_pos = 0.0;
            double arith_neg = 0.0;
            for (size_t j = 0; j < m; j += 2) {
                const auto r = philox4x32_10(c0, c1, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, k0, k1);
                const double z0 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[0], r[1]));
                const double w0 = vol_sqrt_dt[j] * z0;
                log_pos += drift_dt[j] + w0;
                log_neg += drift_dt[j] - w0;
                arith_pos += std::exp(log_pos);
                arith_neg += std::exp(log_neg);
                if (j + 1 < m) {
                    const double z1 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[2], r[3]));
                    const double w1 = vol_sqrt_dt[j + 1] * z1;
                    log_pos += drift_dt[j + 1] + w1;
                    log_neg += drift_dt[j + 1] - w1;
                    arith_pos += std::exp(log_pos);
                    arith_neg += std::exp(log_neg);
                }
            }
            const double dp = sched.strike_scaled - arith_pos;
            const double dn = sched.strike_scaled - arith_neg;
            const double pp = (dp > 0.0) ? (sched.disc_spot_inv_m * dp) : 0.0;
            const double pn = (dn > 0.0) ? (sched.disc_spot_inv_m * dn) : 0.0;
            values[static_cast<size_t>(idx)] = 0.5 * (pp + pn);
        } else {
            double log_rel = 0.0;
            double arith_sum = 0.0;
            double log_sum = 0.0;
            for (size_t j = 0; j < m; j += 2) {
                const auto r = philox4x32_10(c0, c1, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, k0, k1);
                const double z0 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[0], r[1]));
                log_rel += drift_dt[j] + vol_sqrt_dt[j] * z0;
                arith_sum += std::exp(log_rel);
                log_sum += log_rel;
                if (j + 1 < m) {
                    const double z1 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[2], r[3]));
                    log_rel += drift_dt[j + 1] + vol_sqrt_dt[j + 1] * z1;
                    arith_sum += std::exp(log_rel);
                    log_sum += log_rel;
                }
            }
            const double da = sched.strike_scaled - arith_sum;
            const double pa = (da > 0.0) ? (sched.disc_spot_inv_m * da) : 0.0;
            const double geom_avg = sched.spot * std::exp(log_sum * sched.inv_m);
            const double dg = sched.strike - geom_avg;
            const double pg = (dg > 0.0) ? (sched.discount * dg) : 0.0;
            values[static_cast<size_t>(idx)] = pa - coefficient * (pg - known_geometric);
        }
    }
    return summarize_1d(values.data(), values.size());
}

ChunkMoments2D run_pilot_chunk_scalar(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed) {
    const uint32_t k0 = static_cast<uint32_t>(seed);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();

    std::vector<double> xs(static_cast<size_t>(obs_count));
    std::vector<double> ys(static_cast<size_t>(obs_count));

    for (uint64_t idx = 0; idx < obs_count; ++idx) {
        const uint64_t obs = obs_start + idx;
        const uint32_t c0 = static_cast<uint32_t>(obs);
        const uint32_t c1 = static_cast<uint32_t>(obs >> 32);

        double log_rel = 0.0;
        double arith_sum = 0.0;
        double log_sum = 0.0;
        for (size_t j = 0; j < m; j += 2) {
            const auto r = philox4x32_10(c0, c1, static_cast<uint32_t>(j >> 1), STREAM_PILOT, k0, k1);
            const double z0 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[0], r[1]));
            log_rel += drift_dt[j] + vol_sqrt_dt[j] * z0;
            arith_sum += std::exp(log_rel);
            log_sum += log_rel;
            if (j + 1 < m) {
                const double z1 = inv_norm_cdf_scalar(u32_pair_to_uniform01(r[2], r[3]));
                log_rel += drift_dt[j + 1] + vol_sqrt_dt[j + 1] * z1;
                arith_sum += std::exp(log_rel);
                log_sum += log_rel;
            }
        }
        const double da = sched.strike_scaled - arith_sum;
        xs[static_cast<size_t>(idx)] = (da > 0.0) ? (sched.disc_spot_inv_m * da) : 0.0;
        const double geom_avg = sched.spot * std::exp(log_sum * sched.inv_m);
        const double dg = sched.strike - geom_avg;
        ys[static_cast<size_t>(idx)] = (dg > 0.0) ? (sched.discount * dg) : 0.0;
    }
    return summarize_2d(xs.data(), ys.data(), xs.size());
}

void payoffs_from_shocks_scalar(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom) {
    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();

    for (size_t i = 0; i < n_paths; ++i) {
        const double* row = shocks + i * m;
        double log_rel = 0.0;
        double arith_sum = 0.0;
        double log_sum = 0.0;
        for (size_t j = 0; j < m; ++j) {
            log_rel += drift_dt[j] + vol_sqrt_dt[j] * row[j];
            arith_sum += std::exp(log_rel);
            log_sum += log_rel;
        }
        const double da = sched.strike_scaled - arith_sum;
        out_arith[i] = (da > 0.0) ? (sched.disc_spot_inv_m * da) : 0.0;
        const double geom_avg = sched.spot * std::exp(log_sum * sched.inv_m);
        const double dg = sched.strike - geom_avg;
        out_geom[i] = (dg > 0.0) ? (sched.discount * dg) : 0.0;
    }
}

void inv_norm_cdf_array_scalar(const double* in_u, double* out_z, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out_z[i] = inv_norm_cdf_scalar(in_u[i]);
    }
}

double benchmark_stages_scalar(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage) {
    const uint32_t k0 = static_cast<uint32_t>(seed);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    double sink = 0.0;
    if (stage == 0) {
        for (uint64_t obs = 0; obs < n_paths; ++obs) {
            const uint32_t c0 = static_cast<uint32_t>(obs);
            const uint32_t c1 = static_cast<uint32_t>(obs >> 32);
            for (size_t j = 0; j < n_fixings; j += 2) {
                const auto r = philox4x32_10(c0, c1, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, k0, k1);
                sink += u32_pair_to_uniform01(r[0], r[1]);
                if (j + 1 < n_fixings) sink += u32_pair_to_uniform01(r[2], r[3]);
            }
        }
    } else if (stage == 1) {
        for (uint64_t obs = 0; obs < n_paths; ++obs) {
            const uint32_t c0 = static_cast<uint32_t>(obs);
            const uint32_t c1 = static_cast<uint32_t>(obs >> 32);
            for (size_t j = 0; j < n_fixings; j += 2) {
                const auto r = philox4x32_10(c0, c1, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, k0, k1);
                sink += inv_norm_cdf_scalar(u32_pair_to_uniform01(r[0], r[1]));
                if (j + 1 < n_fixings) sink += inv_norm_cdf_scalar(u32_pair_to_uniform01(r[2], r[3]));
            }
        }
    } else {
        for (uint64_t obs = 0; obs < n_paths; ++obs) {
            double x = -0.3 + 0.6 * static_cast<double>(obs & 1023) / 1024.0;
            for (size_t j = 0; j < n_fixings; ++j) {
                sink += std::exp(x);
                x += 0.001;
            }
        }
    }
    return sink;
}

EstimateResult price_asian_native(
    const PrecomputedSchedule& sched, Method method,
    uint64_t n_paths, uint64_t seed,
    double coefficient, double known_geometric,
    int threads, uint64_t chunk_obs, Backend backend) {
    const Backend active = resolve_backend(backend);
    const uint64_t independent = (method == Method::Antithetic) ? (n_paths / 2) : n_paths;
    const uint64_t step = (chunk_obs == 0) ? DEFAULT_CHUNK_OBS : chunk_obs;
    const uint64_t num_chunks = (independent + step - 1) / step;
    const int n_threads = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(std::max(threads, 1)), num_chunks));

    std::vector<ChunkMoments1D> chunks(static_cast<size_t>(num_chunks));

    auto run_chunk = [&](uint64_t c) {
        const uint64_t start = c * step;
        const uint64_t count = std::min(step, independent - start);
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
        if (active == Backend::Avx2) {
            chunks[static_cast<size_t>(c)] = run_price_chunk_avx2(
                sched, method, start, count, seed, coefficient, known_geometric);
            return;
        }
#endif
        chunks[static_cast<size_t>(c)] = run_price_chunk_scalar(
            sched, method, start, count, seed, coefficient, known_geometric);
    };

    if (n_threads <= 1) {
        for (uint64_t c = 0; c < num_chunks; ++c) run_chunk(c);
    } else {
        std::atomic<uint64_t> next_chunk{0};
        auto worker = [&]() {
            for (;;) {
                const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= num_chunks) break;
                run_chunk(c);
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }

    ChunkMoments1D total;
    for (uint64_t c = 0; c < num_chunks; ++c) {
        merge_1d(total, chunks[static_cast<size_t>(c)]);
    }

    const double var = (total.n > 1) ? (total.m2 / static_cast<double>(total.n - 1)) : 0.0;
    const double se = std::sqrt(std::max(var, 0.0) / static_cast<double>(total.n));
    return {total.mean, se, total.n};
}

PilotResult fit_control_native(
    const PrecomputedSchedule& sched,
    uint64_t pilot_paths, uint64_t seed,
    int threads, uint64_t chunk_obs, Backend backend) {
    const Backend active = resolve_backend(backend);
    const uint64_t step = (chunk_obs == 0) ? DEFAULT_CHUNK_OBS : chunk_obs;
    const uint64_t num_chunks = (pilot_paths + step - 1) / step;
    const int n_threads = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(std::max(threads, 1)), num_chunks));

    std::vector<ChunkMoments2D> chunks(static_cast<size_t>(num_chunks));

    auto run_chunk = [&](uint64_t c) {
        const uint64_t start = c * step;
        const uint64_t count = std::min(step, pilot_paths - start);
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
        if (active == Backend::Avx2) {
            chunks[static_cast<size_t>(c)] = run_pilot_chunk_avx2(sched, start, count, seed);
            return;
        }
#endif
        chunks[static_cast<size_t>(c)] = run_pilot_chunk_scalar(sched, start, count, seed);
    };

    if (n_threads <= 1) {
        for (uint64_t c = 0; c < num_chunks; ++c) run_chunk(c);
    } else {
        std::atomic<uint64_t> next_chunk{0};
        auto worker = [&]() {
            for (;;) {
                const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= num_chunks) break;
                run_chunk(c);
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }

    ChunkMoments2D total;
    for (uint64_t c = 0; c < num_chunks; ++c) {
        merge_2d(total, chunks[static_cast<size_t>(c)]);
    }

    const double denom = static_cast<double>(total.n - 1);
    const double cov = total.m2_xy / denom;
    const double var = total.m2_yy / denom;
    const double coeff = (var > 0.0) ? (cov / var) : 0.0;
    return {cov, var, coeff};
}

void payoffs_from_shocks_native(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom, Backend backend) {
    const Backend active = resolve_backend(backend);
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
    if (active == Backend::Avx2) {
        payoffs_from_shocks_avx2(sched, shocks, n_paths, out_arith, out_geom);
        return;
    }
#endif
    payoffs_from_shocks_scalar(sched, shocks, n_paths, out_arith, out_geom);
}

void inv_norm_cdf_array_native(
    const double* in_u, double* out_z, size_t n, Backend backend) {
    const Backend active = resolve_backend(backend);
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
    if (active == Backend::Avx2) {
        inv_norm_cdf_array_avx2(in_u, out_z, n);
        return;
    }
#endif
    inv_norm_cdf_array_scalar(in_u, out_z, n);
}

double benchmark_stages_native(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage, Backend backend) {
    const Backend active = resolve_backend(backend);
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
    if (active == Backend::Avx2) {
        return benchmark_stages_avx2(n_paths, n_fixings, seed, stage);
    }
#endif
    return benchmark_stages_scalar(n_paths, n_fixings, seed, stage);
}

}  // namespace mcpricing
