#include "kernel.hpp"
#include "kernel_impl.hpp"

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
namespace {

struct ScalarSimd {
    static constexpr size_t width = 1;
    static constexpr size_t tile_paths = 1;

    struct Vec {
        double v;
        Vec operator+(Vec o) const noexcept { return {v + o.v}; }
        Vec operator-(Vec o) const noexcept { return {v - o.v}; }
        Vec operator*(Vec o) const noexcept { return {v * o.v}; }
        Vec operator/(Vec o) const noexcept { return {v / o.v}; }
    };

    struct KeySchedule {
        uint32_t k0;
        uint32_t k1;
    };

    static KeySchedule make_keys(uint64_t seed) noexcept {
        return {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    }
    static Vec zero() noexcept { return {0.0}; }
    static Vec splat(double x) noexcept { return {x}; }
    static Vec load(const double* p) noexcept { return {*p}; }
    static void store(double* p, Vec x) noexcept { *p = x.v; }
    static void storeu(double* p, Vec x) noexcept { *p = x.v; }
    static Vec gather_strided(const double* p, size_t) noexcept { return {*p}; }
    static Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {a.v * b.v + c.v}; }
    static Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {c.v - a.v * b.v}; }
    static Vec max(Vec a, Vec b) noexcept { return {a.v > b.v ? a.v : b.v}; }
    static Vec exp(Vec a) noexcept { return {std::exp(a.v)}; }
    static double hsum(Vec a) noexcept { return a.v; }

    static void generate_uniform_pair(
        const KeySchedule& ks, uint64_t obs, uint32_t pair_idx, uint32_t stream_tag,
        double* u_e, double* u_o) noexcept {
        const auto r = philox4x32_10(
            static_cast<uint32_t>(obs), static_cast<uint32_t>(obs >> 32),
            pair_idx, stream_tag, ks.k0, ks.k1);
        u_e[0] = u32_pair_to_uniform01(r[0], r[1]);
        u_o[0] = u32_pair_to_uniform01(r[2], r[3]);
    }

    static void inv_norm_tile(const double* u, double* z) noexcept {
        z[0] = inv_norm_cdf_scalar(u[0]);
    }
};

template <typename Fn>
void parallel_for_chunks(uint64_t num_chunks, int threads, Fn&& fn) {
    const int n_threads = static_cast<int>(
        std::min<uint64_t>(static_cast<uint64_t>(std::max(threads, 1)), num_chunks));
    if (n_threads <= 1) {
        for (uint64_t c = 0; c < num_chunks; ++c) fn(c);
        return;
    }
    std::atomic<uint64_t> next_chunk{0};
    auto worker = [&]() {
        for (;;) {
            const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= num_chunks) break;
            fn(c);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads - 1));
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

}  // namespace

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

    const double drift = rate - dividend - 0.5 * volatility * volatility;
    double prev = 0.0;
    double max_abs_drift_t = 0.0;
    for (size_t j = 0; j < s.n_fixings; ++j) {
        const double t = fixing_times[j];
        const double dt = t - prev;
        s.drift_dt[j] = drift * dt;
        s.vol_sqrt_dt[j] = volatility * std::sqrt(dt);
        max_abs_drift_t = std::max(max_abs_drift_t, std::fabs(drift * t));
        s.det_level[j] = std::exp(drift * t);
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
    if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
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
    return (ebx & (1u << 5)) != 0;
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

ChunkMoments1D run_price_chunk_scalar(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric) {
    return run_price_chunk_impl<ScalarSimd>(
        sched, method, obs_start, obs_count, seed, coefficient, known_geometric);
}

ChunkMoments2D run_pilot_chunk_scalar(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed) {
    return run_pilot_chunk_impl<ScalarSimd>(sched, obs_start, obs_count, seed);
}

void payoffs_from_shocks_scalar(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom) {
    payoffs_from_shocks_impl<ScalarSimd>(sched, shocks, n_paths, out_arith, out_geom);
}

void inv_norm_cdf_array_scalar(const double* in_u, double* out_z, size_t n) {
    for (size_t i = 0; i < n; ++i) out_z[i] = inv_norm_cdf_scalar(in_u[i]);
}

double benchmark_stages_scalar(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage) {
    return benchmark_stages_impl<ScalarSimd>(n_paths, n_fixings, seed, stage);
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
    std::vector<ChunkMoments1D> chunks(static_cast<size_t>(num_chunks));

    parallel_for_chunks(num_chunks, threads, [&](uint64_t c) {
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
    });

    ChunkMoments1D total;
    for (uint64_t c = 0; c < num_chunks; ++c) merge_1d(total, chunks[static_cast<size_t>(c)]);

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
    std::vector<ChunkMoments2D> chunks(static_cast<size_t>(num_chunks));

    parallel_for_chunks(num_chunks, threads, [&](uint64_t c) {
        const uint64_t start = c * step;
        const uint64_t count = std::min(step, pilot_paths - start);
#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
        if (active == Backend::Avx2) {
            chunks[static_cast<size_t>(c)] = run_pilot_chunk_avx2(sched, start, count, seed);
            return;
        }
#endif
        chunks[static_cast<size_t>(c)] = run_pilot_chunk_scalar(sched, start, count, seed);
    });

    ChunkMoments2D total;
    for (uint64_t c = 0; c < num_chunks; ++c) merge_2d(total, chunks[static_cast<size_t>(c)]);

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
