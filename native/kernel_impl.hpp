#pragma once

#include "kernel.hpp"
#include "inv_norm.hpp"
#include "philox.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mcpricing {

// Shared path step instantiated for both Scalar (tile=1, width=1) and AVX2 (tile=64, width=4).
template <typename Simd, bool TrackLogSum, bool Antithetic, bool AntitheticRecip>
inline void step_tile(
    const double* z, double drift, double vol, double det,
    double* s_a, double* s_b, double* s_c, double* s_d) noexcept {
    using V = typename Simd::Vec;
    constexpr size_t W = Simd::width;
    constexpr size_t T = Simd::tile_paths;
    const V v = Simd::splat(vol);

    if constexpr (Antithetic && AntitheticRecip) {
        const V d = Simd::splat(det);
        if constexpr (T >= 2 * W) {
            for (size_t i = 0; i < T; i += 2 * W) {
                const size_t j = i + W;
                const V w0 = Simd::fmadd(v, Simd::load(z + i), Simd::load(s_a + i));
                const V w1 = Simd::fmadd(v, Simd::load(z + j), Simd::load(s_a + j));
                Simd::store(s_a + i, w0);
                Simd::store(s_a + j, w1);
                const V y0 = Simd::exp(w0);
                const V y1 = Simd::exp(w1);
                Simd::store(s_b + i, Simd::fmadd(d, y0, Simd::load(s_b + i)));
                Simd::store(s_b + j, Simd::fmadd(d, y1, Simd::load(s_b + j)));
                // Montgomery paired reciprocal: one division yields both det/y0 and det/y1.
                const V inv = d / (y0 * y1);
                Simd::store(s_c + i, Simd::fmadd(y1, inv, Simd::load(s_c + i)));
                Simd::store(s_c + j, Simd::fmadd(y0, inv, Simd::load(s_c + j)));
            }
        } else {
            for (size_t i = 0; i < T; i += W) {
                const V w = Simd::fmadd(v, Simd::load(z + i), Simd::load(s_a + i));
                Simd::store(s_a + i, w);
                const V y = Simd::exp(w);
                Simd::store(s_b + i, Simd::fmadd(d, y, Simd::load(s_b + i)));
                Simd::store(s_c + i, Simd::load(s_c + i) + d / y);
            }
        }
    } else if constexpr (Antithetic) {
        const V d = Simd::splat(drift);
        for (size_t i = 0; i < T; i += W) {
            const V dw = v * Simd::load(z + i);
            const V lp = Simd::load(s_a + i) + (d + dw);
            const V ln = Simd::load(s_d + i) + (d - dw);
            Simd::store(s_a + i, lp);
            Simd::store(s_d + i, ln);
            Simd::store(s_b + i, Simd::load(s_b + i) + Simd::exp(lp));
            Simd::store(s_c + i, Simd::load(s_c + i) + Simd::exp(ln));
        }
    } else {
        const V d = Simd::splat(drift);
        if constexpr (T >= 2 * W) {
            for (size_t i = 0; i < T; i += 2 * W) {
                const size_t j = i + W;
                const V l0 = Simd::load(s_a + i) + Simd::fmadd(v, Simd::load(z + i), d);
                const V l1 = Simd::load(s_a + j) + Simd::fmadd(v, Simd::load(z + j), d);
                Simd::store(s_a + i, l0);
                Simd::store(s_a + j, l1);
                if constexpr (TrackLogSum) {
                    Simd::store(s_c + i, Simd::load(s_c + i) + l0);
                    Simd::store(s_c + j, Simd::load(s_c + j) + l1);
                }
                Simd::store(s_b + i, Simd::load(s_b + i) + Simd::exp(l0));
                Simd::store(s_b + j, Simd::load(s_b + j) + Simd::exp(l1));
            }
        } else {
            for (size_t i = 0; i < T; i += W) {
                const V l = Simd::load(s_a + i) + Simd::fmadd(v, Simd::load(z + i), d);
                Simd::store(s_a + i, l);
                if constexpr (TrackLogSum) {
                    Simd::store(s_c + i, Simd::load(s_c + i) + l);
                }
                Simd::store(s_b + i, Simd::load(s_b + i) + Simd::exp(l));
            }
        }
    }
}

template <typename Simd, bool TrackLogSum, bool Antithetic, bool AntitheticRecip>
inline void simulate_tile(
    const PrecomputedSchedule& sched, const typename Simd::KeySchedule& ks,
    uint64_t obs_base, uint32_t stream_tag,
    double* u_e, double* u_o, double* z_buf,
    double* s_a, double* s_b, double* s_c, double* s_d) noexcept {
    constexpr size_t W = Simd::width;
    constexpr size_t T = Simd::tile_paths;
    const auto zero = Simd::zero();

    for (size_t i = 0; i < T; i += W) {
        Simd::store(s_a + i, zero);
        Simd::store(s_b + i, zero);
        if constexpr (TrackLogSum || Antithetic) Simd::store(s_c + i, zero);
        if constexpr (Antithetic && !AntitheticRecip) Simd::store(s_d + i, zero);
    }

    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();
    const double* det_level = sched.det_level.data();

    for (size_t j = 0; j < m; j += 2) {
        Simd::generate_uniform_pair(ks, obs_base, static_cast<uint32_t>(j >> 1), stream_tag, u_e, u_o);
        Simd::inv_norm_tile(u_e, z_buf);
        step_tile<Simd, TrackLogSum, Antithetic, AntitheticRecip>(
            z_buf, drift_dt[j], vol_sqrt_dt[j], det_level[j], s_a, s_b, s_c, s_d);
        if (j + 1 < m) {
            Simd::inv_norm_tile(u_o, z_buf);
            step_tile<Simd, TrackLogSum, Antithetic, AntitheticRecip>(
                z_buf, drift_dt[j + 1], vol_sqrt_dt[j + 1], det_level[j + 1], s_a, s_b, s_c, s_d);
        }
    }
}

template <typename Simd, Method M>
inline ChunkMoments1D run_price_method_impl(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric) {
    using V = typename Simd::Vec;
    constexpr size_t W = Simd::width;
    constexpr size_t T = Simd::tile_paths;

    const auto ks = Simd::make_keys(seed);
    const V zero = Simd::zero();
    const V k_scaled = Simd::splat(sched.strike_scaled);
    const V disc_spot_inv_m = Simd::splat(sched.disc_spot_inv_m);

    alignas(32) double stack_values[DEFAULT_CHUNK_OBS];
    std::vector<double> heap_values;
    double* values = stack_values;
    if (obs_count > DEFAULT_CHUNK_OBS) {
        heap_values.resize(static_cast<size_t>(obs_count));
        values = heap_values.data();
    }

    alignas(32) double u_e[T], u_o[T], z_buf[T];
    alignas(32) double s_a[T], s_b[T], s_c[T], s_d[T];

    uint64_t idx = 0;
    for (; idx + T <= obs_count; idx += T) {
        if constexpr (M == Method::IID) {
            simulate_tile<Simd, false, false, false>(
                sched, ks, obs_start + idx, STREAM_PRODUCTION, u_e, u_o, z_buf, s_a, s_b, s_c, s_d);
            for (size_t i = 0; i < T; i += W) {
                const V pay = Simd::max(k_scaled - Simd::load(s_b + i), zero) * disc_spot_inv_m;
                Simd::storeu(values + idx + i, pay);
            }
        } else if constexpr (M == Method::Antithetic) {
            if (sched.safe_antithetic_recip) {
                simulate_tile<Simd, false, true, true>(
                    sched, ks, obs_start + idx, STREAM_PRODUCTION, u_e, u_o, z_buf, s_a, s_b, s_c, s_d);
            } else {
                simulate_tile<Simd, false, true, false>(
                    sched, ks, obs_start + idx, STREAM_PRODUCTION, u_e, u_o, z_buf, s_a, s_b, s_c, s_d);
            }
            const V half_disc = Simd::splat(0.5 * sched.disc_spot_inv_m);
            for (size_t i = 0; i < T; i += W) {
                const V p = Simd::max(k_scaled - Simd::load(s_b + i), zero) +
                            Simd::max(k_scaled - Simd::load(s_c + i), zero);
                Simd::storeu(values + idx + i, p * half_disc);
            }
        } else {
            simulate_tile<Simd, true, false, false>(
                sched, ks, obs_start + idx, STREAM_PRODUCTION, u_e, u_o, z_buf, s_a, s_b, s_c, s_d);
            const V inv_m = Simd::splat(sched.inv_m);
            const V spot = Simd::splat(sched.spot);
            const V strike = Simd::splat(sched.strike);
            const V disc = Simd::splat(sched.discount);
            const V coeff = Simd::splat(coefficient);
            const V known = Simd::splat(known_geometric);
            for (size_t i = 0; i < T; i += W) {
                const V pa = Simd::max(k_scaled - Simd::load(s_b + i), zero) * disc_spot_inv_m;
                const V g = spot * Simd::exp(Simd::load(s_c + i) * inv_m);
                const V pg = Simd::max(strike - g, zero) * disc;
                Simd::storeu(values + idx + i, Simd::fnmadd(coeff, pg - known, pa));
            }
        }
    }

    if constexpr (T > 1) {
        if (idx < obs_count) {
            ChunkMoments1D combined = summarize_1d(values, static_cast<size_t>(idx));
            merge_1d(combined, run_price_chunk_scalar(
                sched, M, obs_start + idx, obs_count - idx, seed, coefficient, known_geometric));
            return combined;
        }
    }
    return summarize_1d(values, static_cast<size_t>(obs_count));
}

template <typename Simd>
inline ChunkMoments1D run_price_chunk_impl(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric) {
    switch (method) {
        case Method::IID:
            return run_price_method_impl<Simd, Method::IID>(
                sched, obs_start, obs_count, seed, coefficient, known_geometric);
        case Method::Antithetic:
            return run_price_method_impl<Simd, Method::Antithetic>(
                sched, obs_start, obs_count, seed, coefficient, known_geometric);
        case Method::GeometricCV:
            return run_price_method_impl<Simd, Method::GeometricCV>(
                sched, obs_start, obs_count, seed, coefficient, known_geometric);
    }
    return {};
}

template <typename Simd>
inline ChunkMoments2D run_pilot_chunk_impl(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed) {
    using V = typename Simd::Vec;
    constexpr size_t W = Simd::width;
    constexpr size_t T = Simd::tile_paths;

    const auto ks = Simd::make_keys(seed);
    const V zero = Simd::zero();
    const V k_scaled = Simd::splat(sched.strike_scaled);
    const V disc_spot_inv_m = Simd::splat(sched.disc_spot_inv_m);
    const V inv_m = Simd::splat(sched.inv_m);
    const V spot = Simd::splat(sched.spot);
    const V strike = Simd::splat(sched.strike);
    const V disc = Simd::splat(sched.discount);

    alignas(32) double stack_xs[DEFAULT_CHUNK_OBS], stack_ys[DEFAULT_CHUNK_OBS];
    std::vector<double> heap_xs, heap_ys;
    double* xs = stack_xs;
    double* ys = stack_ys;
    if (obs_count > DEFAULT_CHUNK_OBS) {
        heap_xs.resize(static_cast<size_t>(obs_count));
        heap_ys.resize(static_cast<size_t>(obs_count));
        xs = heap_xs.data();
        ys = heap_ys.data();
    }

    alignas(32) double u_e[T], u_o[T], z_buf[T];
    alignas(32) double s_a[T], s_b[T], s_c[T], s_d[T];

    uint64_t idx = 0;
    for (; idx + T <= obs_count; idx += T) {
        simulate_tile<Simd, true, false, false>(
            sched, ks, obs_start + idx, STREAM_PILOT, u_e, u_o, z_buf, s_a, s_b, s_c, s_d);
        for (size_t i = 0; i < T; i += W) {
            const V pa = Simd::max(k_scaled - Simd::load(s_b + i), zero) * disc_spot_inv_m;
            const V g = spot * Simd::exp(Simd::load(s_c + i) * inv_m);
            const V pg = Simd::max(strike - g, zero) * disc;
            Simd::storeu(xs + idx + i, pa);
            Simd::storeu(ys + idx + i, pg);
        }
    }

    if constexpr (T > 1) {
        if (idx < obs_count) {
            ChunkMoments2D combined = summarize_2d(xs, ys, static_cast<size_t>(idx));
            merge_2d(combined, run_pilot_chunk_scalar(sched, obs_start + idx, obs_count - idx, seed));
            return combined;
        }
    }
    return summarize_2d(xs, ys, static_cast<size_t>(obs_count));
}

template <typename Simd>
inline void payoffs_from_shocks_impl(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom) {
    using V = typename Simd::Vec;
    constexpr size_t W = Simd::width;

    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();

    const V zero = Simd::zero();
    const V k_scaled = Simd::splat(sched.strike_scaled);
    const V disc_spot_inv_m = Simd::splat(sched.disc_spot_inv_m);
    const V inv_m = Simd::splat(sched.inv_m);
    const V spot = Simd::splat(sched.spot);
    const V strike = Simd::splat(sched.strike);
    const V disc = Simd::splat(sched.discount);

    size_t i = 0;
    for (; i + W <= n_paths; i += W) {
        V log_rel = zero;
        V arith_sum = zero;
        V log_sum = zero;
        for (size_t j = 0; j < m; ++j) {
            const V z = Simd::gather_strided(shocks + i * m + j, m);
            log_rel = log_rel + Simd::fmadd(Simd::splat(vol_sqrt_dt[j]), z, Simd::splat(drift_dt[j]));
            log_sum = log_sum + log_rel;
            arith_sum = arith_sum + Simd::exp(log_rel);
        }
        const V pa = Simd::max(k_scaled - arith_sum, zero) * disc_spot_inv_m;
        const V g = spot * Simd::exp(log_sum * inv_m);
        const V pg = Simd::max(strike - g, zero) * disc;
        Simd::storeu(out_arith + i, pa);
        Simd::storeu(out_geom + i, pg);
    }
    if constexpr (W > 1) {
        if (i < n_paths) {
            payoffs_from_shocks_scalar(sched, shocks + i * m, n_paths - i, out_arith + i, out_geom + i);
        }
    }
}

template <typename Simd>
inline double benchmark_stages_impl(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage) {
    using V = typename Simd::Vec;
    constexpr size_t W = Simd::width;
    constexpr size_t T = Simd::tile_paths;
    const auto ks = Simd::make_keys(seed);

    V acc = Simd::zero();
    alignas(32) double u_e[T], u_o[T], z_buf[T];

    if (stage == 0 || stage == 1) {
        for (uint64_t o = 0; o + T <= n_paths; o += T) {
            for (size_t j = 0; j < n_fixings; j += 2) {
                Simd::generate_uniform_pair(ks, o, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, u_e, u_o);
                if (stage == 0) {
                    for (size_t i = 0; i < T; i += W) acc = acc + Simd::load(u_e + i);
                    if (j + 1 < n_fixings) {
                        for (size_t i = 0; i < T; i += W) acc = acc + Simd::load(u_o + i);
                    }
                } else {
                    Simd::inv_norm_tile(u_e, z_buf);
                    for (size_t i = 0; i < T; i += W) acc = acc + Simd::load(z_buf + i);
                    if (j + 1 < n_fixings) {
                        Simd::inv_norm_tile(u_o, z_buf);
                        for (size_t i = 0; i < T; i += W) acc = acc + Simd::load(z_buf + i);
                    }
                }
            }
        }
    } else {
        const V step = Simd::splat(0.001);
        for (uint64_t o = 0; o + W <= n_paths; o += W) {
            const double base = -0.3 + 0.6 * static_cast<double>(o & 1023) / 1024.0;
            V x = Simd::splat(base);
            for (size_t j = 0; j < n_fixings; ++j) {
                acc = acc + Simd::exp(x);
                x = x + step;
            }
        }
    }
    return Simd::hsum(acc);
}

}  // namespace mcpricing
