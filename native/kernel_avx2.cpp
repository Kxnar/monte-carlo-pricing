#include "kernel.hpp"
#include "kernel_impl.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <cmath>
#include <cstdint>

namespace mcpricing {
namespace {

inline unsigned ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<unsigned>(idx);
#else
    return static_cast<unsigned>(__builtin_ctzll(x));
#endif
}

inline __m256d estrin7_pd(
    __m256d x, __m256d x2, __m256d x4,
    double c0, double c1, double c2, double c3,
    double c4, double c5, double c6, double c7) noexcept {
    const __m256d p01 = _mm256_fmadd_pd(_mm256_set1_pd(c1), x, _mm256_set1_pd(c0));
    const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(c3), x, _mm256_set1_pd(c2));
    const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(c5), x, _mm256_set1_pd(c4));
    const __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(c7), x, _mm256_set1_pd(c6));
    const __m256d p03 = _mm256_fmadd_pd(p23, x2, p01);
    const __m256d p47 = _mm256_fmadd_pd(p67, x2, p45);
    return _mm256_fmadd_pd(p47, x4, p03);
}

// Fast AVX2+FMA double-precision exp(x) (< 1 ULP for |x| <= 708).
inline __m256d exp_pd(__m256d x) noexcept {
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFULL));
    if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_and_pd(x, abs_mask), _mm256_set1_pd(708.0), _CMP_NLE_UQ)) != 0) {
        alignas(32) double xv[4], yv[4];
        _mm256_store_pd(xv, x);
        for (int i = 0; i < 4; ++i) yv[i] = std::exp(xv[i]);
        return _mm256_load_pd(yv);
    }

    const __m256d magic = _mm256_set1_pd(6755399441055744.0);  // 1.5 * 2^52
    const __m256d t = _mm256_fmadd_pd(x, _mm256_set1_pd(1.44269504088896340736), magic);
    const __m256d k = _mm256_sub_pd(t, magic);
    __m256d r = _mm256_fnmadd_pd(k, _mm256_set1_pd(6.93147180369123816490e-01), x);
    r = _mm256_fnmadd_pd(k, _mm256_set1_pd(1.90821492927058770002e-10), r);

    const __m256i ki = _mm256_add_epi64(_mm256_castpd_si256(t), _mm256_set1_epi64x(1023));
    const __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(ki, 52));

    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d r4 = _mm256_mul_pd(r2, r2);
    const __m256d r8 = _mm256_mul_pd(r4, r4);

    const __m256d p07 = estrin7_pd(
        r, r2, r4,
        1.0, 1.0, 0.5, 1.0 / 6.0,
        1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0);
    const __m256d p89 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 362880.0), r, _mm256_set1_pd(1.0 / 40320.0));
    const __m256d p1011 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 39916800.0), r, _mm256_set1_pd(1.0 / 3628800.0));
    const __m256d p811 = _mm256_fmadd_pd(p1011, r2, p89);
    const __m256d p812 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 479001600.0), r4, p811);
    return _mm256_mul_pd(_mm256_fmadd_pd(p812, r8, p07), scale);
}

// Fast AVX2+FMA double-precision log(x) for positive normal doubles x in [1.5e-11, 1.0].
inline __m256d log_normal_pd(__m256d x) noexcept {
    const __m256i xi = _mm256_castpd_si256(x);
    const __m256i exp_biased = _mm256_srli_epi64(xi, 52);
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(
        _mm256_and_si256(xi, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFULL)),
        _mm256_set1_epi64x(0x3FF0000000000000ULL)));
    __m256d e = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(exp_biased, _mm256_set1_epi64x(0x4338000000000000ULL))),
        _mm256_set1_pd(6755399441056767.0));

    const __m256d gt = _mm256_cmp_pd(m, _mm256_set1_pd(1.41421356237309504880), _CMP_GE_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), gt);
    e = _mm256_add_pd(e, _mm256_and_pd(gt, _mm256_set1_pd(1.0)));

    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d f = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    const __m256d s = _mm256_mul_pd(f, f);
    const __m256d s2 = _mm256_mul_pd(s, s);
    const __m256d s4 = _mm256_mul_pd(s2, s2);
    const __m256d poly = estrin7_pd(
        s, s2, s4,
        1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0,
        1.0 / 11.0, 1.0 / 13.0, 1.0 / 15.0, 1.0 / 17.0);
    const __m256d two_f = _mm256_add_pd(f, f);
    const __m256d log_m = _mm256_fmadd_pd(_mm256_mul_pd(two_f, s), poly, two_f);
    return _mm256_fmadd_pd(
        e, _mm256_set1_pd(6.93147180369123816490e-01),
        _mm256_fmadd_pd(e, _mm256_set1_pd(1.90821492927058770002e-10), log_m));
}

inline __m256d inv_norm_tail_pd(__m256d p) noexcept {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d q = _mm256_sub_pd(p, _mm256_set1_pd(0.5));
    const __m256d p_min = _mm256_min_pd(p, _mm256_sub_pd(one, p));

    if (_mm256_movemask_pd(_mm256_cmp_pd(p_min, _mm256_set1_pd(1.5e-11), _CMP_NGE_UQ)) != 0) {
        alignas(32) double pv[4], zv[4];
        _mm256_store_pd(pv, p);
        for (int i = 0; i < 4; ++i) zv[i] = inv_norm_cdf_scalar(pv[i]);
        return _mm256_load_pd(zv);
    }

    const __m256d neg_log = _mm256_xor_pd(log_normal_pd(p_min), sign_mask);
    const __m256d rt = _mm256_sub_pd(_mm256_sqrt_pd(neg_log), _mm256_set1_pd(1.6));
    const __m256d rt2 = _mm256_mul_pd(rt, rt);
    const __m256d rt4 = _mm256_mul_pd(rt2, rt2);
    const __m256d num = estrin7_pd(
        rt, rt2, rt4,
        1.42343711074968357734e+0, 4.63033784615654529590e+0,
        5.76949722146069140550e+0, 3.64784832476320460504e+0,
        1.27045825245236838258e+0, 2.41780725177450611770e-1,
        2.27238449892691845833e-2, 7.74545014278341407640e-4);
    const __m256d den = estrin7_pd(
        rt, rt2, rt4,
        1.0, 2.05319162663775882187e+0,
        1.67638483018380384940e+0, 6.89767334985100004550e-1,
        1.48103976427480074590e-1, 1.51986665636164571966e-2,
        5.47593808499534494600e-4, 1.05075007164441684324e-9);
    return _mm256_div_pd(_mm256_xor_pd(num, _mm256_and_pd(q, sign_mask)), den);
}

inline void central_num_den_pd(__m256d q, __m256d rc, __m256d& num, __m256d& den) noexcept {
    const __m256d rc2 = _mm256_mul_pd(rc, rc);
    const __m256d rc4 = _mm256_mul_pd(rc2, rc2);
    num = _mm256_mul_pd(q, estrin7_pd(
        rc, rc2, rc4,
        3.3871328727963666080e+0, 1.3314166789178437745e+2,
        1.9715909503065514427e+3, 1.3731693765509461125e+4,
        4.5921953931549871457e+4, 6.7265770927008700853e+4,
        3.3430575583588128105e+4, 2.5090809287301226727e+3));
    den = estrin7_pd(
        rc, rc2, rc4,
        1.0, 4.2313330701600911252e+1,
        6.8718700749205790830e+2, 5.3941960214247511077e+3,
        2.1213794301586595867e+4, 3.9307895800092710610e+4,
        2.8729085735721942674e+4, 5.2264952788528545610e+3);
}

struct Avx2Simd {
    static constexpr size_t width = 4;
    static constexpr size_t tile_paths = 64;

    struct Vec {
        __m256d v;
        Vec operator+(Vec o) const noexcept { return {_mm256_add_pd(v, o.v)}; }
        Vec operator-(Vec o) const noexcept { return {_mm256_sub_pd(v, o.v)}; }
        Vec operator*(Vec o) const noexcept { return {_mm256_mul_pd(v, o.v)}; }
        Vec operator/(Vec o) const noexcept { return {_mm256_div_pd(v, o.v)}; }
    };

    struct KeySchedule {
        __m256i rk0[10];
        __m256i rk1[10];
    };

    static KeySchedule make_keys(uint64_t seed) noexcept {
        KeySchedule ks;
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        for (int r = 0; r < 10; ++r) {
            ks.rk0[r] = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(k0)));
            ks.rk1[r] = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(k1)));
            k0 += PHILOX_W32_0;
            k1 += PHILOX_W32_1;
        }
        return ks;
    }

    static Vec zero() noexcept { return {_mm256_setzero_pd()}; }
    static Vec splat(double x) noexcept { return {_mm256_set1_pd(x)}; }
    static Vec load(const double* p) noexcept { return {_mm256_load_pd(p)}; }
    static void store(double* p, Vec x) noexcept { _mm256_store_pd(p, x.v); }
    static void storeu(double* p, Vec x) noexcept { _mm256_storeu_pd(p, x.v); }
    static Vec gather_strided(const double* p, size_t stride) noexcept {
        return {_mm256_set_pd(p[3 * stride], p[2 * stride], p[stride], p[0])};
    }
    static Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {_mm256_fmadd_pd(a.v, b.v, c.v)}; }
    static Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {_mm256_fnmadd_pd(a.v, b.v, c.v)}; }
    static Vec max(Vec a, Vec b) noexcept { return {_mm256_max_pd(a.v, b.v)}; }
    static Vec exp(Vec a) noexcept { return {exp_pd(a.v)}; }
    static double hsum(Vec a) noexcept {
        alignas(32) double out[4];
        _mm256_store_pd(out, a.v);
        return out[0] + out[1] + out[2] + out[3];
    }

    static void generate_uniform_pair(
        const KeySchedule& ks, uint64_t obs_base, uint32_t pair_idx, uint32_t stream_tag,
        double* u_e, double* u_o) noexcept {
        const __m256i m0 = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(PHILOX_M4x32_0)));
        const __m256i m1 = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(PHILOX_M4x32_1)));
        const __m256i c23 = _mm256_set1_epi64x(static_cast<int64_t>(
            (static_cast<uint64_t>(stream_tag) << 32) | static_cast<uint64_t>(pair_idx)));
        const __m256i one_bits = _mm256_set1_epi64x(0x3FF0000000000000ULL);
        const __m256d offset = _mm256_set1_pd(1.0 - 0x1.0p-53);

        for (size_t i = 0; i < tile_paths; i += 8) {
            const uint64_t o = obs_base + i;
            __m256i a0 = _mm256_set_epi64x(o + 3, o + 2, o + 1, o + 0);
            __m256i a1 = _mm256_set_epi64x(o + 7, o + 6, o + 5, o + 4);
            __m256i b0 = c23;
            __m256i b1 = c23;

            for (int r = 0; r < 10; ++r) {
                const __m256i k0 = ks.rk0[r];
                const __m256i k1 = ks.rk1[r];
                const __m256i p0_0 = _mm256_mul_epu32(a0, m0);
                const __m256i p1_0 = _mm256_mul_epu32(b0, m1);
                const __m256i p0_1 = _mm256_mul_epu32(a1, m0);
                const __m256i p1_1 = _mm256_mul_epu32(b1, m1);
                const __m256i ah0 = _mm256_xor_si256(_mm256_srli_epi64(a0, 32), k0);
                const __m256i bh0 = _mm256_xor_si256(_mm256_srli_epi64(b0, 32), k1);
                const __m256i ah1 = _mm256_xor_si256(_mm256_srli_epi64(a1, 32), k0);
                const __m256i bh1 = _mm256_xor_si256(_mm256_srli_epi64(b1, 32), k1);
                a0 = _mm256_xor_si256(_mm256_shuffle_epi32(p1_0, 0xB1), ah0);
                b0 = _mm256_xor_si256(_mm256_shuffle_epi32(p0_0, 0xB1), bh0);
                a1 = _mm256_xor_si256(_mm256_shuffle_epi32(p1_1, 0xB1), ah1);
                b1 = _mm256_xor_si256(_mm256_shuffle_epi32(p0_1, 0xB1), bh1);
            }

            _mm256_store_pd(u_e + i,     _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(a0, 12), one_bits)), offset));
            _mm256_store_pd(u_e + i + 4, _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(a1, 12), one_bits)), offset));
            _mm256_store_pd(u_o + i,     _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(b0, 12), one_bits)), offset));
            _mm256_store_pd(u_o + i + 4, _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(b1, 12), one_bits)), offset));
        }
    }

    // Tiled 64-lane Wichura AS241: central rational with Montgomery paired vdivpd,
    // followed by compacted AVX2 evaluation on only the ~15% tail lanes.
    static void inv_norm_tile(const double* u, double* z) noexcept {
        const __m256d zero_v = _mm256_setzero_pd();
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d half = _mm256_set1_pd(0.5);
        const __m256d sign_mask = _mm256_set1_pd(-0.0);
        const __m256d thresh = _mm256_set1_pd(0.425);
        const __m256d c_r0 = _mm256_set1_pd(0.180625);

        uint64_t tail_mask = 0;
        for (size_t i = 0; i < tile_paths; i += 8) {
            const __m256d q0 = _mm256_sub_pd(_mm256_load_pd(u + i), half);
            const __m256d q1 = _mm256_sub_pd(_mm256_load_pd(u + i + 4), half);
            const uint64_t m0 = static_cast<uint64_t>(
                _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign_mask, q0), thresh, _CMP_NLE_UQ)));
            const uint64_t m1 = static_cast<uint64_t>(
                _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign_mask, q1), thresh, _CMP_NLE_UQ)));
            tail_mask |= (m0 | (m1 << 4)) << i;

            const __m256d rc0 = _mm256_max_pd(_mm256_fnmadd_pd(q0, q0, c_r0), zero_v);
            const __m256d rc1 = _mm256_max_pd(_mm256_fnmadd_pd(q1, q1, c_r0), zero_v);
            __m256d num0, den0, num1, den1;
            central_num_den_pd(q0, rc0, num0, den0);
            central_num_den_pd(q1, rc1, num1, den1);

            const __m256d inv_d = _mm256_div_pd(one, _mm256_mul_pd(den0, den1));
            _mm256_store_pd(z + i,     _mm256_mul_pd(num0, _mm256_mul_pd(den1, inv_d)));
            _mm256_store_pd(z + i + 4, _mm256_mul_pd(num1, _mm256_mul_pd(den0, inv_d)));
        }

        if (tail_mask != 0) {
            alignas(32) double tp[tile_paths], tz[tile_paths];
            uint8_t tidx[tile_paths];
            size_t nt = 0;
            for (uint64_t m = tail_mask; m != 0; m &= m - 1) {
                const unsigned bit = ctz64(m);
                tp[nt] = u[bit];
                tidx[nt] = static_cast<uint8_t>(bit);
                ++nt;
            }
            const size_t pad = (nt + 3) & ~size_t(3);
            for (size_t k = nt; k < pad; ++k) tp[k] = 0.05;
            for (size_t k = 0; k < pad; k += 4) {
                _mm256_store_pd(tz + k, inv_norm_tail_pd(_mm256_load_pd(tp + k)));
            }
            for (size_t k = 0; k < nt; ++k) z[tidx[k]] = tz[k];
        }
    }
};

}  // namespace

ChunkMoments1D run_price_chunk_avx2(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric) {
    return run_price_chunk_impl<Avx2Simd>(
        sched, method, obs_start, obs_count, seed, coefficient, known_geometric);
}

ChunkMoments2D run_pilot_chunk_avx2(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed) {
    return run_pilot_chunk_impl<Avx2Simd>(sched, obs_start, obs_count, seed);
}

void payoffs_from_shocks_avx2(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom) {
    payoffs_from_shocks_impl<Avx2Simd>(sched, shocks, n_paths, out_arith, out_geom);
}

void inv_norm_cdf_array_avx2(const double* in_u, double* out_z, size_t n) {
    alignas(32) double u_tile[Avx2Simd::tile_paths], z_tile[Avx2Simd::tile_paths];
    size_t i = 0;
    for (; i + Avx2Simd::tile_paths <= n; i += Avx2Simd::tile_paths) {
        for (size_t k = 0; k < Avx2Simd::tile_paths; k += 4) {
            _mm256_store_pd(u_tile + k, _mm256_loadu_pd(in_u + i + k));
        }
        Avx2Simd::inv_norm_tile(u_tile, z_tile);
        for (size_t k = 0; k < Avx2Simd::tile_paths; k += 4) {
            _mm256_storeu_pd(out_z + i + k, _mm256_load_pd(z_tile + k));
        }
    }
    for (; i < n; ++i) out_z[i] = inv_norm_cdf_scalar(in_u[i]);
}

double benchmark_stages_avx2(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage) {
    return benchmark_stages_impl<Avx2Simd>(n_paths, n_fixings, seed, stage);
}

}  // namespace mcpricing
