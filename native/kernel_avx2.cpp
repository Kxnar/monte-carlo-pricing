#include "kernel.hpp"
#include "inv_norm.hpp"
#include "philox.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mcpricing {
namespace {

constexpr size_t TILE_PATHS = 64;

inline unsigned ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<unsigned>(idx);
#else
    return static_cast<unsigned>(__builtin_ctzll(x));
#endif
}

// Estrin evaluation of degree-7 polynomial sum_{k=0}^7 c_k * x^k.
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

// Fast AVX2+FMA IEEE-754 double-precision exp(x) (< 1 ULP for |x| <= 708).
inline __m256d exp_pd(__m256d x) noexcept {
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFULL));
    const __m256d abs_x = _mm256_and_pd(x, abs_mask);
    const __m256d limit = _mm256_set1_pd(708.0);
    if (_mm256_movemask_pd(_mm256_cmp_pd(abs_x, limit, _CMP_NLE_UQ)) != 0) {
        alignas(32) double xv[4];
        alignas(32) double yv[4];
        _mm256_store_pd(xv, x);
        for (int i = 0; i < 4; ++i) yv[i] = std::exp(xv[i]);
        return _mm256_load_pd(yv);
    }

    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d magic   = _mm256_set1_pd(6755399441055744.0);  // 1.5 * 2^52
    const __m256d ln2_hi  = _mm256_set1_pd(6.93147180369123816490e-01);
    const __m256d ln2_lo  = _mm256_set1_pd(1.90821492927058770002e-10);

    const __m256d t = _mm256_fmadd_pd(x, inv_ln2, magic);
    const __m256d k = _mm256_sub_pd(t, magic);
    __m256d r = _mm256_fnmadd_pd(k, ln2_hi, x);
    r = _mm256_fnmadd_pd(k, ln2_lo, r);

    const __m256i ki = _mm256_add_epi64(_mm256_castpd_si256(t), _mm256_set1_epi64x(1023));
    const __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(ki, 52));

    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d r4 = _mm256_mul_pd(r2, r2);
    const __m256d r8 = _mm256_mul_pd(r4, r4);

    const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(1.0), r);
    const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 6.0), r, _mm256_set1_pd(0.5));
    const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 120.0), r, _mm256_set1_pd(1.0 / 24.0));
    const __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 5040.0), r, _mm256_set1_pd(1.0 / 720.0));
    const __m256d p89 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 362880.0), r, _mm256_set1_pd(1.0 / 40320.0));
    const __m256d p1011 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 39916800.0), r, _mm256_set1_pd(1.0 / 3628800.0));

    const __m256d p03 = _mm256_fmadd_pd(p23, r2, p01);
    const __m256d p47 = _mm256_fmadd_pd(p67, r2, p45);
    const __m256d p811 = _mm256_fmadd_pd(p1011, r2, p89);

    const __m256d p07 = _mm256_fmadd_pd(p47, r4, p03);
    const __m256d p812 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 479001600.0), r4, p811);
    const __m256d poly = _mm256_fmadd_pd(p812, r8, p07);
    return _mm256_mul_pd(poly, scale);
}

// Fast AVX2+FMA double-precision log(x) for positive normal doubles x in [1.5e-11, 1.0].
inline __m256d log_normal_pd(__m256d x) noexcept {
    const __m256i xi = _mm256_castpd_si256(x);
    const __m256i exp_biased = _mm256_srli_epi64(xi, 52);
    const __m256i mant_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFULL);
    const __m256i one_bits = _mm256_set1_epi64x(0x3FF0000000000000ULL);
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), one_bits));

    const __m256i magic_bits = _mm256_set1_epi64x(0x4338000000000000ULL);
    const __m256d magic_bias = _mm256_set1_pd(6755399441056767.0);  // 1.5 * 2^52 + 1023
    __m256d e = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(exp_biased, magic_bits)), magic_bias);

    const __m256d sqrt2 = _mm256_set1_pd(1.41421356237309504880);
    const __m256d gt = _mm256_cmp_pd(m, sqrt2, _CMP_GE_OQ);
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

    const __m256d ln2_hi = _mm256_set1_pd(6.93147180369123816490e-01);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
    return _mm256_fmadd_pd(e, ln2_hi, _mm256_fmadd_pd(e, ln2_lo, log_m));
}

// AVX2 Wichura AS241 intermediate tail (r <= 5.0), with scalar fallback for extreme tail or invalid p.
inline __m256d inv_norm_tail_pd(__m256d p) noexcept {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d sign_mask = _mm256_set1_pd(-0.0);

    const __m256d q = _mm256_sub_pd(p, half);
    const __m256d p_min = _mm256_min_pd(p, _mm256_sub_pd(one, p));

    if (_mm256_movemask_pd(_mm256_cmp_pd(p_min, _mm256_set1_pd(1.5e-11), _CMP_NGE_UQ)) != 0) {
        alignas(32) double pv[4];
        alignas(32) double zv[4];
        _mm256_store_pd(pv, p);
        for (int i = 0; i < 4; ++i) zv[i] = inv_norm_cdf_scalar(pv[i]);
        return _mm256_load_pd(zv);
    }

    const __m256d neg_log = _mm256_xor_pd(log_normal_pd(p_min), sign_mask);
    const __m256d rt = _mm256_sub_pd(_mm256_sqrt_pd(neg_log), _mm256_set1_pd(1.6));
    const __m256d rt2 = _mm256_mul_pd(rt, rt);
    const __m256d rt4 = _mm256_mul_pd(rt2, rt2);
    const __m256d num_t_abs = estrin7_pd(
        rt, rt2, rt4,
        1.42343711074968357734e+0, 4.63033784615654529590e+0,
        5.76949722146069140550e+0, 3.64784832476320460504e+0,
        1.27045825245236838258e+0, 2.41780725177450611770e-1,
        2.27238449892691845833e-2, 7.74545014278341407640e-4);
    const __m256d den_t = estrin7_pd(
        rt, rt2, rt4,
        1.0, 2.05319162663775882187e+0,
        1.67638483018380384940e+0, 6.89767334985100004550e-1,
        1.48103976427480074590e-1, 1.51986665636164571966e-2,
        5.47593808499534494600e-4, 1.05075007164441684324e-9);
    const __m256d num_t = _mm256_xor_pd(num_t_abs, _mm256_and_pd(q, sign_mask));
    return _mm256_div_pd(num_t, den_t);
}

// Tiled 64-element Wichura AS241 inverse normal CDF:
//   1. Branchless central rational over all 64 lanes using Montgomery paired vdivpd
//      (1 vdivpd per 8 doubles), collecting a 64-bit mask of tail lanes (|p-0.5| > 0.425).
//   2. Compact & vector-evaluate only the ~15% tail lanes with inv_norm_tail_pd.
inline void inv_norm_cdf_tile64(const double* u, double* z) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d thresh = _mm256_set1_pd(0.425);
    const __m256d c_r0 = _mm256_set1_pd(0.180625);

    uint64_t tail_mask = 0;

    for (size_t i = 0; i < TILE_PATHS; i += 8) {
        const __m256d p0 = _mm256_load_pd(u + i);
        const __m256d p1 = _mm256_load_pd(u + i + 4);
        const __m256d q0 = _mm256_sub_pd(p0, half);
        const __m256d q1 = _mm256_sub_pd(p1, half);
        const __m256d aq0 = _mm256_andnot_pd(sign_mask, q0);
        const __m256d aq1 = _mm256_andnot_pd(sign_mask, q1);

        const uint64_t m0 = static_cast<uint64_t>(_mm256_movemask_pd(_mm256_cmp_pd(aq0, thresh, _CMP_NLE_UQ)));
        const uint64_t m1 = static_cast<uint64_t>(_mm256_movemask_pd(_mm256_cmp_pd(aq1, thresh, _CMP_NLE_UQ)));
        tail_mask |= (m0 | (m1 << 4)) << i;

        // Clamp rc >= 0 so even out-of-range/NaN lanes keep den in [1.0, 94.02] during paired inversion.
        const __m256d rc0 = _mm256_max_pd(_mm256_fnmadd_pd(q0, q0, c_r0), zero);
        const __m256d rc1 = _mm256_max_pd(_mm256_fnmadd_pd(q1, q1, c_r0), zero);
        const __m256d rc0_2 = _mm256_mul_pd(rc0, rc0);
        const __m256d rc1_2 = _mm256_mul_pd(rc1, rc1);
        const __m256d rc0_4 = _mm256_mul_pd(rc0_2, rc0_2);
        const __m256d rc1_4 = _mm256_mul_pd(rc1_2, rc1_2);

        const __m256d num0 = _mm256_mul_pd(
            q0,
            estrin7_pd(
                rc0, rc0_2, rc0_4,
                3.3871328727963666080e+0, 1.3314166789178437745e+2,
                1.9715909503065514427e+3, 1.3731693765509461125e+4,
                4.5921953931549871457e+4, 6.7265770927008700853e+4,
                3.3430575583588128105e+4, 2.5090809287301226727e+3));
        const __m256d den0 = estrin7_pd(
            rc0, rc0_2, rc0_4,
            1.0, 4.2313330701600911252e+1,
            6.8718700749205790830e+2, 5.3941960214247511077e+3,
            2.1213794301586595867e+4, 3.9307895800092710610e+4,
            2.8729085735721942674e+4, 5.2264952788528545610e+3);

        const __m256d num1 = _mm256_mul_pd(
            q1,
            estrin7_pd(
                rc1, rc1_2, rc1_4,
                3.3871328727963666080e+0, 1.3314166789178437745e+2,
                1.9715909503065514427e+3, 1.3731693765509461125e+4,
                4.5921953931549871457e+4, 6.7265770927008700853e+4,
                3.3430575583588128105e+4, 2.5090809287301226727e+3));
        const __m256d den1 = estrin7_pd(
            rc1, rc1_2, rc1_4,
            1.0, 4.2313330701600911252e+1,
            6.8718700749205790830e+2, 5.3941960214247511077e+3,
            2.1213794301586595867e+4, 3.9307895800092710610e+4,
            2.8729085735721942674e+4, 5.2264952788528545610e+3);

        const __m256d inv_d = _mm256_div_pd(one, _mm256_mul_pd(den0, den1));
        _mm256_store_pd(z + i, _mm256_mul_pd(num0, _mm256_mul_pd(den1, inv_d)));
        _mm256_store_pd(z + i + 4, _mm256_mul_pd(num1, _mm256_mul_pd(den0, inv_d)));
    }

    if (tail_mask != 0) {
        alignas(32) double tp[TILE_PATHS];
        alignas(32) double tz[TILE_PATHS];
        uint8_t tidx[TILE_PATHS];
        size_t nt = 0;
        uint64_t m = tail_mask;
        while (m) {
            const unsigned bit = ctz64(m);
            m &= m - 1;
            tp[nt] = u[bit];
            tidx[nt] = static_cast<uint8_t>(bit);
            ++nt;
        }
        const size_t pad = (nt + 3) & ~size_t(3);
        for (size_t k = nt; k < pad; ++k) tp[k] = 0.05;
        for (size_t k = 0; k < pad; k += 4) {
            _mm256_store_pd(tz + k, inv_norm_tail_pd(_mm256_load_pd(tp + k)));
        }
        for (size_t k = 0; k < nt; ++k) {
            z[tidx[k]] = tz[k];
        }
    }
}

struct PhiloxKeySchedule {
    __m256i rk0[10];
    __m256i rk1[10];
};

inline PhiloxKeySchedule make_philox_keys(uint64_t seed) noexcept {
    PhiloxKeySchedule ks;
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

inline void philox4x32_10_x8_uniforms(
    __m256i obs_lo, __m256i obs_hi, uint32_t pair_idx, uint32_t stream_tag,
    const PhiloxKeySchedule& ks,
    __m256d& u0_e, __m256d& u1_e, __m256d& u0_o, __m256d& u1_o) noexcept {
    const __m256i m0_vec = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(PHILOX_M4x32_0)));
    const __m256i m1_vec = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(PHILOX_M4x32_1)));
    const int64_t c23 = static_cast<int64_t>(
        (static_cast<uint64_t>(stream_tag) << 32) | static_cast<uint64_t>(pair_idx));

    __m256i a0 = obs_lo;
    __m256i b0 = _mm256_set1_epi64x(c23);
    __m256i a1 = obs_hi;
    __m256i b1 = b0;

    for (int r = 0; r < 10; ++r) {
        const __m256i k0 = ks.rk0[r];
        const __m256i k1 = ks.rk1[r];

        const __m256i p0_0 = _mm256_mul_epu32(a0, m0_vec);
        const __m256i p1_0 = _mm256_mul_epu32(b0, m1_vec);
        const __m256i p0_1 = _mm256_mul_epu32(a1, m0_vec);
        const __m256i p1_1 = _mm256_mul_epu32(b1, m1_vec);

        const __m256i ah0 = _mm256_xor_si256(_mm256_srli_epi64(a0, 32), k0);
        const __m256i bh0 = _mm256_xor_si256(_mm256_srli_epi64(b0, 32), k1);
        const __m256i ah1 = _mm256_xor_si256(_mm256_srli_epi64(a1, 32), k0);
        const __m256i bh1 = _mm256_xor_si256(_mm256_srli_epi64(b1, 32), k1);

        const __m256i s0_0 = _mm256_shuffle_epi32(p0_0, 0xB1);
        const __m256i s1_0 = _mm256_shuffle_epi32(p1_0, 0xB1);
        const __m256i s0_1 = _mm256_shuffle_epi32(p0_1, 0xB1);
        const __m256i s1_1 = _mm256_shuffle_epi32(p1_1, 0xB1);

        a0 = _mm256_xor_si256(s1_0, ah0);
        b0 = _mm256_xor_si256(s0_0, bh0);
        a1 = _mm256_xor_si256(s1_1, ah1);
        b1 = _mm256_xor_si256(s0_1, bh1);
    }

    const __m256i one_bits = _mm256_set1_epi64x(0x3FF0000000000000ULL);
    const __m256d offset = _mm256_set1_pd(1.0 - 0x1.0p-53);

    u0_e = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(a0, 12), one_bits)), offset);
    u1_e = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(a1, 12), one_bits)), offset);
    u0_o = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(b0, 12), one_bits)), offset);
    u1_o = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(b1, 12), one_bits)), offset);
}

inline void generate_tile64_uniform_pair(
    uint64_t obs_base, uint32_t pair_idx, uint32_t stream_tag,
    const PhiloxKeySchedule& ks,
    double* u_e, double* u_o) noexcept {
    for (size_t i = 0; i < TILE_PATHS; i += 8) {
        const uint64_t o = obs_base + i;
        const __m256i obs_lo = _mm256_set_epi64x(o + 3, o + 2, o + 1, o + 0);
        const __m256i obs_hi = _mm256_set_epi64x(o + 7, o + 6, o + 5, o + 4);
        __m256d a0, a1, b0, b1;
        philox4x32_10_x8_uniforms(obs_lo, obs_hi, pair_idx, stream_tag, ks, a0, a1, b0, b1);
        _mm256_store_pd(u_e + i, a0);
        _mm256_store_pd(u_e + i + 4, a1);
        _mm256_store_pd(u_o + i, b0);
        _mm256_store_pd(u_o + i + 4, b1);
    }
}

inline ChunkMoments1D summarize_1d_avx2(const double* values, size_t n) noexcept {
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

inline ChunkMoments2D summarize_2d_avx2(const double* xs, const double* ys, size_t n) noexcept {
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

inline void step_iid_tile64(
    const double* z, double drift, double vol, double* log_rel, double* arith_sum) noexcept {
    const __m256d d = _mm256_set1_pd(drift);
    const __m256d v = _mm256_set1_pd(vol);
    for (size_t i = 0; i < TILE_PATHS; i += 8) {
        const __m256d z0 = _mm256_load_pd(z + i);
        const __m256d z1 = _mm256_load_pd(z + i + 4);
        __m256d l0 = _mm256_add_pd(_mm256_load_pd(log_rel + i), _mm256_fmadd_pd(v, z0, d));
        __m256d l1 = _mm256_add_pd(_mm256_load_pd(log_rel + i + 4), _mm256_fmadd_pd(v, z1, d));
        _mm256_store_pd(log_rel + i, l0);
        _mm256_store_pd(log_rel + i + 4, l1);
        _mm256_store_pd(arith_sum + i, _mm256_add_pd(_mm256_load_pd(arith_sum + i), exp_pd(l0)));
        _mm256_store_pd(arith_sum + i + 4, _mm256_add_pd(_mm256_load_pd(arith_sum + i + 4), exp_pd(l1)));
    }
}

inline void step_cv_tile64(
    const double* z, double drift, double vol,
    double* log_rel, double* arith_sum, double* log_sum) noexcept {
    const __m256d d = _mm256_set1_pd(drift);
    const __m256d v = _mm256_set1_pd(vol);
    for (size_t i = 0; i < TILE_PATHS; i += 8) {
        const __m256d z0 = _mm256_load_pd(z + i);
        const __m256d z1 = _mm256_load_pd(z + i + 4);
        const __m256d l0 = _mm256_add_pd(_mm256_load_pd(log_rel + i), _mm256_fmadd_pd(v, z0, d));
        const __m256d l1 = _mm256_add_pd(_mm256_load_pd(log_rel + i + 4), _mm256_fmadd_pd(v, z1, d));
        _mm256_store_pd(log_rel + i, l0);
        _mm256_store_pd(log_rel + i + 4, l1);
        _mm256_store_pd(log_sum + i, _mm256_add_pd(_mm256_load_pd(log_sum + i), l0));
        _mm256_store_pd(log_sum + i + 4, _mm256_add_pd(_mm256_load_pd(log_sum + i + 4), l1));
        _mm256_store_pd(arith_sum + i, _mm256_add_pd(_mm256_load_pd(arith_sum + i), exp_pd(l0)));
        _mm256_store_pd(arith_sum + i + 4, _mm256_add_pd(_mm256_load_pd(arith_sum + i + 4), exp_pd(l1)));
    }
}

inline void step_antithetic_recip_tile64(
    const double* z, double vol, double det, double* w, double* sp, double* sn) noexcept {
    const __m256d v = _mm256_set1_pd(vol);
    const __m256d d = _mm256_set1_pd(det);
    for (size_t i = 0; i < TILE_PATHS; i += 8) {
        const __m256d z0 = _mm256_load_pd(z + i);
        const __m256d z1 = _mm256_load_pd(z + i + 4);
        const __m256d w0 = _mm256_fmadd_pd(v, z0, _mm256_load_pd(w + i));
        const __m256d w1 = _mm256_fmadd_pd(v, z1, _mm256_load_pd(w + i + 4));
        _mm256_store_pd(w + i, w0);
        _mm256_store_pd(w + i + 4, w1);
        const __m256d y0 = exp_pd(w0);
        const __m256d y1 = exp_pd(w1);
        _mm256_store_pd(sp + i, _mm256_fmadd_pd(d, y0, _mm256_load_pd(sp + i)));
        _mm256_store_pd(sp + i + 4, _mm256_fmadd_pd(d, y1, _mm256_load_pd(sp + i + 4)));
        // Montgomery paired reciprocal: 1 vdivpd computes both det/y0 and det/y1.
        const __m256d inv_y01 = _mm256_div_pd(d, _mm256_mul_pd(y0, y1));
        _mm256_store_pd(sn + i, _mm256_fmadd_pd(y1, inv_y01, _mm256_load_pd(sn + i)));
        _mm256_store_pd(sn + i + 4, _mm256_fmadd_pd(y0, inv_y01, _mm256_load_pd(sn + i + 4)));
    }
}

inline void step_antithetic_twoexp_tile64(
    const double* z, double drift, double vol, double* lp, double* ln, double* sp, double* sn) noexcept {
    const __m256d d = _mm256_set1_pd(drift);
    const __m256d v = _mm256_set1_pd(vol);
    for (size_t i = 0; i < TILE_PATHS; i += 8) {
        const __m256d dw0 = _mm256_mul_pd(v, _mm256_load_pd(z + i));
        const __m256d dw1 = _mm256_mul_pd(v, _mm256_load_pd(z + i + 4));
        const __m256d lp0 = _mm256_add_pd(_mm256_load_pd(lp + i), _mm256_add_pd(d, dw0));
        const __m256d ln0 = _mm256_add_pd(_mm256_load_pd(ln + i), _mm256_sub_pd(d, dw0));
        const __m256d lp1 = _mm256_add_pd(_mm256_load_pd(lp + i + 4), _mm256_add_pd(d, dw1));
        const __m256d ln1 = _mm256_add_pd(_mm256_load_pd(ln + i + 4), _mm256_sub_pd(d, dw1));
        _mm256_store_pd(lp + i, lp0);
        _mm256_store_pd(ln + i, ln0);
        _mm256_store_pd(lp + i + 4, lp1);
        _mm256_store_pd(ln + i + 4, ln1);
        _mm256_store_pd(sp + i, _mm256_add_pd(_mm256_load_pd(sp + i), exp_pd(lp0)));
        _mm256_store_pd(sn + i, _mm256_add_pd(_mm256_load_pd(sn + i), exp_pd(ln0)));
        _mm256_store_pd(sp + i + 4, _mm256_add_pd(_mm256_load_pd(sp + i + 4), exp_pd(lp1)));
        _mm256_store_pd(sn + i + 4, _mm256_add_pd(_mm256_load_pd(sn + i + 4), exp_pd(ln1)));
    }
}

}  // namespace

ChunkMoments1D run_price_chunk_avx2(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric) {
    const PhiloxKeySchedule ks = make_philox_keys(seed);
    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();
    const double* det_level = sched.det_level.data();

    const __m256d zero = _mm256_setzero_pd();
    const __m256d k_scaled = _mm256_set1_pd(sched.strike_scaled);
    const __m256d disc_spot_inv_m = _mm256_set1_pd(sched.disc_spot_inv_m);

    alignas(32) double stack_values[DEFAULT_CHUNK_OBS];
    std::vector<double> heap_values;
    double* values_ptr = stack_values;
    if (obs_count > DEFAULT_CHUNK_OBS) {
        heap_values.resize(static_cast<size_t>(obs_count));
        values_ptr = heap_values.data();
    }

    alignas(32) double u_e[TILE_PATHS];
    alignas(32) double u_o[TILE_PATHS];
    alignas(32) double z_buf[TILE_PATHS];
    alignas(32) double state_a[TILE_PATHS];
    alignas(32) double state_b[TILE_PATHS];
    alignas(32) double state_c[TILE_PATHS];
    alignas(32) double state_d[TILE_PATHS];

    uint64_t idx = 0;

    if (method == Method::IID) {
        for (; idx + TILE_PATHS <= obs_count; idx += TILE_PATHS) {
            for (size_t i = 0; i < TILE_PATHS; i += 4) {
                _mm256_store_pd(state_a + i, zero);
                _mm256_store_pd(state_b + i, zero);
            }
            for (size_t j = 0; j < m; j += 2) {
                generate_tile64_uniform_pair(obs_start + idx, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, ks, u_e, u_o);
                inv_norm_cdf_tile64(u_e, z_buf);
                step_iid_tile64(z_buf, drift_dt[j], vol_sqrt_dt[j], state_a, state_b);
                if (j + 1 < m) {
                    inv_norm_cdf_tile64(u_o, z_buf);
                    step_iid_tile64(z_buf, drift_dt[j + 1], vol_sqrt_dt[j + 1], state_a, state_b);
                }
            }
            for (size_t i = 0; i < TILE_PATHS; i += 4) {
                const __m256d s = _mm256_load_pd(state_b + i);
                const __m256d pay = _mm256_mul_pd(_mm256_max_pd(_mm256_sub_pd(k_scaled, s), zero), disc_spot_inv_m);
                _mm256_storeu_pd(values_ptr + idx + i, pay);
            }
        }
    } else if (method == Method::Antithetic) {
        const __m256d half_disc = _mm256_set1_pd(0.5 * sched.disc_spot_inv_m);
        for (; idx + TILE_PATHS <= obs_count; idx += TILE_PATHS) {
            for (size_t i = 0; i < TILE_PATHS; i += 4) {
                _mm256_store_pd(state_a + i, zero);
                _mm256_store_pd(state_b + i, zero);
                _mm256_store_pd(state_c + i, zero);
                _mm256_store_pd(state_d + i, zero);
            }
            if (sched.safe_antithetic_recip) {
                for (size_t j = 0; j < m; j += 2) {
                    generate_tile64_uniform_pair(obs_start + idx, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, ks, u_e, u_o);
                    inv_norm_cdf_tile64(u_e, z_buf);
                    step_antithetic_recip_tile64(z_buf, vol_sqrt_dt[j], det_level[j], state_a, state_b, state_c);
                    if (j + 1 < m) {
                        inv_norm_cdf_tile64(u_o, z_buf);
                        step_antithetic_recip_tile64(z_buf, vol_sqrt_dt[j + 1], det_level[j + 1], state_a, state_b, state_c);
                    }
                }
            } else {
                for (size_t j = 0; j < m; j += 2) {
                    generate_tile64_uniform_pair(obs_start + idx, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, ks, u_e, u_o);
                    inv_norm_cdf_tile64(u_e, z_buf);
                    step_antithetic_twoexp_tile64(z_buf, drift_dt[j], vol_sqrt_dt[j], state_a, state_d, state_b, state_c);
                    if (j + 1 < m) {
                        inv_norm_cdf_tile64(u_o, z_buf);
                        step_antithetic_twoexp_tile64(z_buf, drift_dt[j + 1], vol_sqrt_dt[j + 1], state_a, state_d, state_b, state_c);
                    }
                }
            }
            for (size_t i = 0; i < TILE_PATHS; i += 4) {
                const __m256d sp = _mm256_load_pd(state_b + i);
                const __m256d sn = _mm256_load_pd(state_c + i);
                const __m256d p = _mm256_add_pd(
                    _mm256_max_pd(_mm256_sub_pd(k_scaled, sp), zero),
                    _mm256_max_pd(_mm256_sub_pd(k_scaled, sn), zero));
                _mm256_storeu_pd(values_ptr + idx + i, _mm256_mul_pd(p, half_disc));
            }
        }
    } else {
        const __m256d inv_m = _mm256_set1_pd(sched.inv_m);
        const __m256d spot = _mm256_set1_pd(sched.spot);
        const __m256d strike = _mm256_set1_pd(sched.strike);
        const __m256d disc = _mm256_set1_pd(sched.discount);
        const __m256d coeff = _mm256_set1_pd(coefficient);
        const __m256d known = _mm256_set1_pd(known_geometric);

        for (; idx + TILE_PATHS <= obs_count; idx += TILE_PATHS) {
            for (size_t i = 0; i < TILE_PATHS; i += 4) {
                _mm256_store_pd(state_a + i, zero);
                _mm256_store_pd(state_b + i, zero);
                _mm256_store_pd(state_c + i, zero);
            }
            for (size_t j = 0; j < m; j += 2) {
                generate_tile64_uniform_pair(obs_start + idx, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, ks, u_e, u_o);
                inv_norm_cdf_tile64(u_e, z_buf);
                step_cv_tile64(z_buf, drift_dt[j], vol_sqrt_dt[j], state_a, state_b, state_c);
                if (j + 1 < m) {
                    inv_norm_cdf_tile64(u_o, z_buf);
                    step_cv_tile64(z_buf, drift_dt[j + 1], vol_sqrt_dt[j + 1], state_a, state_b, state_c);
                }
            }
            for (size_t i = 0; i < TILE_PATHS; i += 4) {
                const __m256d pa = _mm256_mul_pd(
                    _mm256_max_pd(_mm256_sub_pd(k_scaled, _mm256_load_pd(state_b + i)), zero),
                    disc_spot_inv_m);
                const __m256d g = _mm256_mul_pd(spot, exp_pd(_mm256_mul_pd(_mm256_load_pd(state_c + i), inv_m)));
                const __m256d pg = _mm256_mul_pd(_mm256_max_pd(_mm256_sub_pd(strike, g), zero), disc);
                const __m256d cv = _mm256_fnmadd_pd(coeff, _mm256_sub_pd(pg, known), pa);
                _mm256_storeu_pd(values_ptr + idx + i, cv);
            }
        }
    }

    if (idx < obs_count) {
        const ChunkMoments1D head = summarize_1d_avx2(values_ptr, static_cast<size_t>(idx));
        const ChunkMoments1D tail = run_price_chunk_scalar(
            sched, method, obs_start + idx, obs_count - idx, seed, coefficient, known_geometric);
        ChunkMoments1D combined = head;
        merge_1d(combined, tail);
        return combined;
    }
    return summarize_1d_avx2(values_ptr, static_cast<size_t>(obs_count));
}

ChunkMoments2D run_pilot_chunk_avx2(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed) {
    const PhiloxKeySchedule ks = make_philox_keys(seed);
    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();

    const __m256d zero = _mm256_setzero_pd();
    const __m256d k_scaled = _mm256_set1_pd(sched.strike_scaled);
    const __m256d disc_spot_inv_m = _mm256_set1_pd(sched.disc_spot_inv_m);
    const __m256d inv_m = _mm256_set1_pd(sched.inv_m);
    const __m256d spot = _mm256_set1_pd(sched.spot);
    const __m256d strike = _mm256_set1_pd(sched.strike);
    const __m256d disc = _mm256_set1_pd(sched.discount);

    alignas(32) double stack_xs[DEFAULT_CHUNK_OBS];
    alignas(32) double stack_ys[DEFAULT_CHUNK_OBS];
    std::vector<double> heap_xs, heap_ys;
    double* xs_ptr = stack_xs;
    double* ys_ptr = stack_ys;
    if (obs_count > DEFAULT_CHUNK_OBS) {
        heap_xs.resize(static_cast<size_t>(obs_count));
        heap_ys.resize(static_cast<size_t>(obs_count));
        xs_ptr = heap_xs.data();
        ys_ptr = heap_ys.data();
    }

    alignas(32) double u_e[TILE_PATHS];
    alignas(32) double u_o[TILE_PATHS];
    alignas(32) double z_buf[TILE_PATHS];
    alignas(32) double log_rel[TILE_PATHS];
    alignas(32) double arith_sum[TILE_PATHS];
    alignas(32) double log_sum[TILE_PATHS];

    uint64_t idx = 0;
    for (; idx + TILE_PATHS <= obs_count; idx += TILE_PATHS) {
        for (size_t i = 0; i < TILE_PATHS; i += 4) {
            _mm256_store_pd(log_rel + i, zero);
            _mm256_store_pd(arith_sum + i, zero);
            _mm256_store_pd(log_sum + i, zero);
        }
        for (size_t j = 0; j < m; j += 2) {
            generate_tile64_uniform_pair(obs_start + idx, static_cast<uint32_t>(j >> 1), STREAM_PILOT, ks, u_e, u_o);
            inv_norm_cdf_tile64(u_e, z_buf);
            step_cv_tile64(z_buf, drift_dt[j], vol_sqrt_dt[j], log_rel, arith_sum, log_sum);
            if (j + 1 < m) {
                inv_norm_cdf_tile64(u_o, z_buf);
                step_cv_tile64(z_buf, drift_dt[j + 1], vol_sqrt_dt[j + 1], log_rel, arith_sum, log_sum);
            }
        }
        for (size_t i = 0; i < TILE_PATHS; i += 4) {
            const __m256d pa = _mm256_mul_pd(
                _mm256_max_pd(_mm256_sub_pd(k_scaled, _mm256_load_pd(arith_sum + i)), zero),
                disc_spot_inv_m);
            const __m256d g = _mm256_mul_pd(spot, exp_pd(_mm256_mul_pd(_mm256_load_pd(log_sum + i), inv_m)));
            const __m256d pg = _mm256_mul_pd(_mm256_max_pd(_mm256_sub_pd(strike, g), zero), disc);
            _mm256_storeu_pd(xs_ptr + idx + i, pa);
            _mm256_storeu_pd(ys_ptr + idx + i, pg);
        }
    }

    if (idx < obs_count) {
        const ChunkMoments2D head = summarize_2d_avx2(xs_ptr, ys_ptr, static_cast<size_t>(idx));
        const ChunkMoments2D tail = run_pilot_chunk_scalar(sched, obs_start + idx, obs_count - idx, seed);
        ChunkMoments2D combined = head;
        merge_2d(combined, tail);
        return combined;
    }
    return summarize_2d_avx2(xs_ptr, ys_ptr, static_cast<size_t>(obs_count));
}

void payoffs_from_shocks_avx2(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom) {
    const size_t m = sched.n_fixings;
    const double* drift_dt = sched.drift_dt.data();
    const double* vol_sqrt_dt = sched.vol_sqrt_dt.data();

    const __m256d zero = _mm256_setzero_pd();
    const __m256d k_scaled = _mm256_set1_pd(sched.strike_scaled);
    const __m256d disc_spot_inv_m = _mm256_set1_pd(sched.disc_spot_inv_m);
    const __m256d inv_m = _mm256_set1_pd(sched.inv_m);
    const __m256d spot = _mm256_set1_pd(sched.spot);
    const __m256d strike = _mm256_set1_pd(sched.strike);
    const __m256d disc = _mm256_set1_pd(sched.discount);

    size_t i = 0;
    for (; i + 4 <= n_paths; i += 4) {
        const double* r0 = shocks + (i + 0) * m;
        const double* r1 = shocks + (i + 1) * m;
        const double* r2 = shocks + (i + 2) * m;
        const double* r3 = shocks + (i + 3) * m;
        __m256d log_rel = zero;
        __m256d arith_sum = zero;
        __m256d log_sum = zero;
        for (size_t j = 0; j < m; ++j) {
            const __m256d z = _mm256_set_pd(r3[j], r2[j], r1[j], r0[j]);
            const __m256d d = _mm256_set1_pd(drift_dt[j]);
            const __m256d v = _mm256_set1_pd(vol_sqrt_dt[j]);
            log_rel = _mm256_add_pd(log_rel, _mm256_fmadd_pd(v, z, d));
            log_sum = _mm256_add_pd(log_sum, log_rel);
            arith_sum = _mm256_add_pd(arith_sum, exp_pd(log_rel));
        }
        const __m256d pa = _mm256_mul_pd(_mm256_max_pd(_mm256_sub_pd(k_scaled, arith_sum), zero), disc_spot_inv_m);
        const __m256d g = _mm256_mul_pd(spot, exp_pd(_mm256_mul_pd(log_sum, inv_m)));
        const __m256d pg = _mm256_mul_pd(_mm256_max_pd(_mm256_sub_pd(strike, g), zero), disc);
        _mm256_storeu_pd(out_arith + i, pa);
        _mm256_storeu_pd(out_geom + i, pg);
    }
    if (i < n_paths) {
        payoffs_from_shocks_scalar(sched, shocks + i * m, n_paths - i, out_arith + i, out_geom + i);
    }
}

void inv_norm_cdf_array_avx2(const double* in_u, double* out_z, size_t n) {
    alignas(32) double u_tile[TILE_PATHS];
    alignas(32) double z_tile[TILE_PATHS];
    size_t i = 0;
    for (; i + TILE_PATHS <= n; i += TILE_PATHS) {
        for (size_t k = 0; k < TILE_PATHS; k += 4) {
            _mm256_store_pd(u_tile + k, _mm256_loadu_pd(in_u + i + k));
        }
        inv_norm_cdf_tile64(u_tile, z_tile);
        for (size_t k = 0; k < TILE_PATHS; k += 4) {
            _mm256_storeu_pd(out_z + i + k, _mm256_load_pd(z_tile + k));
        }
    }
    for (; i < n; ++i) {
        out_z[i] = inv_norm_cdf_scalar(in_u[i]);
    }
}

double benchmark_stages_avx2(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage) {
    const PhiloxKeySchedule ks = make_philox_keys(seed);
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    if (stage == 0) {
        for (uint64_t o = 0; o + 8 <= n_paths; o += 8) {
            const __m256i obs_lo = _mm256_set_epi64x(o + 3, o + 2, o + 1, o + 0);
            const __m256i obs_hi = _mm256_set_epi64x(o + 7, o + 6, o + 5, o + 4);
            for (size_t j = 0; j < n_fixings; j += 2) {
                __m256d u0_e, u1_e, u0_o, u1_o;
                philox4x32_10_x8_uniforms(obs_lo, obs_hi, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, ks,
                                          u0_e, u1_e, u0_o, u1_o);
                acc0 = _mm256_add_pd(acc0, u0_e);
                acc1 = _mm256_add_pd(acc1, u1_e);
                if (j + 1 < n_fixings) {
                    acc0 = _mm256_add_pd(acc0, u0_o);
                    acc1 = _mm256_add_pd(acc1, u1_o);
                }
            }
        }
    } else if (stage == 1) {
        alignas(32) double u_e[TILE_PATHS];
        alignas(32) double u_o[TILE_PATHS];
        alignas(32) double z_buf[TILE_PATHS];
        for (uint64_t o = 0; o + TILE_PATHS <= n_paths; o += TILE_PATHS) {
            for (size_t j = 0; j < n_fixings; j += 2) {
                generate_tile64_uniform_pair(o, static_cast<uint32_t>(j >> 1), STREAM_PRODUCTION, ks, u_e, u_o);
                inv_norm_cdf_tile64(u_e, z_buf);
                for (size_t k = 0; k < TILE_PATHS; k += 8) {
                    acc0 = _mm256_add_pd(acc0, _mm256_load_pd(z_buf + k));
                    acc1 = _mm256_add_pd(acc1, _mm256_load_pd(z_buf + k + 4));
                }
                if (j + 1 < n_fixings) {
                    inv_norm_cdf_tile64(u_o, z_buf);
                    for (size_t k = 0; k < TILE_PATHS; k += 8) {
                        acc0 = _mm256_add_pd(acc0, _mm256_load_pd(z_buf + k));
                        acc1 = _mm256_add_pd(acc1, _mm256_load_pd(z_buf + k + 4));
                    }
                }
            }
        }
    } else {
        const __m256d step = _mm256_set1_pd(0.001);
        for (uint64_t o = 0; o + 8 <= n_paths; o += 8) {
            const double base = -0.3 + 0.6 * static_cast<double>(o & 1023) / 1024.0;
            __m256d x0 = _mm256_set_pd(base + 0.03, base + 0.02, base + 0.01, base);
            __m256d x1 = _mm256_set_pd(base + 0.07, base + 0.06, base + 0.05, base + 0.04);
            for (size_t j = 0; j < n_fixings; ++j) {
                acc0 = _mm256_add_pd(acc0, exp_pd(x0));
                acc1 = _mm256_add_pd(acc1, exp_pd(x1));
                x0 = _mm256_add_pd(x0, step);
                x1 = _mm256_add_pd(x1, step);
            }
        }
    }

    alignas(32) double out[4];
    _mm256_store_pd(out, _mm256_add_pd(acc0, acc1));
    return out[0] + out[1] + out[2] + out[3];
}

}  // namespace mcpricing
