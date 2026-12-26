#include "inv_norm.hpp"
#include "kernel.hpp"
#include "path_kernel.hpp"
#include "philox.hpp"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <cmath>
#include <cstdint>

// AVX2 + FMA kernel: the only unit compiled for more than the baseline CPU. It is reached through
// avx2_kernel, its single external symbol, and only after the CPU check in engine.cpp.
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
        for (int i = 0; i < 4; ++i) zv[i] = inverse_normal(pv[i]);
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
        static constexpr size_t tile = 64;

    struct Vec {
        __m256d v;
        Vec operator+(Vec o) const noexcept { return {_mm256_add_pd(v, o.v)}; }
        Vec operator-(Vec o) const noexcept { return {_mm256_sub_pd(v, o.v)}; }
        Vec operator*(Vec o) const noexcept { return {_mm256_mul_pd(v, o.v)}; }
        Vec operator/(Vec o) const noexcept { return {_mm256_div_pd(v, o.v)}; }
    };

    struct Mask {
        __m256d v;
        Mask operator|(Mask o) const noexcept { return {_mm256_or_pd(v, o.v)}; }
    };
    static Mask less_equal(Vec a, Vec b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LE_OQ)}; }
    static Vec select(Mask m, Vec a, Vec b) noexcept { return {_mm256_blendv_pd(b.v, a.v, m.v)}; }
    static bool all(Mask m) noexcept { return _mm256_movemask_pd(m.v) == 15; }
    static bool any(Mask m) noexcept { return _mm256_movemask_pd(m.v) != 0; }
    static Vec abs(Vec a) noexcept { return {_mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v)}; }

    struct Keys {
        __m256i rk0[10];
        __m256i rk1[10];
    };

    static Keys make_keys(uint64_t seed) noexcept {
        Keys ks;
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        for (int r = 0; r < 10; ++r) {
            ks.rk0[r] = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(k0)));
            ks.rk1[r] = _mm256_set1_epi64x(static_cast<int64_t>(static_cast<uint64_t>(k1)));
            k0 += PHILOX_W0;
            k1 += PHILOX_W1;
        }
        return ks;
    }

    static Vec zero() noexcept { return {_mm256_setzero_pd()}; }
    static Vec splat(double x) noexcept { return {_mm256_set1_pd(x)}; }
    static Vec load(const double* p) noexcept { return {_mm256_load_pd(p)}; }
    static Vec loadu(const double* p) noexcept { return {_mm256_loadu_pd(p)}; }
    static void store(double* p, Vec x) noexcept { _mm256_store_pd(p, x.v); }
    static Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {_mm256_fmadd_pd(a.v, b.v, c.v)}; }
    static Vec max(Vec a, Vec b) noexcept { return {_mm256_max_pd(a.v, b.v)}; }
    static Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {_mm256_fnmadd_pd(a.v, b.v, c.v)}; }
    static Vec min(Vec a, Vec b) noexcept { return {_mm256_min_pd(a.v, b.v)}; }
    static Vec sqrt(Vec a) noexcept { return {_mm256_sqrt_pd(a.v)}; }
    static Vec round(Vec a) noexcept {
        return {_mm256_round_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)};
    }

    static __m256i integer(uint64_t x) noexcept { return _mm256_set1_epi64x(static_cast<int64_t>(x)); }

    // 2^k for an integer k in [-1022, 1023]: adding 2^52 + 1023 leaves k + 1023 in the lowest bits.
    static Vec power_of_two(Vec k) noexcept {
        const __m256d biased = _mm256_add_pd(k.v, _mm256_set1_pd(0x1p52 + 1023.0));
        return {_mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(biased), 52))};
    }
    // m in [sqrt(1/2), sqrt(2)) and e with x = 2^e m, for normal x > 0.
    static Vec mantissa(Vec x, Vec& e) noexcept {
        const __m256i root_half = integer(0x3FE6A09E667F3BCDULL);
        const __m256i shifted = _mm256_add_epi64(_mm256_sub_epi64(_mm256_castpd_si256(x.v), root_half),
                                                 integer(1023ULL << 52));
        const __m256i exponent = _mm256_or_si256(_mm256_srli_epi64(shifted, 52), integer(0x4330000000000000ULL));
        e.v = _mm256_sub_pd(_mm256_castsi256_pd(exponent), _mm256_set1_pd(0x1p52 + 1023.0));
        const __m256i fraction = _mm256_and_si256(shifted, integer(0x000FFFFFFFFFFFFFULL));
        return {_mm256_castsi256_pd(_mm256_add_epi64(fraction, root_half))};
    }

    static double sum(Vec a) noexcept {
        alignas(32) double out[4];
        _mm256_store_pd(out, a.v);
        return out[0] + out[1] + out[2] + out[3];
    }

    // Words 0 and 1 (in a) or 2 and 3 (in b) of the blocks of four paths, the lower one in the lower half.
    using Words = __m256i;

    static void philox(const Keys& keys, uint64_t path, uint32_t block, uint32_t stream, Words* a, Words* b) noexcept {
        const __m256i m0 = integer(PHILOX_M0), m1 = integer(PHILOX_M1);
        const __m256i counter = integer((static_cast<uint64_t>(stream) << 32) | block);
        // Eight paths at a time: one register alone would wait for the latency of the multiplications.
        for (size_t i = 0; i < tile / 4; i += 2) {
            const __m256i first = integer(path + 4 * i);
            __m256i a0 = _mm256_add_epi64(first, _mm256_set_epi64x(3, 2, 1, 0));
            __m256i a1 = _mm256_add_epi64(first, _mm256_set_epi64x(7, 6, 5, 4));
            __m256i b0 = counter, b1 = counter;
            for (int r = 0; r < 10; ++r) {
                const __m256i p0 = _mm256_mul_epu32(a0, m0), q0 = _mm256_mul_epu32(b0, m1);
                const __m256i p1 = _mm256_mul_epu32(a1, m0), q1 = _mm256_mul_epu32(b1, m1);
                a0 = mix(q0, a0, keys.rk0[r]);
                b0 = mix(p0, b0, keys.rk1[r]);
                a1 = mix(q1, a1, keys.rk0[r]);
                b1 = mix(p1, b1, keys.rk1[r]);
            }
            a[i] = a0;
            a[i + 1] = a1;
            b[i] = b0;
            b[i + 1] = b1;
        }
    }
    // Lower half: high word of the product ^ upper half of x ^ key. Upper half: low word of the product.
    static __m256i mix(__m256i product, __m256i x, __m256i key) noexcept {
        return _mm256_xor_si256(_mm256_shuffle_epi32(product, 0xB1), _mm256_xor_si256(_mm256_srli_epi64(x, 32), key));
    }

    // The arguments of box_muller. An integer below 2^52 written into the fraction of 2^52 gives the
    // double 2^52 + integer. The shifts leave twice the last 31 bits of the high word; the lowest bit
    // is then set, whatever the low word left there.
    static void uniforms(Words w, Vec& word, Vec& angle, Vec& sign) noexcept {
        const __m256i high = integer(0x4330000000000000ULL);
        word.v = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_blend_epi32(w, high, 0xAA)), _mm256_set1_pd(0x1p52 - 0.5));
        const __m256i odd = integer(0x4330000000000001ULL);
        const __m256i rest = _mm256_or_si256(_mm256_srli_epi64(_mm256_slli_epi64(w, 1), 32), odd);
        angle.v = _mm256_sub_pd(_mm256_castsi256_pd(rest), _mm256_set1_pd(0x1p52 + 0x1p31));
        const __m256i top = _mm256_and_si256(w, integer(0x8000000000000000ULL));
        sign.v = _mm256_or_pd(_mm256_castsi256_pd(top), _mm256_set1_pd(1.0));
    }

    // Tiled 64-lane Wichura AS241: central rational with Montgomery paired vdivpd,
    // followed by compacted AVX2 evaluation on only the ~15% tail lanes.
    static void inverse_normal(const double* u, double* z) noexcept {
        const __m256d zero_v = _mm256_setzero_pd();
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d half = _mm256_set1_pd(0.5);
        const __m256d sign_mask = _mm256_set1_pd(-0.0);
        const __m256d thresh = _mm256_set1_pd(0.425);
        const __m256d c_r0 = _mm256_set1_pd(0.180625);

        uint64_t tail_mask = 0;
        for (size_t i = 0; i < tile; i += 8) {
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
            alignas(32) double tp[tile], tz[tile];
            uint8_t tidx[tile];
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

extern const Kernel avx2_kernel = PathKernel<Avx2Simd>::table("avx2");

}  // namespace mcpricing
