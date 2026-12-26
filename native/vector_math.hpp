#pragma once

#include <cmath>
#include <cstddef>

// Elementary functions for both units, written on the operations of a Simd type.
// Polynomials and their errors come from native/polynomials.py; tests/test_native.py compares what
// is computed with them to the C and NumPy libraries. Unnamed namespace: see kernel.hpp.
namespace mcpricing {
namespace {

// relative error below 8.0e-15
constexpr double COSH[] = {0.500000000000004, 0.04166666666586757, 0.0013888889144564875, 2.4801301035718758e-05, 2.768809061336808e-07};
// relative error below 3.9e-17
constexpr double SINH[] = {1.0, 0.1666666666666722, 0.008333333333075146, 0.00019841270281832442, 2.7556979476271894e-06, 2.517282043357941e-08};
// absolute error below 2.0e-15
constexpr double COS[] = {0.9999999999999981, -0.49999999999989936, 0.04166666666580973, -0.0013888888861087183, 2.4801582870372985e-05, -2.7556935431582117e-07, 2.085831802290141e-09, -1.1007956573034519e-11};
// relative error below 7.8e-14
constexpr double SIN[] = {0.9999999999999496, -0.16666666666466673, 0.00833333332035835, -0.00019841266683130672, 2.7556952912858047e-06, -2.503026818882279e-08, 1.54112197466489e-10};
// relative error below 2.7e-14
constexpr double ATANH[] = {0.9999999999999736, 0.3333333333978963, 0.1999999744591619, 0.14286083072937864, 0.11087124955038745, 0.09804047819876527};

constexpr double LN2 = 0.693147180559945309417;
constexpr double LN2_HIGH = 6.93147180369123816490e-01;  // LN2 = LN2_HIGH + LN2_LOW, k LN2_HIGH is exact
constexpr double LN2_LOW = 1.90821492927058770002e-10;

template <typename Simd>
struct Math {
    using V = typename Simd::Vec;

    // Horner's rule. Recursion instead of a loop: Visual C++ would not unroll the loop.
    template <size_t N, size_t K = N - 1>
    static V polynomial(const double (&c)[N], V x) noexcept {
        if constexpr (K == 0) {
            return Simd::splat(c[N - 1]);
        } else {
            return Simd::fmadd(polynomial<N, K - 1>(c, x), x, Simd::splat(c[N - 1 - K]));
        }
    }

    // exp(x) and exp(-x) from the even and the odd part, for |x| <= 1/2.
    static void exp_small(V x, V& up, V& down) noexcept {
        const V y = x * x;
        const V even = Simd::fmadd(y, polynomial(COSH, y), Simd::splat(1.0)), odd = x * polynomial(SINH, y);
        up = even + odd;
        down = even - odd;
    }
    static V exp_small(V x) noexcept {
        const V y = x * x;
        return Simd::fmadd(x, polynomial(SINH, y), Simd::fmadd(y, polynomial(COSH, y), Simd::splat(1.0)));
    }

    // x = k LN2 + r with |r| <= LN2 / 2. Clamping keeps 2^k finite; NaN passes through.
    static V reduce(V x, V& k) noexcept {
        x = Simd::min(Simd::splat(709.0), Simd::max(Simd::splat(-708.0), x));
        k = Simd::round(x * Simd::splat(1.0 / LN2));
        return Simd::fnmadd(k, Simd::splat(LN2_LOW), Simd::fnmadd(k, Simd::splat(LN2_HIGH), x));
    }
    static V exp(V x) noexcept {
        V k;
        const V r = reduce(x, k);
        V val = exp_small(r) * Simd::power_of_two(k);
        val = Simd::select(Simd::less_equal(x, Simd::splat(-708.4)), Simd::zero(), val);
        return Simd::select(Simd::less_equal(Simd::splat(709.78), x), Simd::splat(HUGE_VAL), val);
    }
    // exp(x), and exp(x) - 1 without cancellation.
    static V exp(V x, V& minus_one) noexcept {
        V k;
        const V r = reduce(x, k), y = r * r, power = Simd::power_of_two(k);
        const V small = Simd::fmadd(r, polynomial(SINH, y), y * polynomial(COSH, y));  // exp(r) - 1
        const auto under = Simd::less_equal(x, Simd::splat(-708.4));
        const auto over = Simd::less_equal(Simd::splat(709.78), x);
        const V inf = Simd::splat(HUGE_VAL);
        minus_one = Simd::fmadd(power, small, power - Simd::splat(1.0));
        minus_one = Simd::select(under, Simd::splat(-1.0), minus_one);
        minus_one = Simd::select(over, inf, minus_one);
        V val = Simd::fmadd(power, small, power);
        val = Simd::select(under, Simd::zero(), val);
        return Simd::select(over, inf, val);
    }
    static void exp(V x, V& up, V& down) noexcept {
        V k;
        exp_small(reduce(x, k), up, down);
        const auto under = Simd::less_equal(x, Simd::splat(-708.4));
        const auto over = Simd::less_equal(Simd::splat(709.78), x);
        const V inf = Simd::splat(HUGE_VAL);
        up = up * Simd::power_of_two(k);
        up = Simd::select(under, Simd::zero(), up);
        up = Simd::select(over, inf, up);
        down = down * Simd::power_of_two(Simd::zero() - k);
        down = Simd::select(over, Simd::zero(), down);
        down = Simd::select(under, inf, down);
    }

    // log(x) for normal x > 0, with full relative accuracy near 1.
    static V log(V x) noexcept {
        V e;
        const V m = Simd::mantissa(x, e);
        const V f = (m - Simd::splat(1.0)) / (m + Simd::splat(1.0));
        return Simd::fmadd(e, Simd::splat(LN2), Simd::splat(2.0) * f * polynomial(ATANH, f * f));
    }

    // Two standard normals by the method of Box and Muller. word is uniform on 1/2, 3/2, ..., 2^32 - 1/2,
    // angle on the odd integers between -2^31 and 2^31, which stand for half a turn; sign is +1 or -1.
    static void box_muller(V word, V angle, V sign, V& first, V& second) noexcept {
        V e;
        const V m = Simd::mantissa(word, e);  // word = 2^e m, m in [sqrt(1/2), sqrt(2))
        const V one = Simd::splat(1.0);
        const V f = (m - one) / (m + one);
        // -2 log(word / 2^32) = 2 LN2 (32 - e) - 4 atanh(f)
        const V square = Simd::fnmadd(Simd::splat(4.0) * f, polynomial(ATANH, f * f),
                                      Simd::splat(2.0 * LN2) * (Simd::splat(32.0) - e));
        const V radius = Simd::sqrt(square) * sign;
        const V x = angle * Simd::splat(3.14159265358979323846 / 4294967296.0);
        const V y = x * x;
        first = radius * polynomial(COS, y);
        second = radius * x * polynomial(SIN, y);
    }
};

}  // namespace
}  // namespace mcpricing
