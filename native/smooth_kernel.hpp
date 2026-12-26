#pragma once

#include "kernel.hpp"
#include "vector_math.hpp"

// conditioning.smoothed_remainder: for every path E[(A - K)^+ 1{G < K}] given the part of the
// normals that does not move log G. In units of K, with x the standard normal along that direction,
//
//     A(x) = mean over j of S_j(x),   S_j(x) = exp(alpha_j + beta_j x),   0 < beta_1 < ... < beta_m,
//
// and the value is the integral of (A(x) - 1) phi(x) from low, where A = 1, to top, where G = 1.
//
// NumPy evaluates A anew in every Newton step and at every quadrature node, about ten times m
// exponentials. But low is close to top: r = beta_m (top - low) is of the order of the variance
// of the log-prices across the fixings, 0.002 for a median monthly path at 20% volatility. So one
// pass over the fixings gives the Taylor coefficients of A at top,
//
//     c_k = mean over j of S_j(top) beta_j^k / k!,
//
// and everything else is arithmetic with one polynomial. A(top) - 1 is small, so it is not computed as
// a difference: log G = log K there means that the l_j = log(S_j / K) sum to zero, hence
//
//     A(top) - 1 = mean over j of (exp(l_j) - 1 - l_j),
//
// in which no term is negative. The first neglected term is at most
// r^11 / 11! of A, which itself exceeds 1 by the order of r. With r <= 1/4 the relative error of the
// value is thus of order r^10 / 11! < 3e-14. Paths with a larger r are done the way NumPy does them.
namespace mcpricing {
namespace {

template <typename Simd>
struct SmoothKernel {
    using V = typename Simd::Vec;
    using M = Math<Simd>;
    static constexpr size_t W = Simd::width;
    static constexpr size_t T = SMOOTH_TILE;
    static constexpr size_t DEGREE = 10;

    // Four or one of the paths, whose inputs lie in `work`, T to a row.
    struct Paths {
        size_t fixings;
        const double *means, *sds, *normals;
        V start;       // log(spot / K)
        V scale;       // 1 / standard deviation of log G
        V projection;  // component of the normals along the direction

        // c_0 = A(x) - 1 and, for k = 1 .. K, c_k = mean over j of S_j(x) beta_j^k / k!. AtTop: x is top.
        template <size_t K, bool AtTop>
        void expand(V x, V (&c)[K + 1], V& last_beta) const noexcept {
            const double inverse = 1.0 / static_cast<double>(fixings);
            for (V& value : c) value = Simd::zero();
            V alpha = start, beta = Simd::zero();
            double left = static_cast<double>(fixings);
            for (size_t j = 0; j < fixings; ++j, left -= 1.0) {
                const V sd = Simd::load(sds + j * T);
                const V direction = Simd::splat(left * inverse) * sd * scale;
                const V normal = Simd::fnmadd(direction, projection, Simd::load(normals + j * T));
                alpha = alpha + Simd::fmadd(sd, normal, Simd::load(means + j * T));
                beta = Simd::fmadd(sd, direction, beta);
                const V l = Simd::fmadd(beta, x, alpha);
                V excess;
                const V stock = M::exp(l, excess);
                c[0] = c[0] + (AtTop ? excess - l : excess);
                if constexpr (K > 0) {
                    const V first = stock * beta;
                    add_powers<1, K>(first, first * beta, beta * beta, c);
                }
            }
            double factor = inverse;
            for (size_t k = 0; k <= K; ++k) {
                c[k] = c[k] * Simd::splat(factor);
                factor /= static_cast<double>(k + 1);
            }
            last_beta = beta;
        }

        // Adds a, b, a square, b square, ... to c_k, c_{k+1}, ...: two chains of products, so that
        // each multiplication waits for half as many others as in one chain of powers of beta.
        template <size_t k, size_t K>
        static void add_powers(V a, V b, V square, V (&c)[K + 1]) noexcept {
            c[k] = c[k] + a;
            if constexpr (k < K) c[k + 1] = c[k + 1] + b;
            if constexpr (k + 2 <= K) add_powers<k + 2, K>(a * square, b * square, square, c);
        }
    };

    template <size_t k = 0>
    static V taylor(const V (&c)[DEGREE + 1], V d) noexcept {
        if constexpr (k == DEGREE) {
            return c[k];
        } else {
            return Simd::fmadd(taylor<k + 1>(c, d), d, c[k]);
        }
    }
    template <size_t k = 1>
    static V taylor_slope(const V (&c)[DEGREE + 1], V d) noexcept {
        const V term = c[k] * Simd::splat(static_cast<double>(k));
        if constexpr (k == DEGREE) {
            return term;
        } else {
            return Simd::fmadd(taylor_slope<k + 1>(c, d), d, term);
        }
    }

    // Integral over [low, top] of excess(x) phi(x) by six Gauss-Legendre nodes, as in conditioning.py.
    template <typename Excess>
    static V integrate(V low, V top, const Excess& excess) noexcept {
        constexpr double NODES[] = {-0.932469514203152, -0.6612093864662645, -0.23861918608319693,
                                    0.23861918608319693, 0.6612093864662645, 0.932469514203152};
        constexpr double WEIGHTS[] = {0.17132449237917025, 0.36076157304813855, 0.46791393457269104,
                                      0.46791393457269104, 0.36076157304813855, 0.17132449237917025};
        const V half = Simd::splat(0.5) * (top - low);
        V total = Simd::zero();
        for (size_t i = 0; i < 6; ++i) {
            const V x = Simd::fmadd(half, Simd::splat(1.0 + NODES[i]), low);
            total = Simd::fmadd(Simd::splat(WEIGHTS[i]) * excess(x), M::exp(Simd::splat(-0.5) * x * x), total);
        }
        return total * half * Simd::splat(0.398942280401432677940);  // 1 / sqrt(2 pi)
    }

    // The value in units of K. False if Newton's method fails on a path that is not to be ignored.
    static bool live(const Paths& p, V top, typename Simd::Mask ignore, double tolerance, V& value) noexcept {
        V c[DEGREE + 1], beta;
        p.template expand<DEGREE, true>(top, c, beta);
        // On [-0.25 / beta, 0] every term T_10(-u) has strictly positive first and second derivatives,
        // so P_10 is strictly increasing and convex there. It has a root in [-0.25 / beta, 0] iff
        // P_10(-0.25 / beta) <= 0 (which also excludes overflow/NaN in c and guarantees the true
        // root satisfies beta * |d| <= 0.25 with relative truncation error <= 0.25^10 e^0.25 / 11! < 3.1e-14).
        const V bound = Simd::splat(-0.25) / beta;
        if (!Simd::all(Simd::less_equal(taylor(c, bound), Simd::zero()) | ignore)) {
            return direct(p, top, ignore, tolerance, value);
        }
        const V root = Simd::sqrt(Simd::max(Simd::zero(), Simd::fnmadd(Simd::splat(4.0) * c[0], c[2], c[1] * c[1])));
        V d = Simd::max(Simd::splat(-2.0) * c[0] / (c[1] + root), bound);
        for (int i = 0; i < 6; ++i) {
            const V step = taylor(c, d) / taylor_slope(c, d);
            d = d - step;
            if (Simd::all(Simd::less_equal(Simd::abs(step), Simd::splat(-1e-4) * d) | ignore)) break;
        }
        value = integrate(top + d, top, [&](V x) { return taylor(c, x - top); });
        return true;
    }

    // The method of conditioning.py: Newton on log A, one more step once |A - 1| <= tolerance.
    static bool direct(const Paths& p, V top, typename Simd::Mask ignore, double tolerance, V& value) noexcept {
        V low = top, a[2], beta;
        for (int i = 0; i < 50; ++i) {
            p.template expand<1, false>(low, a, beta);
            const V average = a[0] + Simd::splat(1.0);
            low = low - M::log(average) * (average / a[1]);
            if (Simd::all(Simd::less_equal(Simd::abs(a[0]), Simd::splat(tolerance)) | ignore)) {
                value = integrate(low, top, [&](V x) {
                    V excess[1];
                    p.template expand<0, false>(x, excess, beta);
                    return excess[0];
                });
                return true;
            }
        }
        return false;
    }

    // n <= T paths; `work` holds 3 T fixings doubles, aligned to 32 bytes.
    static bool tile(const SmoothInput& in, size_t offset, size_t n, double* work, double* out) noexcept {
        const size_t m = in.fixings;
        double *means = work, *sds = work + m * T, *normals = work + 2 * m * T;
        struct alignas(32) Row {
            double x[T];
        } variance = {}, centre = {}, projection = {};
        for (size_t j = 0; j < m; ++j) {
            const V weight = Simd::splat(static_cast<double>(m - j) / static_cast<double>(m));
            read(in.means, j, offset, n, means + j * T);
            read(in.sds, j, offset, n, sds + j * T);
            read(in.normals, j, offset, n, normals + j * T);
            for (size_t i = 0; i < T; i += W) {
                const V w = weight * Simd::load(sds + j * T + i);
                Simd::store(variance.x + i, Simd::fmadd(w, w, Simd::load(variance.x + i)));
                Simd::store(centre.x + i, Simd::fmadd(weight, Simd::load(means + j * T + i), Simd::load(centre.x + i)));
                Simd::store(projection.x + i, Simd::fmadd(w, Simd::load(normals + j * T + i), Simd::load(projection.x + i)));
            }
        }
        const V start = Simd::splat(in.log_moneyness), one = Simd::splat(1.0);
        for (size_t i = 0; i < T && i < n; i += W) {
            // M - log K and s, the conditional mean and standard deviation of log G. G is taken as known
            // if K is 38 standard deviations away: the normal density is below 1e-313 there.
            const V distance = Simd::load(centre.x + i) + start, s = Simd::sqrt(Simd::load(variance.x + i));
            const auto known = Simd::less_equal(Simd::splat(38.0) * s, Simd::abs(distance));
            const V scale = one / Simd::select(known, one, s);
            Paths p{m, means + i, sds + i, normals + i, start, scale, Simd::load(projection.x + i) * scale};
            V value = Simd::zero();
            const V top = Simd::zero() - distance * scale;
            if (!Simd::all(known) && !(in.series ? live(p, top, known, in.tolerance, value)
                                                 : direct(p, top, known, in.tolerance, value))) return false;
            if (Simd::any(known)) {
                p.projection = Simd::zero();
                V average[1], beta;  // A - 1
                p.template expand<0, false>(Simd::zero(), average, beta);
                const V log_geometric = distance + Simd::load(projection.x + i);
                const V excess = Simd::max(average[0], Simd::zero());
                value = Simd::select(known, Simd::select(Simd::less_equal(Simd::zero(), log_geometric), Simd::zero(), excess), value);
            }
            Simd::store(variance.x + i, value * Simd::splat(in.strike));
        }
        for (size_t i = 0; i < n; ++i) out[i] = variance.x[i];
        return true;
    }

    // Row j of an input for n paths; the last one is repeated to fill the tile.
    static void read(const Matrix& a, size_t j, size_t offset, size_t n, double* to) noexcept {
        const double* from = a.data + static_cast<ptrdiff_t>(j) * a.row + static_cast<ptrdiff_t>(offset) * a.column;
        if (a.column == 1 && n == T) {
            for (size_t i = 0; i < T; i += W) Simd::store(to + i, Simd::loadu(from + i));
        } else if (a.column == 0) {
            for (size_t i = 0; i < T; i += W) Simd::store(to + i, Simd::splat(*from));
        } else {
            for (size_t i = 0; i < T; ++i) to[i] = from[static_cast<ptrdiff_t>(i < n ? i : n - 1) * a.column];
        }
    }
};

}  // namespace
}  // namespace mcpricing
