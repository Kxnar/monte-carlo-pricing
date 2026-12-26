#pragma once

#include "kernel.hpp"
#include "vector_math.hpp"

// The qe scheme of heston_paths.return_moments, whose formulas and names it follows: Andersen's
// quadratic-exponential step for the variance with his martingale correction. NumPy sorts the paths
// into the two branches with index arrays. Here a vector whose paths all take one branch computes
// only that one, and a mixed vector computes both and selects.
namespace mcpricing {
namespace {

template <typename Simd>
struct QeKernel {
    using V = typename Simd::Vec;
    using M = Math<Simd>;
    static constexpr size_t W = Simd::width;
    static constexpr size_t T = QE_TILE;

    struct alignas(32) Row {
        double x[T];
    };

    // P(Z > z), the approximation of heston_paths.upper_normal.
    static V upper_normal(V z) noexcept {
        constexpr double SERIES[] = {-1.26551223, 1.00002368, .37409196, .09678418, -.18628806,
                                     .27886807, -1.13520398, 1.48851587, -.82215223, .17087277};
        const V one = Simd::splat(1.0), half = Simd::splat(0.5);
        const V y = Simd::abs(z) * Simd::splat(0.707106781186547524401);
        const V t = one / Simd::fmadd(half, y, one);
        const V tail = half * t * M::exp(Simd::fnmadd(y, y, M::polynomial(SERIES, t)));
        return Simd::select(Simd::less_equal(Simd::zero(), z), tail, one - tail);
    }

    // One step of the paths in v. `margin` is positive where the martingale correction exists.
    static void step(const QeStep& s, V& v, V& drift, V& area, V z, V& margin) noexcept {
        const V zero = Simd::zero(), one = Simd::splat(1.0), moment = Simd::splat(s.moment);
        const V mean = Simd::fmadd(v, Simd::splat(s.decay), Simd::splat(s.shift));
        const V variance = Simd::fmadd(v, Simd::splat(s.variance_slope), Simd::splat(s.variance_shift));
        const V square = mean * mean;
        const auto quadratic = Simd::less_equal(variance, Simd::splat(1.5) * square);  // psi <= 1.5
        V next = zero, log_moment = zero;
        margin = one;
        if (Simd::any(quadratic)) {  // a (b + z)^2
            const V ratio = (square + square) / variance, less = ratio - one;
            const V b2 = less + Simd::sqrt(ratio * less);
            const V a = mean / (one + b2), root = Simd::sqrt(b2) + z;
            next = a * root * root;
            const V tilt = moment * a;
            margin = Simd::fnmadd(Simd::splat(2.0), tilt, one);
            log_moment = Simd::fnmadd(Simd::splat(0.5), M::log(margin), tilt * b2 / margin);
        }
        if (!Simd::all(quadratic)) {  // mass p at zero, exponential above
            const V scale = one / (variance + square);
            const V p = (variance - square) * scale, rest = (square + square) * scale;
            const V rate = rest / mean, room = rate - moment;
            const V jump = Simd::max(zero, M::log(rest / upper_normal(z))) / rate;
            const V log_jump = M::log(Simd::fmadd(rest, rate / room, p));
            next = Simd::select(quadratic, next, jump);
            log_moment = Simd::select(quadratic, log_moment, log_jump);
            margin = Simd::select(quadratic, margin, room);
        }
        drift = drift + Simd::fmadd(Simd::splat(s.c2), next, Simd::fnmadd(Simd::splat(s.half_noise), v, zero - log_moment));
        area = area + Simd::splat(s.half_step) * (v + next);
        v = next;
    }

    // Means and standard deviations of the log-returns of paths offset .. offset + n - 1, n <= T.
    static bool tile(const QeInput& in, size_t offset, size_t n, double* means, double* sds, size_t row) noexcept {
        Row v, drift, area, z;
        for (double& x : v.x) x = in.v0;
        for (size_t k = 0; k < in.fixings; ++k) {
            const QeStep& s = in.intervals[k];
            drift = {};
            area = {};
            for (size_t j = 0; j < in.steps; ++j) {
                const double* from = in.normals + static_cast<ptrdiff_t>(k) * in.fixing_stride +
                                     static_cast<ptrdiff_t>(j) * in.step_stride + static_cast<ptrdiff_t>(offset) * in.path_stride;
                const bool direct = in.path_stride == 1 && n == T;
                if (!direct) {
                    for (size_t i = 0; i < T; ++i) z.x[i] = from[static_cast<ptrdiff_t>(i < n ? i : n - 1) * in.path_stride];
                    from = z.x;
                }
                V least = Simd::splat(1.0);
                for (size_t i = 0; i < T; i += W) {
                    V a = Simd::load(v.x + i), b = Simd::load(drift.x + i), c = Simd::load(area.x + i), margin;
                    step(s, a, b, c, Simd::loadu(from + i), margin);
                    Simd::store(v.x + i, a);
                    Simd::store(drift.x + i, b);
                    Simd::store(area.x + i, c);
                    least = Simd::min(least, margin);
                }
                if (Simd::any(Simd::less_equal(least, Simd::zero()))) return false;
            }
            const V growth = Simd::splat(s.growth), share = Simd::splat(in.independent);
            for (size_t i = 0; i < T; i += W) {
                Simd::store(drift.x + i, growth + Simd::load(drift.x + i));
                Simd::store(area.x + i, Simd::sqrt(share * Simd::load(area.x + i)));
            }
            for (size_t i = 0; i < n; ++i) {
                means[k * row + offset + i] = drift.x[i];
                sds[k * row + offset + i] = area.x[i];
            }
        }
        return true;
    }
};

}  // namespace
}  // namespace mcpricing
