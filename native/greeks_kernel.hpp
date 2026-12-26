#pragma once

#include "kernel.hpp"
#include "smooth_kernel.hpp"
#include "vector_math.hpp"

// Compiled split_greeks.remainder_derivatives: value, d/du, d2/du2 (u = log S0) and scale derivative
// in one tiled AVX2/scalar pass. Uses the same degree-10 Taylor expansion at `top` as SmoothKernel
// for A(x) (giving excess, first = A - A'/s, and second = A - 2 A'/s + A''/s^2 from one polynomial)
// plus one degree-10 polynomial for the scale term move(x). Falls back to the direct 6-node method
// whenever P_10(-0.20 / beta) > 0 so even A''(x) has truncation error below 2e-12.
namespace mcpricing {
namespace {

template <typename Simd>
struct GreeksKernel {
    using V = typename Simd::Vec;
    using M = Math<Simd>;
    using S = SmoothKernel<Simd>;
    static constexpr size_t W = Simd::width;
    static constexpr size_t T = SMOOTH_TILE;
    static constexpr size_t DEGREE = 10;

    struct Paths {
        size_t fixings;
        const double *means, *sds, *normals, *scale_means, *scale_sds;
        V start;         // log(spot / K)
        V s;             // conditional sd of log G
        V scale;         // 1 / s (1 for known paths)
        V projection;    // component of normals along u (= noise / s)
        V noise;         // sum_j w_j sd_j z_j
        V mean_moved;    // mean_j moved_j
        V scale_centre;  // sum_j w_j scale_means_j
        V scale_s;       // sum_j w_j^2 sd_j scale_sds_j / s

        // Expand A(top + d) - 1 -> c[0..10] and move(top + d) -> mv[0..10].
        void expand_all(V top, V (&c)[DEGREE + 1], V (&mv)[DEGREE + 1], V& last_beta) const noexcept {
            const double inverse = 1.0 / static_cast<double>(fixings);
            const V inv_s = scale, inv_s2 = inv_s * inv_s, two = Simd::splat(2.0);
            for (size_t k = 0; k <= DEGREE; ++k) {
                c[k] = Simd::zero();
                mv[k] = Simd::zero();
            }
            V alpha = start, beta = Simd::zero(), moved = Simd::zero(), cov_scale = Simd::zero();
            double left = static_cast<double>(fixings);
            for (size_t j = 0; j < fixings; ++j, left -= 1.0) {
                const V w = Simd::splat(left * inverse);
                const V sd = Simd::load(sds + j * T);
                const V z = Simd::load(normals + j * T);
                const V sm = Simd::load(scale_means + j * T);
                const V ss = Simd::load(scale_sds + j * T);
                const V direction = w * sd * inv_s;
                const V normal = Simd::fnmadd(direction, projection, z);
                alpha = alpha + Simd::fmadd(sd, normal, Simd::load(means + j * T));
                beta = Simd::fmadd(sd, direction, beta);
                moved = moved + Simd::fmadd(ss, z, sm);
                cov_scale = Simd::fmadd(w * sd, ss, cov_scale);

                const V loading = beta * inv_s;
                const V q_j = two * Simd::fnmadd(loading, scale_s, cov_scale * inv_s);  // scale_loading * s
                const V scale_loading = q_j * inv_s;
                const V fixed = Simd::fnmadd(scale_loading, noise, Simd::fnmadd(loading, mean_moved, moved));
                const V u_j = Simd::fmadd(q_j, top, fixed);

                const V l = Simd::fmadd(beta, top, alpha);
                V excess;
                const V stock = M::exp(l, excess);
                c[0] = c[0] + (excess - l);
                mv[0] = mv[0] + stock * u_j;

                // Accumulate sum_j stock * beta^k and sum_j stock * (u_j * beta^k + k * q_j * beta^{k-1})
                // Wait: mv[k] holds raw sum_j stock * (u_j * beta^k / k! + q_j * beta^{k-1} / (k-1)!),
                // so we accumulate u_j * stock * beta^k in mv[k] and q_j * stock * beta^{k-1} * k in mv[k]!
                const V b2 = beta * beta;
                V p_odd = stock * beta;        // stock * beta^1
                V p_even = p_odd * beta;       // stock * beta^2
                V p_prev_odd = stock;          // stock * beta^0
                V p_prev_even = p_odd;         // stock * beta^1
                add_greeks_powers<1>(p_odd, p_even, p_prev_odd, p_prev_even, b2, u_j, q_j, c, mv);
            }
            double factor = inverse;
            for (size_t k = 0; k <= DEGREE; ++k) {
                const V f = Simd::splat(factor);
                c[k] = c[k] * f;
                mv[k] = mv[k] * f;
                factor /= static_cast<double>(k + 1);
            }
            last_beta = beta;
        }

        template <size_t k>
        static void add_greeks_powers(V p0, V p1, V prev0, V prev1, V b2, V u, V q,
                                      V (&c)[DEGREE + 1], V (&mv)[DEGREE + 1]) noexcept {
            c[k] = c[k] + p0;
            mv[k] = Simd::fmadd(u, p0, Simd::fmadd(Simd::splat(static_cast<double>(k)) * q, prev0, mv[k]));
            if constexpr (k < DEGREE) {
                c[k + 1] = c[k + 1] + p1;
                mv[k + 1] = Simd::fmadd(u, p1, Simd::fmadd(Simd::splat(static_cast<double>(k + 1)) * q, prev1, mv[k + 1]));
            }
            if constexpr (k + 2 <= DEGREE) {
                const V next0 = p0 * b2;
                add_greeks_powers<k + 2>(next0, p1 * b2, p1, next0, b2, u, q, c, mv);
            }
        }

        // Direct evaluation at x for all four integrand quantities: (A - 1, A', A'', move) or (A - 1, A') for Newton.
        void eval_direct(V x, V& excess_out, V& first_out, V& second_c_out, V& move_out, V& slope_out) const noexcept {
            const double inverse = 1.0 / static_cast<double>(fixings);
            const V inv_s = scale, two = Simd::splat(2.0), one = Simd::splat(1.0);
            V alpha = start, beta = Simd::zero(), moved = Simd::zero(), cov_scale = Simd::zero();
            V sum_ex = Simd::zero(), sum_f = Simd::zero(), sum_sc = Simd::zero(), sum_mv = Simd::zero(), sum_sl = Simd::zero();
            double left = static_cast<double>(fixings);
            for (size_t j = 0; j < fixings; ++j, left -= 1.0) {
                const V w = Simd::splat(left * inverse);
                const V sd = Simd::load(sds + j * T);
                const V z = Simd::load(normals + j * T);
                const V sm = Simd::load(scale_means + j * T);
                const V ss = Simd::load(scale_sds + j * T);
                const V direction = w * sd * inv_s;
                const V normal = Simd::fnmadd(direction, projection, z);
                alpha = alpha + Simd::fmadd(sd, normal, Simd::load(means + j * T));
                beta = Simd::fmadd(sd, direction, beta);
                moved = moved + Simd::fmadd(ss, z, sm);
                cov_scale = Simd::fmadd(w * sd, ss, cov_scale);

                const V loading = beta * inv_s;
                const V cj = one - loading;
                const V q_j = two * Simd::fnmadd(loading, scale_s, cov_scale * inv_s);
                const V fixed = Simd::fnmadd(q_j * inv_s, noise, Simd::fnmadd(loading, mean_moved, moved));

                const V l = Simd::fmadd(beta, x, alpha);
                V ex;
                const V stock = M::exp(l, ex);
                sum_ex = sum_ex + ex;
                sum_f = Simd::fmadd(stock, cj, sum_f);
                sum_sc = Simd::fmadd(stock * cj, cj, sum_sc);
                sum_mv = Simd::fmadd(stock, Simd::fmadd(q_j, x, fixed), sum_mv);
                sum_sl = Simd::fmadd(stock, beta, sum_sl);
            }
            const V inv_m = Simd::splat(inverse);
            excess_out = sum_ex * inv_m;
            first_out = sum_f * inv_m;
            second_c_out = sum_sc * inv_m;
            move_out = sum_mv * inv_m;
            slope_out = sum_sl * inv_m;
        }
    };

    template <size_t k = 2>
    static V taylor_curv(const V (&c)[DEGREE + 1], V d) noexcept {
        const V term = c[k] * Simd::splat(static_cast<double>(k * (k - 1)));
        if constexpr (k == DEGREE) {
            return term;
        } else {
            return Simd::fmadd(taylor_curv<k + 1>(c, d), d, term);
        }
    }

    static bool live(const Paths& p, V top, typename Simd::Mask ignore, double tolerance,
                     V& v0, V& v1, V& v2, V& v3) noexcept {
        V c[DEGREE + 1], mv[DEGREE + 1], beta;
        p.expand_all(top, c, mv, beta);
        const V bound = Simd::splat(-0.20) / beta;
        if (!Simd::all(Simd::less_equal(S::taylor(c, bound), Simd::zero()) | ignore)) {
            return direct(p, top, ignore, tolerance, v0, v1, v2, v3);
        }
        const V root = Simd::sqrt(Simd::max(Simd::zero(), Simd::fnmadd(Simd::splat(4.0) * c[0], c[2], c[1] * c[1])));
        V d = Simd::max(Simd::splat(-2.0) * c[0] / (c[1] + root), bound);
        for (int i = 0; i < 6; ++i) {
            const V step = S::taylor(c, d) / S::taylor_slope(c, d);
            d = d - step;
            if (Simd::all(Simd::less_equal(Simd::abs(step), Simd::splat(-1e-7) * d) | ignore)) break;
        }
        const V low = top + d;
        const V half = Simd::splat(0.5) * (top - low);
        const V inv_s = p.scale, inv_s2 = inv_s * inv_s, one = Simd::splat(1.0), two = Simd::splat(2.0);
        constexpr double NODES[] = {-0.932469514203152, -0.6612093864662645, -0.23861918608319693,
                                    0.23861918608319693, 0.6612093864662645, 0.932469514203152};
        constexpr double WEIGHTS[] = {0.17132449237917025, 0.36076157304813855, 0.46791393457269104,
                                      0.46791393457269104, 0.36076157304813855, 0.17132449237917025};
        V t0 = Simd::zero(), t1 = Simd::zero(), t2 = Simd::zero(), t3 = Simd::zero();
        for (size_t i = 0; i < 6; ++i) {
            const V x = Simd::fmadd(half, Simd::splat(1.0 + NODES[i]), low);
            const V delta = x - top;
            const V ex = S::taylor(c, delta);
            const V avg = one + ex;
            const V ap = S::taylor_slope(c, delta);
            const V app = taylor_curv(c, delta);
            const V first = Simd::fnmadd(ap, inv_s, avg);
            const V second_c = Simd::fmadd(app, inv_s2, Simd::fnmadd(two * ap, inv_s, avg));
            const V move = S::taylor(mv, delta);
            const V wphi = Simd::splat(WEIGHTS[i]) * M::exp(Simd::splat(-0.5) * x * x);
            const V x_inv_s = x * inv_s;
            const V x2m1 = Simd::fmadd(x, x, Simd::splat(-1.0));
            t0 = Simd::fmadd(wphi, ex, t0);
            t1 = Simd::fmadd(wphi, Simd::fmadd(ex, x_inv_s, first), t1);
            t2 = Simd::fmadd(wphi, Simd::fmadd(ex * inv_s2, x2m1, Simd::fmadd(two * first, x_inv_s, second_c)), t2);
            t3 = Simd::fmadd(wphi, Simd::fmadd(ex * inv_s, Simd::fmadd(x, p.scale_centre, x2m1 * p.scale_s), move), t3);
        }
        const V ap_low = S::taylor_slope(c, d);
        const V first_low = one - ap_low * inv_s;
        const V edge = (first_low * first_low / ap_low) * M::exp(Simd::splat(-0.5) * low * low);
        const V norm = Simd::splat(0.398942280401432677940);  // 1 / sqrt(2 pi)
        v0 = (t0 * half) * norm;
        v1 = (t1 * half) * norm;
        v2 = Simd::fmadd(t2, half, edge) * norm;
        v3 = (t3 * half) * norm;
        return true;
    }

    static bool direct(const Paths& p, V top, typename Simd::Mask ignore, double tolerance,
                       V& v0, V& v1, V& v2, V& v3) noexcept {
        typename S::Paths sp{p.fixings, p.means, p.sds, p.normals, p.start, p.scale, p.projection};
        V low = top, a[2], beta;
        bool converged = false;
        for (int i = 0; i < 50; ++i) {
            sp.template expand<1, false>(low, a, beta);
            const V average = a[0] + Simd::splat(1.0);
            low = low - M::log(average) * (average / a[1]);
            if (Simd::all(Simd::less_equal(Simd::abs(a[0]), Simd::splat(tolerance)) | ignore)) {
                converged = true;
                break;
            }
        }
        if (!converged) return false;

        const V half = Simd::splat(0.5) * (top - low);
        const V inv_s = p.scale, inv_s2 = inv_s * inv_s, two = Simd::splat(2.0);
        constexpr double NODES[] = {-0.932469514203152, -0.6612093864662645, -0.23861918608319693,
                                    0.23861918608319693, 0.6612093864662645, 0.932469514203152};
        constexpr double WEIGHTS[] = {0.17132449237917025, 0.36076157304813855, 0.46791393457269104,
                                      0.46791393457269104, 0.36076157304813855, 0.17132449237917025};
        V t0 = Simd::zero(), t1 = Simd::zero(), t2 = Simd::zero(), t3 = Simd::zero();
        for (size_t i = 0; i < 6; ++i) {
            const V x = Simd::fmadd(half, Simd::splat(1.0 + NODES[i]), low);
            V ex, first, second_c, move, slope;
            p.eval_direct(x, ex, first, second_c, move, slope);
            const V wphi = Simd::splat(WEIGHTS[i]) * M::exp(Simd::splat(-0.5) * x * x);
            const V x_inv_s = x * inv_s;
            const V x2m1 = Simd::fmadd(x, x, Simd::splat(-1.0));
            t0 = Simd::fmadd(wphi, ex, t0);
            t1 = Simd::fmadd(wphi, Simd::fmadd(ex, x_inv_s, first), t1);
            t2 = Simd::fmadd(wphi, Simd::fmadd(ex * inv_s2, x2m1, Simd::fmadd(two * first, x_inv_s, second_c)), t2);
            t3 = Simd::fmadd(wphi, Simd::fmadd(ex * inv_s, Simd::fmadd(x, p.scale_centre, x2m1 * p.scale_s), move), t3);
        }
        V ex_l, first_l, sc_l, mv_l, slope_l;
        p.eval_direct(low, ex_l, first_l, sc_l, mv_l, slope_l);
        const V edge = (first_l * first_l / slope_l) * M::exp(Simd::splat(-0.5) * low * low);
        const V norm = Simd::splat(0.398942280401432677940);
        v0 = (t0 * half) * norm;
        v1 = (t1 * half) * norm;
        v2 = Simd::fmadd(t2, half, edge) * norm;
        v3 = (t3 * half) * norm;
        return true;
    }

    // n <= T paths; `work` holds 5 T fixings doubles, aligned to 32 bytes.
    // Writes 4 rows of length `row_stride` at out + r * row_stride + offset.
    static bool tile(const GreeksInput& in, size_t offset, size_t n, double* work,
                     double* out, size_t row_stride) noexcept {
        const size_t m = in.fixings;
        double *means = work, *sds = work + m * T, *normals = work + 2 * m * T;
        double *smeans = work + 3 * m * T, *ssds = work + 4 * m * T;
        struct alignas(32) Row {
            double x[T];
        } variance = {}, centre = {}, projection = {}, scale_centre = {}, scale_var = {}, moved = {}, sum_moved = {};
        const double inv_m = 1.0 / static_cast<double>(m);
        for (size_t j = 0; j < m; ++j) {
            const V weight = Simd::splat(static_cast<double>(m - j) * inv_m);
            S::read(in.means, j, offset, n, means + j * T);
            S::read(in.sds, j, offset, n, sds + j * T);
            S::read(in.normals, j, offset, n, normals + j * T);
            S::read(in.scale_means, j, offset, n, smeans + j * T);
            S::read(in.scale_sds, j, offset, n, ssds + j * T);
            for (size_t i = 0; i < T; i += W) {
                const V sd = Simd::load(sds + j * T + i);
                const V z = Simd::load(normals + j * T + i);
                const V sm = Simd::load(smeans + j * T + i);
                const V ss = Simd::load(ssds + j * T + i);
                const V wsd = weight * sd;
                Simd::store(variance.x + i, Simd::fmadd(wsd, wsd, Simd::load(variance.x + i)));
                Simd::store(centre.x + i, Simd::fmadd(weight, Simd::load(means + j * T + i), Simd::load(centre.x + i)));
                Simd::store(projection.x + i, Simd::fmadd(wsd, z, Simd::load(projection.x + i)));
                Simd::store(scale_centre.x + i, Simd::fmadd(weight, sm, Simd::load(scale_centre.x + i)));
                Simd::store(scale_var.x + i, Simd::fmadd(weight * wsd, ss, Simd::load(scale_var.x + i)));
                const V mv = Simd::load(moved.x + i) + Simd::fmadd(ss, z, sm);
                Simd::store(moved.x + i, mv);
                Simd::store(sum_moved.x + i, Simd::load(sum_moved.x + i) + mv);
            }
        }
        Row out0, out1, out2, out3;
        const V start = Simd::splat(in.log_moneyness), one = Simd::splat(1.0), strike = Simd::splat(in.strike);
        for (size_t i = 0; i < T && i < n; i += W) {
            const V distance = Simd::load(centre.x + i) + start;
            const V s = Simd::sqrt(Simd::load(variance.x + i));
            const auto known = Simd::less_equal(Simd::splat(38.0) * s, Simd::abs(distance));
            const V scale = one / Simd::select(known, one, s);
            const V noise = Simd::load(projection.x + i);
            const Paths p{m, means + i, sds + i, normals + i, smeans + i, ssds + i, start, s, scale,
                          noise * scale, noise, Simd::load(sum_moved.x + i) * Simd::splat(inv_m),
                          Simd::load(scale_centre.x + i), Simd::load(scale_var.x + i) * scale};
            V v0 = Simd::zero(), v1 = Simd::zero(), v2 = Simd::zero(), v3 = Simd::zero();
            const V top = Simd::zero() - distance * scale;
            if (!Simd::all(known) && !(in.series ? live(p, top, known, in.tolerance, v0, v1, v2, v3)
                                                 : direct(p, top, known, in.tolerance, v0, v1, v2, v3))) {
                return false;
            }
            if (Simd::any(known)) {
                V log_s = start, mv_k = Simd::zero(), sum_log = Simd::zero();
                V sum_stock = Simd::zero(), sum_smv = Simd::zero();
                for (size_t j = 0; j < m; ++j) {
                    const V sd = Simd::load(sds + j * T + i);
                    const V z = Simd::load(normals + j * T + i);
                    log_s = log_s + Simd::fmadd(sd, z, Simd::load(means + j * T + i));
                    mv_k = mv_k + Simd::fmadd(Simd::load(ssds + j * T + i), z, Simd::load(smeans + j * T + i));
                    sum_log = sum_log + log_s;
                    const V st = M::exp(log_s);
                    sum_stock = sum_stock + st;
                    sum_smv = Simd::fmadd(st, mv_k, sum_smv);
                }
                const V inv_mv = Simd::splat(inv_m);
                const V mean_log = sum_log * inv_mv;
                const V avg_s = sum_stock * inv_mv;
                const auto log_neg = Simd::less_equal(mean_log, Simd::zero());
                const auto log_zero = Simd::less_equal(Simd::zero(), mean_log);
                const auto avg_gt1 = Simd::less_equal(one, avg_s);
                const auto avg_eq1 = Simd::less_equal(avg_s, one);
                // inside iff mean_log < 0 and avg_s > 1
                const V in_flag = Simd::select(log_zero, Simd::zero(),
                                               Simd::select(avg_eq1, Simd::zero(),
                                                            Simd::select(log_neg, Simd::select(avg_gt1, one, Simd::zero()), Simd::zero())));
                const V slope = avg_s * in_flag;
                v0 = Simd::select(known, slope - in_flag, v0);
                v1 = Simd::select(known, slope, v1);
                v2 = Simd::select(known, slope, v2);
                v3 = Simd::select(known, (sum_smv * inv_mv) * in_flag, v3);
            }
            Simd::store(out0.x + i, v0 * strike);
            Simd::store(out1.x + i, v1 * strike);
            Simd::store(out2.x + i, v2 * strike);
            Simd::store(out3.x + i, v3 * strike);
        }
        double* r0 = out + offset;
        double* r1 = out + row_stride + offset;
        double* r2 = out + 2 * row_stride + offset;
        double* r3 = out + 3 * row_stride + offset;
        for (size_t i = 0; i < n; ++i) {
            r0[i] = out0.x[i];
            r1[i] = out1.x[i];
            r2[i] = out2.x[i];
            r3[i] = out3.x[i];
        }
        return true;
    }
};

}  // namespace
}  // namespace mcpricing
