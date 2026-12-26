#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

// Compiled Heston Riccati recursion and double-exponential Fourier integral for
// conditioning.heston_known_part and split_greeks._heston_known.
// Lives in engine.cpp (baseline ISA) so kernel_avx2.cpp keeps its single symbol.
namespace mcpricing {

struct HestonParams {
    double spot, rate, dividend, v0, kappa, theta, xi, rho;
};

namespace detail {

using Complex = std::complex<double>;
constexpr double PI = 3.141592653589793238462643383279502884;

inline Complex cexpm1(Complex z) noexcept {
    const double x = z.real(), y = z.imag();
    const double s = std::sin(0.5 * y);
    const double ex = std::exp(x);
    return {std::expm1(x) * std::cos(y) - 2.0 * s * s, ex * std::sin(y)};
}

inline Complex clog1p(Complex z) noexcept {
    const double x = z.real(), y = z.imag();
    return {0.5 * std::log1p(2.0 * x + x * x + y * y), std::atan2(y, 1.0 + x)};
}

// Fast complex division without Smith's scaling when |b|^2 is normal; falls back to std::complex otherwise.
inline Complex fast_cdiv(Complex a, Complex b) noexcept {
    const double d = b.real() * b.real() + b.imag() * b.imag();
    if (d > 1e-200 && d < 1e200) {
        const double inv = 1.0 / d;
        return {(a.real() * b.real() + a.imag() * b.imag()) * inv,
                (a.imag() * b.real() - a.real() * b.imag()) * inv};
    }
    return a / b;
}

inline double cnorm(Complex z) noexcept {
    return z.real() * z.real() + z.imag() * z.imag();
}

struct RiccatiBase {
    Complex a, beta, d, decay, E, row_const, beta_minus_d, two_d;
    double tau, inv_xi2, two_kt_inv_xi2;
};

inline RiccatiBase make_riccati_base(const HestonParams& m, Complex a, double tau) noexcept {
    const double xi2 = m.xi * m.xi, inv_xi2 = 1.0 / xi2;
    const double kt_inv_xi2 = (m.kappa * m.theta) * inv_xi2;
    const Complex beta = m.kappa - (m.rho * m.xi) * a;
    const Complex d = std::sqrt(beta * beta - xi2 * (a * a - a));
    const Complex beta_minus_d = beta - d;
    const Complex neg_dtau = -d * tau;
    const Complex decay = std::exp(neg_dtau);
    const Complex E = (d.real() == 0.0 && d.imag() == 0.0) ? Complex(tau, 0.0) : fast_cdiv(-cexpm1(neg_dtau), d);
    const Complex row_const = ((m.rate - m.dividend) * tau) * a + kt_inv_xi2 * (beta_minus_d * tau);
    return {a, beta, d, decay, E, row_const, beta_minus_d, 2.0 * d, tau, inv_xi2, 2.0 * kt_inv_xi2};
}

inline std::pair<Complex, Complex> riccati_full(const HestonParams& m, Complex a, Complex b, double tau) noexcept {
    const double xi2 = m.xi * m.xi, inv_xi2 = 1.0 / xi2;
    const Complex beta = m.kappa - (m.rho * m.xi) * a;
    const Complex d = std::sqrt(beta * beta - xi2 * (a * a - a));
    const Complex beta_minus_d = beta - d;
    const Complex c = beta_minus_d - xi2 * b;
    const Complex c_plus_2d = c + 2.0 * d;
    const double nc = cnorm(c);
    const bool short_step = nc * (tau * tau) <= 1.0;
    const bool inside = nc < cnorm(c_plus_2d);
    if (!(short_step || inside)) {
        const auto first = riccati_full(m, a, b, 0.5 * tau);
        const auto second = riccati_full(m, a, first.second, 0.5 * tau);
        return {first.first + second.first, second.second};
    }
    const Complex neg_dtau = -d * tau;
    const Complex decay = std::exp(neg_dtau);
    const Complex E = (d.real() == 0.0 && d.imag() == 0.0) ? Complex(tau, 0.0) : fast_cdiv(-cexpm1(neg_dtau), d);
    // When |g| < 1 (inside), both 1 - g and 1 - g*decay lie in the open right half-plane,
    // so log(1 - g*decay) - log(1 - g) == log((1 - g*decay)/(1 - g)) == log1p(0.5 * c * E)
    // identically in both the short_step and inside branches.
    const Complex half_cE = 0.5 * c * E;
    const Complex log_ratio = clog1p(half_cE);
    const Complex D = (beta_minus_d - fast_cdiv(c * decay, Complex(1.0 + half_cE.real(), half_cE.imag()))) * inv_xi2;
    const Complex integ = (beta_minus_d * tau - 2.0 * log_ratio) * inv_xi2;
    return {((m.rate - m.dividend) * tau) * a + (m.kappa * m.theta) * integ, D};
}

inline void riccati_with_base(const HestonParams& m, const RiccatiBase& base,
                              Complex& A_r, Complex& D_r, double& norm_prod) noexcept {
    const double xi2 = m.xi * m.xi;
    const Complex c = base.beta_minus_d - xi2 * D_r;
    const double nc = cnorm(c);
    const bool short_step = nc * (base.tau * base.tau) <= 1.0;
    const bool inside = nc < cnorm(c + base.two_d);
    if (!(short_step || inside)) {
        const auto first = riccati_full(m, base.a, D_r, 0.5 * base.tau);
        const auto second = riccati_full(m, base.a, first.second, 0.5 * base.tau);
        A_r += first.first + second.first;
        D_r = second.second;
        return;
    }
    const Complex half_cE = 0.5 * c * base.E;
    const double x = half_cE.real(), y = half_cE.imag();
    const double delta = 2.0 * x + x * x + y * y;
    const double im_log = std::atan2(y, 1.0 + x);
    double re_log = 0.0;
    if (std::abs(delta) > 1e-3 && norm_prod > 1e-100 && norm_prod < 1e100) {
        norm_prod *= (1.0 + delta);
    } else {
        re_log = 0.5 * std::log1p(delta);
    }
    A_r += base.row_const - base.two_kt_inv_xi2 * Complex(re_log, im_log);
    D_r = (base.beta_minus_d - fast_cdiv(c * base.decay, Complex(1.0 + x, y))) * base.inv_xi2;
}

inline void check_moments(const HestonParams& m, const std::vector<double>& gaps, double c) {
    const size_t n = gaps.size();
    const double xi2 = m.xi * m.xi;
    std::vector<double> D;
    D.reserve(n + 1);
    D.push_back(0.0);
    for (size_t idx = n; idx-- > 0;) {
        D.push_back(D[0]);
        const double w = static_cast<double>(n - idx) / static_cast<double>(n);
        const double tau = gaps[idx];
        for (size_t r = 0; r < D.size(); ++r) {
            const double a = c * w + (r == 0 ? 0.0 : 1.0);
            const double beta = m.kappa - m.rho * m.xi * a;
            const double p = beta - xi2 * D[r];
            const double sq = beta * beta - xi2 * (a * a - a);
            const double d = std::sqrt(std::abs(sq));
            const double x = 0.5 * d * tau;
            bool ok;
            if (sq >= 0.0) {
                const double term = (x > 1e-9) ? (-std::expm1(-2.0 * x) / d) : tau;
                ok = (0.5 * (1.0 + std::exp(-2.0 * x)) + 0.5 * p * term) > 0.0;
            } else {
                ok = std::atan2(d, -p) > x;
            }
            if (!ok) throw std::domain_error("A moment of the average is infinite for these parameters and dates.");
            D[r] = riccati_full(m, Complex(a, 0.0), Complex(D[r], 0.0), tau).second.real();
        }
    }
}

// Evaluates (plain, stocks) = (E[(G/S0)^z], mean_j E[(S_j/S0)(G/S0)^z]) at one frequency z.
// Uses pre-allocated scratch buffers A, D, prod of size >= m + 1.
inline std::pair<Complex, Complex> joint_transform_one(const HestonParams& m, const std::vector<double>& gaps,
                                                       Complex z, std::vector<Complex>& A,
                                                       std::vector<Complex>& D,
                                                       std::vector<double>& prod) noexcept {
    const size_t n = gaps.size();
    const double inv_n = 1.0 / static_cast<double>(n);
    const double kt_inv_xi2 = (m.kappa * m.theta) / (m.xi * m.xi);
    A[0] = Complex(0.0, 0.0);
    D[0] = Complex(0.0, 0.0);
    prod[0] = 1.0;
    size_t rows = 1;
    for (size_t k = n; k-- > 0;) {
        A[rows] = A[0];
        D[rows] = D[0];
        prod[rows] = 1.0;
        ++rows;
        const double w = static_cast<double>(n - k) * inv_n;
        const double tau = gaps[k];
        const Complex a0 = z * w;
        const auto step0 = riccati_full(m, a0, D[0], tau);
        A[0] += step0.first;
        D[0] = step0.second;
        // All rows r = 1 .. rows - 1 share the exact same a = a0 + 1 and tau!
        const RiccatiBase base = make_riccati_base(m, a0 + 1.0, tau);
        for (size_t r = 1; r < rows; ++r) {
            riccati_with_base(m, base, A[r], D[r], prod[r]);
        }
    }
    const Complex plain = std::exp(A[0] + D[0] * m.v0);
    Complex sum_stocks(0.0, 0.0);
    for (size_t r = 1; r < rows; ++r) {
        const Complex exp_arg = A[r] + D[r] * m.v0 - Complex(kt_inv_xi2 * std::log(prod[r]), 0.0);
        sum_stocks += std::exp(exp_arg);
    }
    return {plain, sum_stocks * inv_n};
}

template <typename Eval>
inline std::vector<double> half_line_integrate(size_t n_rows, double tol, double scale, const Eval& eval) {
    // Coarse grid t = 0, 1, ..., 17 (matches heston.half_line)
    std::vector<double> coarse(18 * n_rows);
    std::vector<double> row_max(n_rows, 0.0);
    std::vector<double> buf(n_rows);
    for (int i = 0; i < 18; ++i) {
        const double t = static_cast<double>(i);
        const double u = scale * std::sinh(t);
        const double w = scale * std::cosh(t);
        eval(u, w, buf.data());
        for (size_t r = 0; r < n_rows; ++r) {
            coarse[static_cast<size_t>(i) * n_rows + r] = buf[r];
            const double a = std::abs(buf[r]);
            if (a > row_max[r]) row_max[r] = a;
        }
    }
    int end = 0;
    for (int i = 17; i >= 0; --i) {
        bool keep = false;
        for (size_t r = 0; r < n_rows; ++r) {
            if (std::abs(coarse[static_cast<size_t>(i) * n_rows + r]) > 1e-18 * row_max[r]) {
                keep = true;
                break;
            }
        }
        if (keep) {
            end = i + 1;
            break;
        }
    }
    if (end > 17) {
        throw std::domain_error("The Fourier integral does not decay; the maturity may be too short.");
    }
    std::vector<double> total(n_rows, 0.0);
    for (int i = 0; i < 18; ++i) {
        const double factor = (i == 0) ? 0.5 : 1.0;
        for (size_t r = 0; r < n_rows; ++r) {
            total[r] += factor * coarse[static_cast<size_t>(i) * n_rows + r];
        }
    }
    double step = 1.0;
    size_t points = 18;
    std::vector<double> add(n_rows);
    while (points < (1u << 15)) {
        step *= 0.5;
        std::fill(add.begin(), add.end(), 0.0);
        size_t added = 0;
        for (double t = step; t < static_cast<double>(end) - 1e-12 * step; t += 2.0 * step) {
            const double u = scale * std::sinh(t);
            const double w = scale * std::cosh(t);
            eval(u, w, buf.data());
            for (size_t r = 0; r < n_rows; ++r) add[r] += buf[r];
            ++added;
        }
        double moved = 0.0;
        for (size_t r = 0; r < n_rows; ++r) {
            const double finer = total[r] + add[r];
            const double diff = std::abs(step * finer - 2.0 * step * total[r]);
            if (diff > moved) moved = diff;
            total[r] = finer;
        }
        points += added;
        if (step <= 0.25 && moved <= tol) {
            for (size_t r = 0; r < n_rows; ++r) total[r] *= step;
            return total;
        }
    }
    throw std::domain_error("The Fourier integral did not converge.");
}

}  // namespace detail

// Multi-strike heston_known_part (derivatives == false) or single-strike (value, d/du, d2/du2)
// when derivatives == true (strikes must have size 1).
inline std::vector<double> heston_known_parts(const HestonParams& m, const std::vector<double>& fixing_times,
                                              double maturity, const std::vector<double>& strikes, double tolerance,
                                              bool derivatives) {
    if (fixing_times.empty()) throw std::invalid_argument("Fixing times must be non-empty.");
    if (strikes.empty()) return {};
    if (derivatives && strikes.size() != 1) {
        throw std::invalid_argument("derivatives=True requires exactly one strike.");
    }
    const size_t n = fixing_times.size();
    std::vector<double> gaps(n);
    double prev = 0.0;
    for (size_t i = 0; i < n; ++i) {
        gaps[i] = fixing_times[i] - prev;
        prev = fixing_times[i];
    }
    const double c = (m.rho <= 0.0) ? 0.5 : -0.5;
    detail::check_moments(m, gaps, c);

    std::vector<double> ks(strikes.size());
    for (size_t s = 0; s < strikes.size(); ++s) ks[s] = std::log(strikes[s] / m.spot);

    std::vector<detail::Complex> A(n + 1), D(n + 1);
    std::vector<double> prod(n + 1, 1.0);
    const double inv_pi = 1.0 / detail::PI;
    const double carry = m.rate - m.dividend;
    double forward = 0.0;
    for (double t : fixing_times) forward += std::exp(carry * t);
    forward *= m.spot / static_cast<double>(n);
    const double discount = std::exp(-m.rate * maturity);

    if (!derivatives) {
        const size_t ns = strikes.size();
        auto ints = detail::half_line_integrate(ns, tolerance * m.spot, 0.5, [&](double u, double w, double* out) {
            const detail::Complex z(c, u);
            const auto [plain, stocks] = detail::joint_transform_one(m, gaps, z, A, D, prod);
            const detail::Complex inv_z = (w * inv_pi) / z;
            for (size_t s = 0; s < ns; ++s) {
                const detail::Complex val = std::exp(-z * ks[s]) * inv_z * (strikes[s] * plain - m.spot * stocks);
                out[s] = val.real();
            }
        });
        for (size_t s = 0; s < ns; ++s) {
            const double val = (c > 0.0) ? (strikes[s] - forward - ints[s]) : (-ints[s]);
            ints[s] = discount * val;
        }
        return ints;
    }

    const double K = strikes[0], k = ks[0];
    auto ints = detail::half_line_integrate(3, tolerance * m.spot, 0.5, [&](double u, double w, double* out) {
        const detail::Complex z(c, u);
        const auto [plain, stocks] = detail::joint_transform_one(m, gaps, z, A, D, prod);
        const detail::Complex front = std::exp(-z * k) * (w * inv_pi) / z;
        const detail::Complex zp1 = z + 1.0;
        const detail::Complex Kp = K * plain, Ss = m.spot * stocks;
        out[0] = (front * (Kp - Ss)).real();
        out[1] = (front * (z * Kp - zp1 * Ss)).real();
        out[2] = (front * ((z * z) * Kp - (zp1 * zp1) * Ss)).real();
    });
    const double val = (c > 0.0) ? (K - forward - ints[0]) : (-ints[0]);
    const double first = -ints[1] - (c > 0.0 ? forward : 0.0);
    const double second = -ints[2] - (c > 0.0 ? forward : 0.0);
    return {discount * val, discount * first, discount * second};
}

}  // namespace mcpricing
