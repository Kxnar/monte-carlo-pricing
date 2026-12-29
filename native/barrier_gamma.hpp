#pragma once

#include "inv_norm.hpp"
#include "philox.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>

// One scalar implementation for all competitors. See docs/CYCLE_GAMMA.md.
namespace mcpricing::barrier {
namespace {

struct Draws {
    uint64_t seed, path;
    uint64_t words = 0, moves = 0;
    PhiloxBlock block{};

    uint32_t next() {
        if (words % 4 == 0) {
            const uint64_t index = words / 4;
            block = philox4x32_10({{uint32_t(path), uint32_t(path >> 32),
                                    uint32_t(index), uint32_t(index >> 32)}},
                                  uint32_t(seed), uint32_t(seed >> 32));
        }
        return block.c[words++ % 4];
    }

    double uniform() {
        ++moves;
        const uint64_t high = next();
        const uint64_t bits = (high << 20) | (next() >> 12);
        return (double(bits) + 0.5) * 0x1p-52;
    }

    // Uniform in 1..remaining. Reject the excess from an incomplete bin.
    uint32_t length(uint32_t remaining) {
        uint64_t product = uint64_t(next()) * remaining;
        if (uint32_t(product) < remaining) {
            const uint32_t excess = (uint32_t(0) - remaining) % remaining;
            while (uint32_t(product) < excess) product = uint64_t(next()) * remaining;
        }
        return 1 + uint32_t(product >> 32);
    }
};

inline double pdf(double x) { return 0.398942280401432678 * std::exp(-0.5 * x * x); }
inline double cdf(double x) { return 0.5 * std::erfc(-0.707106781186547524 * x); }
inline double interval(double a, double b) {
    return a + b > 0 ? cdf(-a) - cdf(-b) : cdf(b) - cdf(a);
}

struct Put {
    double log_sb, log_kb, mu, s;
    uint32_t checks;

    // The kernels below omit the common exp(-rT) K / S² factor.
    double endpoints(double lo, double gap, uint32_t j) const {
        const double jump = -std::expm1(-gap);
        if (!j) {
            const double z = (lo - mu) / s;
            const double f = pdf(z);
            return (pdf(z + gap / s) - f + jump * z * f / s) / s;
        }
        const double root = std::sqrt(double(j));
        const double b = s * std::sqrt(j + 1.);
        const double z = (lo - (j + 1.) * mu) / b;
        const double a = -root * lo / b;
        const double phi = pdf(z), lower = phi * cdf(a);
        const double upper = pdf(z + gap / b) * cdf(-root * (lo + gap) / b);
        const double slope = -(z * lower + root * phi * pdf(a)) / b;
        return (upper - lower - jump * slope) / (b * cdf(-root * mu / s));
    }

    template<bool integrate>
    double cycles(Draws& draws) const {
        double lo = -log_sb, gap = log_kb;
        double omitted = 0.;
        uint32_t longest = 0;
        for (uint32_t left = checks - 1; left;) {
            const uint32_t j = draws.length(left);
            left -= j;
            const double y = j * mu + s * std::sqrt(double(j)) * inverse_normal(draws.uniform());
            if (y >= 0.) {
                gap -= y;
                if (gap <= 0.) return 0.;  // Future positive returns can only shrink the band.
            } else if (integrate && j > longest) {
                lo -= omitted;
                longest = j;
                omitted = y;
            } else {
                lo -= y;
            }
        }
        return endpoints(lo, gap, longest);
    }

    double survival(Draws& draws) const {
        // x = log(stock/B). First and second derivatives are scaled by S and S².
        // Accumulate the weight directly, but differentiate its logarithm.
        double x = log_sb, dx = 1., d2x = -1.;
        double weight = 1., dw = 0., d2w = 0.;
        for (uint32_t i = 1; i < checks; ++i) {
            const double a = -(x + mu) / s;
            const double u = draws.uniform();
            if (a < -9.) {  // Same tail convention as barrier._inv_mills_and_log_sf
                x += mu - s * inverse_normal(u);
                continue;
            }
            const double sf = cdf(-a);
            const double z = -inverse_normal(u * sf);
            const double mills = pdf(a) / sf;
            const double c = std::min(1., u * std::exp(0.5 * (z - a) * (z + a)));
            weight *= sf;
            const double v = dx / s;
            dw += mills * v;
            d2w += mills * (d2x / s - (mills - a) * v * v);
            x += mu + s * z;
            d2x = (1. - c) * d2x + c * (z * c - a) * v * dx;
            dx *= 1. - c;
        }
        const double lo = -(x + mu) / s, hi = (log_kb - x - mu) / s;
        if (hi < -40.) return 0.;  // Both CDFs and densities underflow.
        const double mass = std::exp(s * (0.5 * s - hi)) * interval(lo - s, hi - s);
        const double h = interval(lo, hi) - mass;
        const double jump_term = -std::expm1(-log_kb) * pdf(lo) / s;
        const double hx = jump_term - mass;
        const double hxx = hx + (pdf(hi) - pdf(lo) + jump_term * lo) / s;
        return weight * (hxx * dx * dx + hx * (d2x + 2. * dx * dw) + h * (d2w + dw * dw));
    }
};

using Result = std::tuple<double, double, uint64_t, uint64_t>;

template<class Sampler>
Result simulate(Sampler sample, double scale, uint64_t n, uint64_t seed) {
    double mean = 0., m2 = 0.;
    uint64_t moves = 0, words = 0;
    for (uint64_t i = 0; i < n; ++i) {
        Draws draws{seed, i};
        const double value = sample(draws);
        moves += draws.moves;
        words += draws.words;
        const double diff = value - mean;
        mean += diff / double(i + 1);
        m2 += diff * (value - mean);
    }
    const double gamma = mean * scale;
    const double se = std::sqrt(m2 / double(n - 1) / double(n)) * scale;
    if (!std::isfinite(gamma) || !std::isfinite(se)) throw std::overflow_error("Non-finite gamma or SE");
    return {gamma, se, moves, words};
}

Result estimate(double log_sb, double log_kb, double mu, double s, double scale,
                uint32_t checks, uint64_t n, uint64_t seed, const std::string& method) {
    if (!checks || n < 2 || n > (UINT64_MAX / 8) / checks ||
        !(log_sb > 0. && log_kb >= .02 * s && scale > 0. && std::isfinite(log_sb + log_kb + scale)) ||
        !(s >= 1.e-5 && s <= 1. && std::abs(mu) * std::sqrt(double(checks)) <= 6. * s))
        throw std::invalid_argument("Inputs outside native gamma range (see docs/CYCLE_GAMMA.md)");
    const Put put{log_sb, log_kb, mu, s, checks};
    if (method == "integrated")
        return simulate([&](Draws& rng) { return put.cycles<true>(rng); }, scale, n, seed);
    if (method == "cycles")
        return simulate([&](Draws& rng) { return put.cycles<false>(rng); }, scale, n, seed);
    if (method == "survival")
        return simulate([&](Draws& rng) { return put.survival(rng); }, scale, n, seed);
    throw std::invalid_argument("Expected integrated, cycles or survival");
}

}  // namespace
}  // namespace mcpricing::barrier
