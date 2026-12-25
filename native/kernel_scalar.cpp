#include "inv_norm.hpp"
#include "kernel.hpp"
#include "path_kernel.hpp"
#include "philox.hpp"

#include <cmath>

// Portable kernel: one path at a time, for any CPU the compiler targets by default.
namespace mcpricing {
namespace {

struct ScalarSimd {
    static constexpr size_t width = 1;
    static constexpr size_t tile = 1;

    struct Vec {
        double v;
        Vec operator+(Vec o) const noexcept { return {v + o.v}; }
        Vec operator-(Vec o) const noexcept { return {v - o.v}; }
        Vec operator*(Vec o) const noexcept { return {v * o.v}; }
        Vec operator/(Vec o) const noexcept { return {v / o.v}; }
    };

    struct Keys {
        uint32_t k0, k1;
    };

    static Keys make_keys(uint64_t seed) noexcept {
        return {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    }
    static Vec zero() noexcept { return {0.0}; }
    static Vec splat(double x) noexcept { return {x}; }
    static Vec load(const double* p) noexcept { return {*p}; }
    static void store(double* p, Vec x) noexcept { *p = x.v; }
    static Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {a.v * b.v + c.v}; }
    static Vec max(Vec a, Vec b) noexcept { return {a.v > b.v ? a.v : b.v}; }
    static Vec exp(Vec a) noexcept { return {std::exp(a.v)}; }
    static double sum(Vec a) noexcept { return a.v; }

    static void uniforms(const Keys& keys, uint64_t path, uint32_t pair, uint32_t stream,
                         double* even, double* odd) noexcept {
        const PhiloxBlock r = philox4x32_10(
            {{static_cast<uint32_t>(path), static_cast<uint32_t>(path >> 32), pair, stream}}, keys.k0, keys.k1);
        *even = uniform(r.c[0], r.c[1]);
        *odd = uniform(r.c[2], r.c[3]);
    }

    static void inverse_normal(const double* u, double* z) noexcept { *z = mcpricing::inverse_normal(*u); }
};

}  // namespace

extern const Kernel scalar_kernel = PathKernel<ScalarSimd>::table("scalar");

}  // namespace mcpricing
