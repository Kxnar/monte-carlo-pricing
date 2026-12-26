#include "inv_norm.hpp"
#include "kernel.hpp"
#include "path_kernel.hpp"
#include "philox.hpp"

#include <cmath>
#include <cstring>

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

    struct Mask {
        bool v;
        Mask operator|(Mask o) const noexcept { return {v || o.v}; }
    };
    static Mask less_equal(Vec a, Vec b) noexcept { return {a.v <= b.v}; }
    static Vec select(Mask m, Vec a, Vec b) noexcept { return m.v ? a : b; }
    static bool all(Mask m) noexcept { return m.v; }
    static bool any(Mask m) noexcept { return m.v; }
    static Vec abs(Vec a) noexcept { return {std::fabs(a.v)}; }

    struct Keys {
        uint32_t k0, k1;
    };

    static Keys make_keys(uint64_t seed) noexcept {
        return {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    }
    static Vec zero() noexcept { return {0.0}; }
    static Vec splat(double x) noexcept { return {x}; }
    static Vec load(const double* p) noexcept { return {*p}; }
    static Vec loadu(const double* p) noexcept { return {*p}; }
    static void store(double* p, Vec x) noexcept { *p = x.v; }
    static Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {a.v * b.v + c.v}; }
    static Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {c.v - a.v * b.v}; }
    static Vec max(Vec a, Vec b) noexcept { return {a.v > b.v ? a.v : b.v}; }  // b if either is NaN
    static Vec min(Vec a, Vec b) noexcept { return {a.v < b.v ? a.v : b.v}; }
    static Vec sqrt(Vec a) noexcept { return {std::sqrt(a.v)}; }
    static Vec round(Vec a) noexcept { return {(a.v + 6755399441055744.0) - 6755399441055744.0}; }  // 1.5 * 2^52
    static double sum(Vec a) noexcept { return a.v; }

    static uint64_t bits(double x) noexcept {
        uint64_t b;
        std::memcpy(&b, &x, sizeof b);
        return b;
    }
    static double from_bits(uint64_t b) noexcept {
        double x;
        std::memcpy(&x, &b, sizeof x);
        return x;
    }
    // 2^k for an integer k in [-1022, 1023].
    static Vec power_of_two(Vec k) noexcept {
        return {from_bits(static_cast<uint64_t>(static_cast<int64_t>(k.v) + 1023) << 52)};
    }
    // m in [sqrt(1/2), sqrt(2)) and e with x = 2^e m, for normal x > 0.
    static Vec mantissa(Vec x, Vec& e) noexcept {
        constexpr uint64_t ROOT_HALF = 0x3FE6A09E667F3BCDULL;
        const uint64_t shifted = bits(x.v) - ROOT_HALF + (1023ULL << 52);
        e.v = static_cast<double>(static_cast<int64_t>(shifted >> 52) - 1023);
        return {from_bits((shifted & 0x000FFFFFFFFFFFFFULL) + ROOT_HALF)};
    }

    struct Words {
        uint32_t low, high;
    };
    static void philox(const Keys& keys, uint64_t path, uint32_t block, uint32_t stream, Words* a, Words* b) noexcept {
        const PhiloxBlock r = philox4x32_10(
            {{static_cast<uint32_t>(path), static_cast<uint32_t>(path >> 32), block, stream}}, keys.k0, keys.k1);
        *a = {r.c[0], r.c[1]};
        *b = {r.c[2], r.c[3]};
    }
    // The arguments of box_muller: the low word, the last 31 bits of the high word, its top bit.
    static void uniforms(Words w, Vec& word, Vec& angle, Vec& sign) noexcept {
        word.v = w.low + 0.5;
        angle.v = 2.0 * (w.high & 0x7FFFFFFFu) + (1.0 - 0x1p31);
        sign.v = (w.high >> 31) != 0 ? -1.0 : 1.0;
    }

    static void inverse_normal(const double* u, double* z) noexcept { *z = mcpricing::inverse_normal(*u); }
};

}  // namespace

extern const Kernel scalar_kernel = PathKernel<ScalarSimd>::table("scalar");

}  // namespace mcpricing
