#pragma once

#include <array>
#include <cstdint>
#include <cstring>

namespace mcpricing {

// Philox4x32-10 constants from Salmon et al. (SC11, 2011),
// "Parallel Random Numbers: As Easy as 1, 2, 3" (D. E. Shaw Research Random123).
constexpr uint32_t PHILOX_M4x32_0 = 0xD2511F53u;
constexpr uint32_t PHILOX_M4x32_1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W32_0   = 0x9E3779B9u;
constexpr uint32_t PHILOX_W32_1   = 0xBB67AE85u;

constexpr uint32_t STREAM_PRODUCTION = 0u;
constexpr uint32_t STREAM_PILOT      = 1u;

inline std::array<uint32_t, 4> philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1) noexcept {
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(PHILOX_M4x32_0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(PHILOX_M4x32_1) * static_cast<uint64_t>(c2);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);

        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;

        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;

        k0 += PHILOX_W32_0;
        k1 += PHILOX_W32_1;
    }
    return {c0, c1, c2, c3};
}

// Convert two 32-bit unsigned outputs (lo, hi) into a symmetric open-interval (0, 1)
// IEEE-754 double with 52 bits of mantissa resolution: (k + 0.5) * 2^-52 in [2^-53, 1 - 2^-53].
// Exact symmetry: u(k) + u(2^52 - 1 - k) == 1.0 in IEEE-754 double.
inline double u32_pair_to_uniform01(uint32_t lo, uint32_t hi) noexcept {
    const uint64_t u64 = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    const uint64_t bits = 0x3FF0000000000000ULL | (u64 >> 12);
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(d));
    constexpr double kOffset = 1.0 - 0x1.0p-53;
    return d - kOffset;
}

}  // namespace mcpricing
