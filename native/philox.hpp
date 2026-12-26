#pragma once

#include <cstdint>

// Philox4x32-10 of Salmon, Moraes, Dror and Shaw (SC11, 2011), constants as in Random123.
// Unnamed namespace: every unit compiles its own copy, see kernel.hpp.
namespace mcpricing {
namespace {

constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

struct PhiloxBlock {
    uint32_t c[4];
};

inline PhiloxBlock philox4x32_10(PhiloxBlock x, uint32_t k0, uint32_t k1) noexcept {
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(PHILOX_M0) * x.c[0];
        const uint64_t p1 = static_cast<uint64_t>(PHILOX_M1) * x.c[2];
        x = {{static_cast<uint32_t>(p1 >> 32) ^ x.c[1] ^ k0, static_cast<uint32_t>(p1),
              static_cast<uint32_t>(p0 >> 32) ^ x.c[3] ^ k1, static_cast<uint32_t>(p0)}};
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
    return x;
}

}  // namespace
}  // namespace mcpricing
