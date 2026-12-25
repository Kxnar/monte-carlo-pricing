#pragma once

#include "kernel.hpp"

// The path simulation, written once and instantiated by each unit with its own Simd type.
// Paths are advanced in tiles of T: one array entry per path, one pass over the tile per fixing.
namespace mcpricing {
namespace {

template <typename Simd>
struct PathKernel {
    using V = typename Simd::Vec;
    static constexpr size_t W = Simd::width;
    static constexpr size_t T = Simd::tile;

    struct alignas(32) Tile {
        double x[T];
    };

    // Fills one tile of normals per fixing from the Philox stream.
    class Generator {
    public:
        Generator(const Draws& draws) noexcept
            : keys_(Simd::make_keys(draws.seed)), first_(draws.first), stream_(draws.stream) {}

        // Paths offset .. offset + T - 1. Each Philox block holds the uniforms of two fixings.
        const double* normals(size_t offset, size_t fixing, size_t /*fixings*/) noexcept {
            if (fixing % 2 == 0) {
                Simd::uniforms(keys_, first_ + offset, static_cast<uint32_t>(fixing / 2), stream_, even_.x, odd_.x);
            }
            Simd::inverse_normal(fixing % 2 == 0 ? even_.x : odd_.x, z_.x);
            return z_.x;
        }

    private:
        typename Simd::Keys keys_;
        uint64_t first_;
        uint32_t stream_;
        Tile even_, odd_, z_;
    };

    // Reads normals of shape (paths, fixings); paths past the end repeat the last one.
    class Supplied {
    public:
        Supplied(const double* z, size_t paths) noexcept : z_(z), paths_(paths) {}

        const double* normals(size_t offset, size_t fixing, size_t fixings) noexcept {
            for (size_t i = 0; i < T; ++i) {
                const size_t path = offset + i < paths_ ? offset + i : paths_ - 1;
                tile_.x[i] = z_[path * fixings + fixing];
            }
            return tile_.x;
        }

    private:
        const double* z_;
        size_t paths_;
        Tile tile_;
    };

    static V put(const Schedule& s, V sum) noexcept {
        const double scale = s.discount * s.spot / static_cast<double>(s.fixings);
        const double strike = s.strike * static_cast<double>(s.fixings) / s.spot;
        return Simd::max(Simd::splat(strike) - sum, Simd::zero()) * Simd::splat(scale);
    }

    static void copy(const Tile& from, size_t n, size_t offset, double* out) noexcept {
        for (size_t i = 0; i < T && offset + i < n; ++i) out[offset + i] = from.x[i];
    }

    // Puts on the arithmetic average and, if asked for, on the geometric average.
    template <bool Geometric, typename Source>
    static void puts(const Schedule& s, Source& source, size_t n, double* arithmetic, double* geometric) noexcept {
        Tile log_price, sum, log_sum;  // log(S_j / S_0) and the sums over j of its exponential and itself
        for (size_t offset = 0; offset < n; offset += T) {
            log_price = sum = log_sum = Tile{};
            for (size_t j = 0; j < s.fixings; ++j) {
                const double* z = source.normals(offset, j, s.fixings);
                const V drift = Simd::splat(s.drift[j]), vol = Simd::splat(s.vol[j]);
                for (size_t i = 0; i < T; i += W) {
                    const V x = Simd::load(log_price.x + i) + Simd::fmadd(vol, Simd::load(z + i), drift);
                    Simd::store(log_price.x + i, x);
                    Simd::store(sum.x + i, Simd::load(sum.x + i) + Simd::exp(x));
                    if constexpr (Geometric) Simd::store(log_sum.x + i, Simd::load(log_sum.x + i) + x);
                }
            }
            for (size_t i = 0; i < T; i += W) {
                Simd::store(sum.x + i, put(s, Simd::load(sum.x + i)));
                if constexpr (Geometric) {
                    const V mean = Simd::load(log_sum.x + i) * Simd::splat(1.0 / static_cast<double>(s.fixings));
                    const V average = Simd::splat(s.spot) * Simd::exp(mean);
                    Simd::store(log_sum.x + i, Simd::max(Simd::splat(s.strike) - average, Simd::zero()) *
                                                   Simd::splat(s.discount));
                }
            }
            copy(sum, n, offset, arithmetic);
            if constexpr (Geometric) copy(log_sum, n, offset, geometric);
        }
    }

    static void arithmetic(const Schedule& s, const Draws& draws, size_t n, double* out) {
        Generator source(draws);
        puts<false>(s, source, n, out, nullptr);
    }

    static void both(const Schedule& s, const Draws& draws, size_t n, double* arithmetic, double* geometric) {
        Generator source(draws);
        puts<true>(s, source, n, arithmetic, geometric);
    }

    static void both_from_normals(const Schedule& s, const double* z, size_t n, double* arithmetic, double* geometric) {
        Supplied source(z, n);
        puts<true>(s, source, n, arithmetic, geometric);
    }

    // S_j = level_j exp(+-w_j) for a path and its mirror image, w_j the martingale part.
    static void antithetic(const Schedule& s, const Draws& draws, size_t n, double* out) {
        Generator source(draws);
        Tile w, up, down;
        for (size_t offset = 0; offset < n; offset += T) {
            w = up = down = Tile{};
            for (size_t j = 0; j < s.fixings; ++j) {
                const double* z = source.normals(offset, j, s.fixings);
                const V vol = Simd::splat(s.vol[j]), level = Simd::splat(s.level[j]);
                for (size_t i = 0; i < T; i += W) {
                    const V x = Simd::fmadd(vol, Simd::load(z + i), Simd::load(w.x + i));
                    const V y = Simd::exp(x);
                    const V mirror = s.reciprocal_safe ? level / y : level * Simd::exp(Simd::zero() - x);
                    Simd::store(w.x + i, x);
                    Simd::store(up.x + i, Simd::fmadd(level, y, Simd::load(up.x + i)));
                    Simd::store(down.x + i, Simd::load(down.x + i) + mirror);
                }
            }
            for (size_t i = 0; i < T; i += W) {
                const V total = put(s, Simd::load(up.x + i)) + put(s, Simd::load(down.x + i));
                Simd::store(up.x + i, total * Simd::splat(0.5));
            }
            copy(up, n, offset, out);
        }
    }

    static void inverse_normal(const double* u, double* z, size_t n) {
        Tile in, out;
        for (size_t offset = 0; offset < n; offset += T) {
            for (size_t i = 0; i < T; ++i) in.x[i] = u[offset + i < n ? offset + i : n - 1];
            Simd::inverse_normal(in.x, out.x);
            copy(out, n, offset, z);
        }
    }

    static double stage(int stage, size_t paths, size_t fixings) {
        Generator source(Draws{1, 0, STREAM_PRODUCTION});
        Tile even, odd;
        const auto keys = Simd::make_keys(1);
        V total = Simd::zero();
        for (size_t offset = 0; offset < paths; offset += T) {
            for (size_t j = 0; j < fixings; ++j) {
                if (stage == 0 && j % 2 == 0) {
                    Simd::uniforms(keys, offset, static_cast<uint32_t>(j / 2), STREAM_PRODUCTION, even.x, odd.x);
                    for (size_t i = 0; i < T; i += W) total = total + Simd::load(even.x + i) + Simd::load(odd.x + i);
                } else if (stage == 1) {
                    const double* z = source.normals(offset, j, fixings);
                    for (size_t i = 0; i < T; i += W) total = total + Simd::load(z + i);
                } else if (stage == 2) {
                    const double x = 1e-3 * static_cast<double>(j) + 1e-9 * static_cast<double>(offset);
                    for (size_t i = 0; i < T; i += W) total = total + Simd::exp(Simd::splat(x) + total * Simd::splat(1e-30));
                }
            }
        }
        return Simd::sum(total);
    }

    static constexpr Kernel table(const char* name) {
        return {name, arithmetic, antithetic, both, both_from_normals, inverse_normal, stage};
    }
};

}  // namespace
}  // namespace mcpricing
