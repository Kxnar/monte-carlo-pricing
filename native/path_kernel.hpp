#pragma once

#include "greeks_kernel.hpp"
#include "kernel.hpp"
#include "qe_kernel.hpp"
#include "smooth_kernel.hpp"
#include "vector_math.hpp"

// The path simulation, written once and instantiated by each unit with its own Simd type.
// Paths are advanced in tiles of T: one array entry per path, one pass over the tile per fixing.
namespace mcpricing {
namespace {

template <typename Simd>
struct PathKernel {
    using V = typename Simd::Vec;
    using M = Math<Simd>;
    static constexpr size_t W = Simd::width;
    static constexpr size_t T = Simd::tile;

    struct alignas(32) Tile {
        double x[T];
    };

    // Fills one tile of normals per fixing from the Philox stream. The four words of a block give the
    // normals of four consecutive fixings, two by two.
    class Generator {
    public:
        explicit Generator(const Draws& draws) noexcept
            : keys_(Simd::make_keys(draws.seed)), first_(draws.first), stream_(draws.stream) {}

        // Paths offset .. offset + T - 1. Fixings have to be asked for in order.
        const double* normals(size_t offset, size_t fixing, size_t /*fixings*/) noexcept {
            if (fixing % 4 == 0) {
                typename Simd::Words words[2][T / W];
                Simd::philox(keys_, first_ + offset, static_cast<uint32_t>(fixing / 4), stream_, words[0], words[1]);
                for (size_t pair = 0; pair < 2; ++pair) {
                    for (size_t i = 0; i < T; i += W) {
                        V word, angle, sign, first, second;
                        Simd::uniforms(words[pair][i / W], word, angle, sign);
                        M::box_muller(word, angle, sign, first, second);
                        Simd::store(z_[2 * pair].x + i, first);
                        Simd::store(z_[2 * pair + 1].x + i, second);
                    }
                }
            }
            return z_[fixing % 4].x;
        }

    private:
        typename Simd::Keys keys_;
        uint64_t first_;
        uint32_t stream_;
        Tile z_[4];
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

    static void fill(Tile& tile, double value) noexcept {
        for (size_t i = 0; i < T; i += W) Simd::store(tile.x + i, Simd::splat(value));
    }

    static V put(const Schedule& s, V sum) noexcept {
        const double scale = s.discount * s.spot / static_cast<double>(s.fixings);
        const double strike = s.strike * static_cast<double>(s.fixings) / s.spot;
        return Simd::max(Simd::splat(strike) - sum, Simd::zero()) * Simd::splat(scale);
    }

    static void copy(const Tile& from, size_t n, size_t offset, double* out) noexcept {
        for (size_t i = 0; i < T && offset + i < n; ++i) out[offset + i] = from.x[i];
    }

    // Puts on the arithmetic average and, if asked for, on the geometric average. With small steps
    // S_j / S_0 is a running product, which saves the range reduction of the exponential.
    template <bool Geometric, bool Small, typename Source>
    static void puts(const Schedule& s, Source& source, size_t n, double* arithmetic, double* geometric) noexcept {
        Tile state, sum, log_sum;  // S_j / S_0 or its logarithm; sums over j of S_j / S_0 and of the logarithm
        for (size_t offset = 0; offset < n; offset += T) {
            fill(state, Small ? 1.0 : 0.0);
            fill(sum, 0.0);
            fill(log_sum, 0.0);
            for (size_t j = 0; j < s.fixings; ++j) {
                const double* z = source.normals(offset, j, s.fixings);
                const V drift = Simd::splat(s.drift[j]), vol = Simd::splat(s.vol[j]);
                const V later = Simd::splat(static_cast<double>(s.fixings - j));  // fixings this step moves
                for (size_t i = 0; i < T; i += W) {
                    const V step = Simd::fmadd(vol, Simd::load(z + i), drift);
                    const V before = Simd::load(state.x + i);
                    const V after = Small ? before * M::exp_small(step) : before + step;
                    Simd::store(state.x + i, after);
                    Simd::store(sum.x + i, Simd::load(sum.x + i) + (Small ? after : M::exp(after)));
                    if constexpr (Geometric) {
                        Simd::store(log_sum.x + i, Simd::fmadd(later, step, Simd::load(log_sum.x + i)));
                    }
                }
            }
            for (size_t i = 0; i < T; i += W) {
                Simd::store(sum.x + i, put(s, Simd::load(sum.x + i)));
                if constexpr (Geometric) {
                    const V mean = Simd::load(log_sum.x + i) * Simd::splat(1.0 / static_cast<double>(s.fixings));
                    const V average = Simd::splat(s.spot) * M::exp(mean);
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
        s.small_steps ? puts<false, true>(s, source, n, out, nullptr) : puts<false, false>(s, source, n, out, nullptr);
    }

    static void both(const Schedule& s, const Draws& draws, size_t n, double* arithmetic, double* geometric) {
        Generator source(draws);
        s.small_steps ? puts<true, true>(s, source, n, arithmetic, geometric)
                      : puts<true, false>(s, source, n, arithmetic, geometric);
    }

    static void both_from_normals(const Schedule& s, const double* z, size_t n, double* arithmetic, double* geometric) {
        Supplied source(z, n);  // of any size, so the steps may be large
        puts<true, false>(s, source, n, arithmetic, geometric);
    }

    // S_j = level_j exp(+-w_j) for a path and its mirror image, w_j the martingale part. One pair of
    // polynomials gives both exponentials.
    template <bool Small>
    static void mirrored_puts(const Schedule& s, Generator& source, size_t n, double* out) noexcept {
        Tile w, up, down, up_sum, down_sum;
        for (size_t offset = 0; offset < n; offset += T) {
            fill(w, 0.0);
            fill(up, 1.0);
            fill(down, 1.0);
            fill(up_sum, 0.0);
            fill(down_sum, 0.0);
            for (size_t j = 0; j < s.fixings; ++j) {
                const double* z = source.normals(offset, j, s.fixings);
                const V vol = Simd::splat(s.vol[j]), level = Simd::splat(s.level[j]);
                for (size_t i = 0; i < T; i += W) {
                    V a, b;
                    if constexpr (Small) {
                        M::exp_small(vol * Simd::load(z + i), a, b);
                        a = a * Simd::load(up.x + i);
                        b = b * Simd::load(down.x + i);
                        Simd::store(up.x + i, a);
                        Simd::store(down.x + i, b);
                    } else {
                        const V x = Simd::fmadd(vol, Simd::load(z + i), Simd::load(w.x + i));
                        Simd::store(w.x + i, x);
                        M::exp(x, a, b);
                    }
                    Simd::store(up_sum.x + i, Simd::fmadd(level, a, Simd::load(up_sum.x + i)));
                    Simd::store(down_sum.x + i, Simd::fmadd(level, b, Simd::load(down_sum.x + i)));
                }
            }
            for (size_t i = 0; i < T; i += W) {
                const V total = put(s, Simd::load(up_sum.x + i)) + put(s, Simd::load(down_sum.x + i));
                Simd::store(up_sum.x + i, total * Simd::splat(0.5));
            }
            copy(up_sum, n, offset, out);
        }
    }

    static void antithetic(const Schedule& s, const Draws& draws, size_t n, double* out) {
        Generator source(draws);
        s.small_steps ? mirrored_puts<true>(s, source, n, out) : mirrored_puts<false>(s, source, n, out);
    }

    static void normals(const Draws& draws, size_t n, size_t fixings, double* out) {
        Generator source(draws);
        for (size_t offset = 0; offset < n; offset += T) {
            for (size_t j = 0; j < fixings; ++j) {
                const double* z = source.normals(offset, j, fixings);
                for (size_t i = 0; i < T && offset + i < n; ++i) out[(offset + i) * fixings + j] = z[i];
            }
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
        const auto keys = Simd::make_keys(1);
        V total = Simd::zero();
        Tile x;
        fill(x, 0.5);
        for (size_t offset = 0; offset < paths; offset += T) {
            for (size_t j = 0; j < fixings; ++j) {
                if (stage == 0 && j % 4 == 0) {
                    typename Simd::Words a[T / W], b[T / W];
                    Simd::philox(keys, offset, static_cast<uint32_t>(j / 4), STREAM_PRODUCTION, a, b);
                    for (size_t i = 0; i < T / W; ++i) {
                        V word, angle, sign;
                        Simd::uniforms(a[i], word, angle, sign);
                        total = total + word;
                        Simd::uniforms(b[i], word, angle, sign);
                        total = total + word;
                    }
                } else if (stage == 1) {
                    const double* z = source.normals(offset, j, fixings);
                    for (size_t i = 0; i < T; i += W) total = total + Simd::load(z + i);
                } else if (stage == 2) {
                    for (size_t i = 0; i < T; i += W) {
                        Simd::store(x.x + i, M::exp(Simd::load(x.x + i) * Simd::splat(-0.5)));
                    }
                }
            }
        }
        return Simd::sum(total + Simd::load(x.x));
    }

    static constexpr Kernel table(const char* name) {
        return {name, arithmetic, antithetic, both, both_from_normals, normals, inverse_normal,
                SmoothKernel<Simd>::tile, GreeksKernel<Simd>::tile, QeKernel<Simd>::tile, stage};
    }
};

}  // namespace
}  // namespace mcpricing
