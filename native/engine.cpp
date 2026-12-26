#include "engine.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if MCPRICING_HAS_AVX2_TU
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mcpricing {

Contract::Contract(double spot, double rate, double dividend, double volatility, double strike, double maturity,
                   const std::vector<double>& fixing_times) {
    const double slope = rate - dividend - 0.5 * volatility * volatility;
    double previous = 0.0, largest_step = 0.0;
    for (const double t : fixing_times) {
        drift.push_back(slope * (t - previous));
        vol.push_back(volatility * std::sqrt(t - previous));
        level.push_back(std::exp(slope * t));
        largest_step = std::max(largest_step, std::fabs(drift.back()) + LARGEST_NORMAL * vol.back());
        previous = t;
    }
    schedule = {fixing_times.size(), spot, strike, std::exp(-rate * maturity),
                drift.data(), vol.data(), level.data(), largest_step <= 0.5};
}

void Moments::merge(const Moments& other) noexcept {
    if (other.n == 0) return;
    if (n == 0) {
        *this = other;
        return;
    }
    const double a = static_cast<double>(n), b = static_cast<double>(other.n);
    const double dx = other.mean_x - mean_x, dy = other.mean_y - mean_y;
    yy += other.yy + dy * dy * (a * b / (a + b));
    xy += other.xy + dx * dy * (a * b / (a + b));
    mean_x += dx * (b / (a + b));
    mean_y += dy * (b / (a + b));
    n += other.n;
}

namespace {

// Four partial sums, so that the additions do not wait for one another.
Moments summarise(const double* x, const double* y, size_t n) noexcept {
    double sx[4] = {}, sy[4] = {}, yy[4] = {}, xy[4] = {};
    for (size_t i = 0; i < n; ++i) {
        sx[i % 4] += x[i];
        sy[i % 4] += y[i];
    }
    Moments m;
    m.n = n;
    m.mean_x = (sx[0] + sx[1] + sx[2] + sx[3]) / static_cast<double>(n);
    m.mean_y = (sy[0] + sy[1] + sy[2] + sy[3]) / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        const double dx = x[i] - m.mean_x, dy = y[i] - m.mean_y;
        yy[i % 4] += dy * dy;
        xy[i % 4] += dx * dy;
    }
    m.yy = yy[0] + yy[1] + yy[2] + yy[3];
    m.xy = xy[0] + xy[1] + xy[2] + xy[3];
    return m;
}

// The sum over chunks is always taken in the order of the chunks, so it does not depend on the
// number of threads. Chunks are held for one batch only: memory does not grow with the run.
template <typename Observe>
Moments run_chunks(const Run& run, const Observe& observe) {
    constexpr uint64_t BATCH = 1 << 16;
    if (run.chunk < 1 || run.chunk > CHUNK) throw std::invalid_argument("Chunk size out of range.");
    const uint64_t chunks = run.observations / run.chunk + (run.observations % run.chunk != 0);
    std::vector<Moments> batch(static_cast<size_t>(std::min(BATCH, chunks)));
    Moments total;
    for (uint64_t start = 0; start < chunks; start += BATCH) {
        const uint64_t size = std::min(BATCH, chunks - start);
        parallel_for(size, run.threads, [&](uint64_t i) {
            const uint64_t done = (start + i) * run.chunk;
            const size_t n = static_cast<size_t>(std::min<uint64_t>(run.chunk, run.observations - done));
            alignas(32) double x[CHUNK], y[CHUNK];
            batch[static_cast<size_t>(i)] = observe(run.first + done, n, x, y);
        });
        for (uint64_t i = 0; i < size; ++i) total.merge(batch[static_cast<size_t>(i)]);
    }
    return total;
}

}  // namespace

Moments price(const Kernel& kernel, const Schedule& schedule, Method method, const Run& run,
              double coefficient, double known_geometric) {
    return run_chunks(run, [&](uint64_t first, size_t n, double* x, double* y) {
        const Draws draws{run.seed, first, STREAM_PRODUCTION};
        if (method == Method::iid) {
            kernel.arithmetic(schedule, draws, n, x);
        } else if (method == Method::antithetic) {
            kernel.antithetic(schedule, draws, n, x);
        } else {
            kernel.both(schedule, draws, n, x, y);
            for (size_t i = 0; i < n; ++i) x[i] -= coefficient * (y[i] - known_geometric);
        }
        return summarise(x, x, n);
    });
}

Moments pilot(const Kernel& kernel, const Schedule& schedule, const Run& run) {
    return run_chunks(run, [&](uint64_t first, size_t n, double* x, double* y) {
        kernel.both(schedule, Draws{run.seed, first, STREAM_PILOT}, n, x, y);
        return summarise(x, y, n);
    });
}

void smoothed_remainder(const Kernel& kernel, const SmoothInput& input, size_t paths, int threads, double* out) {
    constexpr size_t TASK = 64 * SMOOTH_TILE;  // paths
    parallel_for((paths + TASK - 1) / TASK, threads, [&](uint64_t task) {
        std::vector<double> storage(3 * SMOOTH_TILE * input.fixings + 3);
        double* work = storage.data();
        while (reinterpret_cast<uintptr_t>(work) % 32 != 0) ++work;
        const size_t start = static_cast<size_t>(task) * TASK, end = std::min(paths, start + TASK);
        for (size_t i = start; i < end; i += SMOOTH_TILE) {
            if (!kernel.smoothed_remainder(input, i, std::min(SMOOTH_TILE, end - i), work, out + i)) {
                throw std::domain_error("Newton's method for the edge of the band did not converge.");
            }
        }
    });
}

void remainder_derivatives(const Kernel& kernel, const GreeksInput& input, size_t paths, int threads, double* out) {
    constexpr size_t TASK = 64 * SMOOTH_TILE;  // paths
    parallel_for((paths + TASK - 1) / TASK, threads, [&](uint64_t task) {
        std::vector<double> storage(5 * SMOOTH_TILE * input.fixings + 3);
        double* work = storage.data();
        while (reinterpret_cast<uintptr_t>(work) % 32 != 0) ++work;
        const size_t start = static_cast<size_t>(task) * TASK, end = std::min(paths, start + TASK);
        for (size_t i = start; i < end; i += SMOOTH_TILE) {
            if (!kernel.remainder_derivatives(input, i, std::min(SMOOTH_TILE, end - i), work, out, paths)) {
                throw std::domain_error("Newton's method for the edge of the band did not converge.");
            }
        }
    });
}

QeStep qe_step(double rate, double dividend, double kappa, double theta, double xi, double rho, double gap,
               size_t steps) {
    const double h = gap / static_cast<double>(steps), decay = std::exp(-kappa * h);
    const double spread = xi * xi * (1.0 - decay) / kappa;
    QeStep s;
    s.decay = decay;
    s.shift = theta * (1.0 - decay);
    s.variance_slope = spread * decay;
    s.variance_shift = spread * 0.5 * s.shift;
    s.c2 = 0.5 * h * (rho * kappa / xi - 0.5) + rho / xi;
    s.half_noise = 0.25 * h * (1.0 - rho * rho);
    s.moment = s.c2 + s.half_noise;
    s.half_step = 0.5 * h;
    s.growth = (rate - dividend) * gap;
    return s;
}

void qe_moments(const Kernel& kernel, const QeInput& input, size_t paths, int threads, double* means, double* sds) {
    constexpr size_t TASK = 8 * QE_TILE;  // paths
    parallel_for((paths + TASK - 1) / TASK, threads, [&](uint64_t task) {
        const size_t start = static_cast<size_t>(task) * TASK, end = std::min(paths, start + TASK);
        for (size_t i = start; i < end; i += QE_TILE) {
            if (!kernel.qe_moments(input, i, std::min(QE_TILE, end - i), means, sds, paths)) {
                throw std::invalid_argument("The martingale correction does not exist for this step; use a smaller one.");
            }
        }
    });
}

bool avx2_compiled() noexcept { return MCPRICING_HAS_AVX2_TU != 0; }

bool cpu_has_avx2_fma() noexcept {
#if MCPRICING_HAS_AVX2_TU
    unsigned leaf0[4], leaf1[4], leaf7[4], state;
#if defined(_MSC_VER)
    const auto cpuid = [](unsigned leaf, unsigned* r) { __cpuidex(reinterpret_cast<int*>(r), static_cast<int>(leaf), 0); };
#else
    const auto cpuid = [](unsigned leaf, unsigned* r) { __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]); };
#endif
    cpuid(0, leaf0);
    if (leaf0[0] < 7) return false;
    cpuid(1, leaf1);
    constexpr unsigned FMA = 1u << 12, OSXSAVE = 1u << 27, AVX = 1u << 28, AVX2 = 1u << 5;
    if ((leaf1[2] & (FMA | OSXSAVE | AVX)) != (FMA | OSXSAVE | AVX)) return false;
    // The operating system must save the upper halves of the registers as well.
#if defined(_MSC_VER)
    state = static_cast<unsigned>(_xgetbv(0));
#else
    unsigned high;
    __asm__ __volatile__("xgetbv" : "=a"(state), "=d"(high) : "c"(0));
#endif
    if ((state & 6u) != 6u) return false;
    cpuid(7, leaf7);
    return (leaf7[1] & AVX2) != 0;
#else
    return false;
#endif
}

const Kernel& find_kernel(const std::string& backend) {
    if (backend != "auto" && backend != "scalar" && backend != "avx2") {
        throw std::invalid_argument("Backend must be auto, scalar or avx2.");
    }
#if MCPRICING_HAS_AVX2_TU
    static const bool usable = cpu_has_avx2_fma();
    if (usable && backend != "scalar") return avx2_kernel;
#endif
    if (backend == "avx2") throw std::runtime_error("The AVX2 kernel is not available on this build or CPU.");
    return scalar_kernel;
}

}  // namespace mcpricing
