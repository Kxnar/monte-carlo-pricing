#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mcpricing {

enum class Method : int {
    IID = 0,
    Antithetic = 1,
    GeometricCV = 2,
};

enum class Backend : int {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
};

constexpr uint64_t DEFAULT_CHUNK_OBS = 512;

struct PrecomputedSchedule {
    double spot = 0.0;
    double strike = 0.0;
    double discount = 0.0;
    double inv_m = 0.0;
    double strike_scaled = 0.0;       // strike * m / spot
    double disc_spot_inv_m = 0.0;     // discount * spot / m
    bool safe_antithetic_recip = true;
    size_t n_fixings = 0;
    std::vector<double> drift_dt;     // (r - q - 0.5 * sigma^2) * dt_j
    std::vector<double> vol_sqrt_dt;  // sigma * sqrt(dt_j)
    std::vector<double> det_level;    // exp((r - q - 0.5 * sigma^2) * t_j)
};

struct ChunkMoments1D {
    uint64_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;
};

struct ChunkMoments2D {
    uint64_t n = 0;
    double mean_x = 0.0;
    double mean_y = 0.0;
    double m2_yy = 0.0;
    double m2_xy = 0.0;
};

struct EstimateResult {
    double mean = 0.0;
    double standard_error = 0.0;
    uint64_t independent_samples = 0;
};

struct PilotResult {
    double covariance = 0.0;
    double variance = 0.0;
    double coefficient = 0.0;
};

inline void merge_1d(ChunkMoments1D& acc, const ChunkMoments1D& b) noexcept {
    if (b.n == 0) return;
    if (acc.n == 0) {
        acc = b;
        return;
    }
    const double delta = b.mean - acc.mean;
    const uint64_t total = acc.n + b.n;
    const double inv_total = 1.0 / static_cast<double>(total);
    acc.m2 += b.m2 + delta * delta * (static_cast<double>(acc.n) * static_cast<double>(b.n) * inv_total);
    acc.mean += delta * (static_cast<double>(b.n) * inv_total);
    acc.n = total;
}

inline void merge_2d(ChunkMoments2D& acc, const ChunkMoments2D& b) noexcept {
    if (b.n == 0) return;
    if (acc.n == 0) {
        acc = b;
        return;
    }
    const double dx = b.mean_x - acc.mean_x;
    const double dy = b.mean_y - acc.mean_y;
    const uint64_t total = acc.n + b.n;
    const double inv_total = 1.0 / static_cast<double>(total);
    const double scale = static_cast<double>(acc.n) * static_cast<double>(b.n) * inv_total;
    acc.m2_yy += b.m2_yy + dy * dy * scale;
    acc.m2_xy += b.m2_xy + dx * dy * scale;
    acc.mean_x += dx * (static_cast<double>(b.n) * inv_total);
    acc.mean_y += dy * (static_cast<double>(b.n) * inv_total);
    acc.n = total;
}

inline ChunkMoments1D summarize_1d(const double* values, size_t n) noexcept {
    ChunkMoments1D out;
    out.n = static_cast<uint64_t>(n);
    if (n == 0) return out;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += values[i];
    const double mean = sum / static_cast<double>(n);
    double m2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = values[i] - mean;
        m2 += d * d;
    }
    out.mean = mean;
    out.m2 = m2;
    return out;
}

inline ChunkMoments2D summarize_2d(const double* xs, const double* ys, size_t n) noexcept {
    ChunkMoments2D out;
    out.n = static_cast<uint64_t>(n);
    if (n == 0) return out;
    double sx = 0.0;
    double sy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sx += xs[i];
        sy += ys[i];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    const double mx = sx * inv_n;
    const double my = sy * inv_n;
    double m2_yy = 0.0;
    double m2_xy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = xs[i] - mx;
        const double dy = ys[i] - my;
        m2_yy += dy * dy;
        m2_xy += dx * dy;
    }
    out.mean_x = mx;
    out.mean_y = my;
    out.m2_yy = m2_yy;
    out.m2_xy = m2_xy;
    return out;
}

PrecomputedSchedule build_schedule(
    double spot, double rate, double dividend, double volatility,
    double strike, double maturity, const std::vector<double>& fixing_times);

bool cpu_supports_avx2_fma() noexcept;
bool has_avx2_compiled() noexcept;
Backend resolve_backend(Backend requested);
const char* backend_name(Backend b) noexcept;

#if defined(_MSC_VER)
#define MCPRICING_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define MCPRICING_NOINLINE __attribute__((noinline))
#else
#define MCPRICING_NOINLINE
#endif

// Scalar backend entry points.
ChunkMoments1D run_price_chunk_scalar(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric);

ChunkMoments2D run_pilot_chunk_scalar(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed);

void payoffs_from_shocks_scalar(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom);

void inv_norm_cdf_array_scalar(const double* in_u, double* out_z, size_t n);

double benchmark_stages_scalar(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage);

#if defined(MCPRICING_HAS_AVX2_TU) && MCPRICING_HAS_AVX2_TU
// AVX2+FMA backend entry points (compiled in a separate translation unit).
MCPRICING_NOINLINE ChunkMoments1D run_price_chunk_avx2(
    const PrecomputedSchedule& sched, Method method,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed, double coefficient, double known_geometric);

MCPRICING_NOINLINE ChunkMoments2D run_pilot_chunk_avx2(
    const PrecomputedSchedule& sched,
    uint64_t obs_start, uint64_t obs_count,
    uint64_t seed);

MCPRICING_NOINLINE void payoffs_from_shocks_avx2(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom);

MCPRICING_NOINLINE void inv_norm_cdf_array_avx2(const double* in_u, double* out_z, size_t n);

MCPRICING_NOINLINE double benchmark_stages_avx2(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage);
#endif

// Dispatched multi-threaded entry points.
EstimateResult price_asian_native(
    const PrecomputedSchedule& sched, Method method,
    uint64_t n_paths, uint64_t seed,
    double coefficient, double known_geometric,
    int threads, uint64_t chunk_obs, Backend backend);

PilotResult fit_control_native(
    const PrecomputedSchedule& sched,
    uint64_t pilot_paths, uint64_t seed,
    int threads, uint64_t chunk_obs, Backend backend);

void payoffs_from_shocks_native(
    const PrecomputedSchedule& sched, const double* shocks, size_t n_paths,
    double* out_arith, double* out_geom, Backend backend);

void inv_norm_cdf_array_native(
    const double* in_u, double* out_z, size_t n, Backend backend);

double benchmark_stages_native(
    uint64_t n_paths, size_t n_fixings, uint64_t seed, int stage, Backend backend);

}  // namespace mcpricing
