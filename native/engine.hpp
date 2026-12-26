#pragma once

#include "kernel.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mcpricing {

// A Schedule together with the arrays it points to.
struct Contract {
    Contract(double spot, double rate, double dividend, double volatility, double strike, double maturity,
             const std::vector<double>& fixing_times);
    Contract(const Contract&) = delete;
    Contract& operator=(const Contract&) = delete;

    std::vector<double> drift, vol, level;
    Schedule schedule;
};

// Count, means and centred sums of products of pairs (x, y).
struct Moments {
    uint64_t n = 0;
    double mean_x = 0.0, mean_y = 0.0;
    double yy = 0.0, xy = 0.0;

    void merge(const Moments& other) noexcept;
};

enum class Method { iid, antithetic, geometric_cv };

struct Run {
    uint64_t observations;   // paths, or pairs for antithetic
    uint64_t first;          // index of the first observation in the stream
    uint64_t seed;
    int threads;
    size_t chunk;            // observations per task, at most CHUNK
};

bool avx2_compiled() noexcept;
bool cpu_has_avx2_fma() noexcept;
// "auto", "scalar" or "avx2"; throws if the CPU or the build does not have it.
const Kernel& find_kernel(const std::string& backend);

// Moments of the discounted observations; x = y.
Moments price(const Kernel&, const Schedule&, Method, const Run&, double coefficient, double known_geometric);
// Joint moments of the arithmetic (x) and geometric (y) puts on the pilot stream.
Moments pilot(const Kernel&, const Schedule&, const Run&);

// One value per path. Throws std::domain_error if Newton's method does not converge.
void smoothed_remainder(const Kernel&, const SmoothInput&, size_t paths, int threads, double* out);

// Four rows of length `paths`. Throws std::domain_error if Newton's method does not converge.
void remainder_derivatives(const Kernel&, const GreeksInput&, size_t paths, int threads, double* out);

// The constants of the qe scheme for one fixing interval of length `gap`, cut into `steps` steps.
QeStep qe_step(double rate, double dividend, double kappa, double theta, double xi, double rho, double gap, size_t steps);
// Arrays of shape (fixings, paths). Throws std::invalid_argument if a step is too long.
void qe_moments(const Kernel&, const QeInput&, size_t paths, int threads, double* means, double* sds);

}  // namespace mcpricing
