#pragma once

#include <cstddef>
#include <cstdint>

// What the two instruction-set units (kernel_scalar.cpp, kernel_avx2.cpp) share with the rest.
//
// kernel_avx2.cpp is compiled with AVX2 flags. An inline function with external linkage that is
// compiled there as well as in a baseline unit has two bodies, of which the linker keeps one. If
// it kept the AVX2 body, the scalar backend would crash on a CPU without AVX. So this header has
// declarations and plain data only, the numerical headers put everything in an unnamed namespace,
// and the units use no templates of the standard library. native/check_isa.py checks the result.

namespace mcpricing {

constexpr size_t CHUNK = 512;  // most observations handed to a kernel in one call

// Largest normal the generator can return: sqrt(-2 log(2^-33)) = 6.764, from its smallest uniform.
constexpr double LARGEST_NORMAL = 6.77;

constexpr uint32_t STREAM_PRODUCTION = 0;
constexpr uint32_t STREAM_PILOT = 1;

// One GBM Asian put. The arrays have one entry per fixing and belong to the caller.
struct Schedule {
    size_t fixings;
    double spot;
    double strike;
    double discount;
    const double* drift;     // (r - q - sigma^2 / 2) dt_j
    const double* vol;       // sigma sqrt(dt_j)
    const double* level;     // exp((r - q - sigma^2 / 2) t_j)
    bool small_steps;        // no simulated log-return can exceed 1/2 in size
};

// Which random numbers a kernel call uses: observations first, first + 1, ... of one stream.
struct Draws {
    uint64_t seed;
    uint64_t first;
    uint32_t stream;
};

// Everything one instruction set provides. n <= CHUNK where Draws are used.
struct Kernel {
    const char* name;
    // Discounted put on the arithmetic average, one path per observation.
    void (*arithmetic)(const Schedule&, const Draws&, size_t n, double* out);
    // The same averaged over a path and its mirror image.
    void (*antithetic)(const Schedule&, const Draws&, size_t n, double* out);
    // Discounted puts on the arithmetic and on the geometric average.
    void (*both)(const Schedule&, const Draws&, size_t n, double* arithmetic, double* geometric);
    // The same from supplied standard normals, shape (n, fixings).
    void (*both_from_normals)(const Schedule&, const double* normals, size_t n,
                              double* arithmetic, double* geometric);
    // The normals behind the paths, shape (n, fixings).
    void (*normals)(const Draws&, size_t n, size_t fixings, double* out);
    void (*inverse_normal)(const double* u, double* z, size_t n);
    // Profiling: a sum over uniforms (0), normals (1) or exponentials (2).
    double (*stage)(int stage, size_t paths, size_t fixings);
};

extern const Kernel scalar_kernel;
#if MCPRICING_HAS_AVX2_TU
extern const Kernel avx2_kernel;
#endif

}  // namespace mcpricing
