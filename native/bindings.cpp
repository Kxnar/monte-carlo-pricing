#include "barrier_gamma.hpp"
#include "engine.hpp"
#include "heston_known.hpp"
#include "parallel.hpp"
#include "philox.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace py = pybind11;
using namespace mcpricing;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::string compiler() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#else
    return "unknown";
#endif
}

Method parse_method(const std::string& method) {
    if (method == "iid") return Method::iid;
    if (method == "antithetic") return Method::antithetic;
    if (method == "geometric_cv") return Method::geometric_cv;
    throw std::invalid_argument("Method must be iid, antithetic or geometric_cv.");
}

py::dict backend_info() {
    py::dict info;
    info["active"] = find_kernel("auto").name;
    info["avx2_compiled"] = avx2_compiled();
    info["cpu_avx2_fma"] = cpu_has_avx2_fma();
    info["compiler"] = compiler();
    return info;
}

py::tuple price_asian(double spot, double rate, double dividend, double volatility, double strike, double maturity,
                      const std::vector<double>& fixing_times, uint64_t n_paths, uint64_t seed,
                      const std::string& method, double coefficient, double known_geometric, int threads,
                      size_t chunk_obs, const std::string& backend, uint64_t first_obs) {
    const Contract contract(spot, rate, dividend, volatility, strike, maturity, fixing_times);
    const Kernel& kernel = find_kernel(backend);
    const Method parsed = parse_method(method);
    const Run run{parsed == Method::antithetic ? n_paths / 2 : n_paths, first_obs, seed, threads, chunk_obs};
    if (run.observations < 2) throw std::invalid_argument("At least two observations are needed.");
    Moments m;
    {
        py::gil_scoped_release release;
        m = price(kernel, contract.schedule, parsed, run, coefficient, known_geometric);
    }
    const double n = static_cast<double>(m.n);
    return py::make_tuple(m.mean_x, std::sqrt(m.yy / (n - 1.0) / n), m.n);
}

py::tuple fit_control(double spot, double rate, double dividend, double volatility, double strike, double maturity,
                      const std::vector<double>& fixing_times, uint64_t pilot_paths, uint64_t seed, int threads,
                      size_t chunk_obs, const std::string& backend) {
    const Contract contract(spot, rate, dividend, volatility, strike, maturity, fixing_times);
    const Kernel& kernel = find_kernel(backend);
    if (pilot_paths < 2) throw std::invalid_argument("At least two observations are needed.");
    Moments m;
    {
        py::gil_scoped_release release;
        m = pilot(kernel, contract.schedule, Run{pilot_paths, 0, seed, threads, chunk_obs});
    }
    const double n = static_cast<double>(m.n);
    return py::make_tuple(m.yy > 0.0 ? m.xy / m.yy : 0.0, m.yy / (n - 1.0), m.xy / (n - 1.0));
}

py::tuple payoffs_from_shocks(double spot, double rate, double dividend, double volatility, double strike,
                              double maturity, const std::vector<double>& fixing_times, const Array& shocks,
                              const std::string& backend) {
    if (shocks.ndim() != 2 || static_cast<size_t>(shocks.shape(1)) != fixing_times.size()) {
        throw std::invalid_argument("Shocks must have shape (paths, fixings).");
    }
    const Contract contract(spot, rate, dividend, volatility, strike, maturity, fixing_times);
    const Kernel& kernel = find_kernel(backend);
    const size_t n = static_cast<size_t>(shocks.shape(0));
    Array arithmetic(shocks.shape(0)), geometric(shocks.shape(0));
    const double* z = shocks.data();
    double *a = arithmetic.mutable_data(), *g = geometric.mutable_data();
    {
        py::gil_scoped_release release;
        kernel.both_from_normals(contract.schedule, z, n, a, g);
    }
    return py::make_tuple(arithmetic, geometric);
}

Array normals(uint64_t seed, uint64_t first_obs, size_t n, size_t fixings, uint32_t stream, const std::string& backend) {
    const Kernel& kernel = find_kernel(backend);
    if (n > CHUNK) throw std::invalid_argument("Ask for one chunk at a time.");
    Array out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(fixings)});
    kernel.normals(Draws{seed, first_obs, stream}, n, fixings, out.mutable_data());
    return out;
}

// Any strides that are whole numbers of doubles, so broadcast arrays are read without a copy.
using Strided = py::array_t<double, py::array::forcecast>;

Matrix matrix(const Strided& a) {
    constexpr ptrdiff_t size = sizeof(double);
    if (a.strides(0) % size != 0 || a.strides(1) % size != 0) throw std::invalid_argument("Unsupported strides.");
    return {a.data(), a.strides(0) / size, a.strides(1) / size};
}

Array smoothed(double spot, double strike, const Strided& means, const Strided& sds, const Strided& normals,
               double tolerance, int threads, const std::string& backend, bool series) {
    for (const Strided* a : {&means, &sds, &normals}) {
        if (a->ndim() != 2 || a->shape(0) != means.shape(0) || a->shape(1) != means.shape(1) || a->shape(0) == 0) {
            throw std::invalid_argument("Means, sds and normals must have the same shape (fixings, paths).");
        }
    }
    const Kernel& kernel = find_kernel(backend);
    const SmoothInput input{static_cast<size_t>(means.shape(0)), std::log(spot / strike), strike, tolerance, series,
                            matrix(means), matrix(sds), matrix(normals)};
    Array out(means.shape(1));
    double* to = out.mutable_data();
    const size_t paths = static_cast<size_t>(means.shape(1));
    try {
        py::gil_scoped_release release;
        smoothed_remainder(kernel, input, paths, threads, to);
    } catch (const std::domain_error& error) {
        PyErr_SetString(PyExc_ArithmeticError, error.what());
        throw py::error_already_set();
    }
    return out;
}

Array smoothed_greeks(double spot, double strike, const Strided& means, const Strided& sds, const Strided& normals,
                      const Strided& scale_means, const Strided& scale_sds, double tolerance, int threads,
                      const std::string& backend, bool series) {
    for (const Strided* a : {&means, &sds, &normals, &scale_means, &scale_sds}) {
        if (a->ndim() != 2 || a->shape(0) != means.shape(0) || a->shape(1) != means.shape(1) || a->shape(0) == 0) {
            throw std::invalid_argument("All arrays must have the same shape (fixings, paths).");
        }
    }
    const Kernel& kernel = find_kernel(backend);
    const GreeksInput input{static_cast<size_t>(means.shape(0)), std::log(spot / strike), strike, tolerance, series,
                            matrix(means), matrix(sds), matrix(normals), matrix(scale_means), matrix(scale_sds)};
    Array out({py::ssize_t(4), means.shape(1)});
    double* to = out.mutable_data();
    const size_t paths = static_cast<size_t>(means.shape(1));
    try {
        py::gil_scoped_release release;
        remainder_derivatives(kernel, input, paths, threads, to);
    } catch (const std::domain_error& error) {
        PyErr_SetString(PyExc_ArithmeticError, error.what());
        throw py::error_already_set();
    }
    return out;
}

py::tuple qe_moments_of(double rate, double dividend, double v0, double kappa, double theta, double xi, double rho,
                        const std::vector<double>& gaps, const Strided& normals, int threads, const std::string& backend) {
    constexpr ptrdiff_t size = sizeof(double);
    if (normals.ndim() != 3 || normals.shape(0) != static_cast<ptrdiff_t>(gaps.size()) || normals.shape(1) == 0) {
        throw std::invalid_argument("Normals must have shape (fixings, steps, paths).");
    }
    for (int i = 0; i < 3; ++i) {
        if (normals.strides(i) % size != 0) throw std::invalid_argument("Unsupported strides.");
    }
    const Kernel& kernel = find_kernel(backend);
    const size_t steps = static_cast<size_t>(normals.shape(1)), paths = static_cast<size_t>(normals.shape(2));
    std::vector<QeStep> intervals;
    for (const double gap : gaps) intervals.push_back(qe_step(rate, dividend, kappa, theta, xi, rho, gap, steps));
    const QeInput input{gaps.size(), steps, v0, 1.0 - rho * rho, intervals.data(), normals.data(),
                        normals.strides(0) / size, normals.strides(1) / size, normals.strides(2) / size};
    Array means({normals.shape(0), normals.shape(2)}), sds({normals.shape(0), normals.shape(2)});
    double *to_means = means.mutable_data(), *to_sds = sds.mutable_data();
    {
        py::gil_scoped_release release;
        qe_moments(kernel, input, paths, threads, to_means, to_sds);
    }
    return py::make_tuple(means, sds);
}

Array inv_norm_cdf(const Array& u, const std::string& backend) {
    const Kernel& kernel = find_kernel(backend);
    Array z(std::vector<py::ssize_t>(u.shape(), u.shape() + u.ndim()));
    const double* in = u.data();
    double* out = z.mutable_data();
    const size_t n = static_cast<size_t>(u.size());
    {
        py::gil_scoped_release release;
        kernel.inverse_normal(in, out, n);
    }
    return z;
}

Array heston_known(double spot, double rate, double dividend, double v0, double kappa, double theta, double xi,
                   double rho, const std::vector<double>& fixing_times, double maturity,
                   const std::vector<double>& strikes, double tolerance, bool derivatives) {
    const HestonParams params{spot, rate, dividend, v0, kappa, theta, xi, rho};
    std::vector<double> values;
    try {
        py::gil_scoped_release release;
        values = heston_known_parts(params, fixing_times, maturity, strikes, tolerance, derivatives);
    } catch (const std::domain_error& error) {
        PyErr_SetString(PyExc_ArithmeticError, error.what());
        throw py::error_already_set();
    }
    Array out(static_cast<py::ssize_t>(values.size()));
    std::copy(values.begin(), values.end(), out.mutable_data());
    return out;
}

// For the tests of parallel_for: which tasks ran, if task `failing` throws and the system
// refuses every thread after the first `allowed`.
std::vector<int> parallel_tasks(int tasks, int threads, int failing, int allowed) {
    std::vector<int> runs(static_cast<size_t>(tasks));
    int started = 0;
    py::gil_scoped_release release;
    parallel_for(
        static_cast<uint64_t>(tasks), threads,
        [&](uint64_t i) {
            if (static_cast<int>(i) == failing) throw std::runtime_error("task failed");
            ++runs[static_cast<size_t>(i)];
        },
        [&](const auto& worker) {
            if (started++ >= allowed) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
            return std::thread(worker);
        });
    return runs;
}

}  // namespace

PYBIND11_MODULE(_native, m) {
    using py::arg;
    m.doc() = "Optional C++17 kernels for arithmetic Asian puts and barrier gamma.";
    m.def("backend_info", &backend_info);
    m.def("barrier_gamma", &barrier::estimate, py::call_guard<py::gil_scoped_release>());
    m.def("price_asian", &price_asian, "(mean, standard error, independent observations)",
          arg("spot"), arg("rate"), arg("dividend"), arg("volatility"), arg("strike"), arg("maturity"),
          arg("fixing_times"), arg("n_paths"), arg("seed"), arg("method") = "iid", arg("coefficient") = 0.0,
          arg("known_geometric") = 0.0, arg("threads") = 1, arg("chunk_obs") = CHUNK, arg("backend") = "auto",
          arg("first_obs") = 0);
    m.def("fit_control", &fit_control, "(coefficient, variance of the control, covariance)",
          arg("spot"), arg("rate"), arg("dividend"), arg("volatility"), arg("strike"), arg("maturity"),
          arg("fixing_times"), arg("pilot_paths"), arg("seed"), arg("threads") = 1, arg("chunk_obs") = CHUNK,
          arg("backend") = "auto");
    m.def("payoffs_from_shocks", &payoffs_from_shocks, "Discounted arithmetic and geometric puts, path by path",
          arg("spot"), arg("rate"), arg("dividend"), arg("volatility"), arg("strike"), arg("maturity"),
          arg("fixing_times"), arg("shocks"), arg("backend") = "auto");
    m.def("normals", &normals, "The normals behind the simulated paths",
          arg("seed"), arg("first_obs"), arg("paths"), arg("fixings"), arg("stream") = 0, arg("backend") = "auto");
    m.def("inv_norm_cdf", &inv_norm_cdf, arg("u"), arg("backend") = "auto");
    m.def("smoothed_remainder", &smoothed, arg("spot"), arg("strike"), arg("means"), arg("sds"), arg("normals"),
          arg("tolerance"), arg("threads") = 1, arg("backend") = "auto", arg("series") = true);
    m.def("remainder_derivatives", &smoothed_greeks, arg("spot"), arg("strike"), arg("means"), arg("sds"),
          arg("normals"), arg("scale_means"), arg("scale_sds"), arg("tolerance") = 1e-7, arg("threads") = 1,
          arg("backend") = "auto", arg("series") = true);
    m.def("qe_moments", &qe_moments_of, arg("rate"), arg("dividend"), arg("v0"), arg("kappa"), arg("theta"), arg("xi"),
          arg("rho"), arg("gaps"), arg("normals"), arg("threads") = 1, arg("backend") = "auto");
    m.def("heston_known_parts", &heston_known, arg("spot"), arg("rate"), arg("dividend"), arg("v0"), arg("kappa"),
          arg("theta"), arg("xi"), arg("rho"), arg("fixing_times"), arg("maturity"), arg("strikes"),
          arg("tolerance") = 1e-9, arg("derivatives") = false);
    m.def("philox4x32_10", [](uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
        const PhiloxBlock r = philox4x32_10({{c0, c1, c2, c3}}, k0, k1);
        return py::make_tuple(r.c[0], r.c[1], r.c[2], r.c[3]);
    });
    m.def("benchmark_stage", [](int stage, size_t paths, size_t fixings, const std::string& backend) {
        const Kernel& kernel = find_kernel(backend);
        py::gil_scoped_release release;
        return kernel.stage(stage, paths, fixings);
    }, arg("stage"), arg("paths"), arg("fixings"), arg("backend") = "auto");
    m.def("_parallel_tasks", &parallel_tasks);
}
