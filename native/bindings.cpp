#include "kernel.hpp"
#include "inv_norm.hpp"
#include "philox.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

mcpricing::Method parse_method(const std::string& method) {
    if (method == "iid") return mcpricing::Method::IID;
    if (method == "antithetic") return mcpricing::Method::Antithetic;
    if (method == "geometric_cv") return mcpricing::Method::GeometricCV;
    throw std::invalid_argument("Method must be iid, antithetic or geometric_cv.");
}

mcpricing::Backend parse_backend(const std::string& backend) {
    if (backend == "auto") return mcpricing::Backend::Auto;
    if (backend == "scalar") return mcpricing::Backend::Scalar;
    if (backend == "avx2") return mcpricing::Backend::Avx2;
    throw std::invalid_argument("Backend must be auto, scalar or avx2.");
}

std::string compiler_id() {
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

}  // namespace

PYBIND11_MODULE(_native, m) {
    m.doc() = "Optional C++17 Monte Carlo kernel for arithmetic Asian puts under GBM.";

    m.def(
        "backend_info",
        []() {
            const auto resolved = mcpricing::resolve_backend(mcpricing::Backend::Auto);
            py::dict info;
            info["active"] = mcpricing::backend_name(resolved);
            info["avx2_compiled"] = mcpricing::has_avx2_compiled();
            info["cpu_avx2_fma"] = mcpricing::cpu_supports_avx2_fma();
            info["compiler"] = compiler_id();
            info["default_chunk_obs"] = mcpricing::DEFAULT_CHUNK_OBS;
            return info;
        },
        "Return runtime ISA dispatch and compiler metadata.");

    m.def(
        "philox4x32_10",
        [](uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
            const auto out = mcpricing::philox4x32_10(c0, c1, c2, c3, k0, k1);
            return py::make_tuple(out[0], out[1], out[2], out[3]);
        },
        py::arg("c0"), py::arg("c1"), py::arg("c2"), py::arg("c3"),
        py::arg("k0"), py::arg("k1"),
        "Compute one Philox4x32-10 counter block.");

    m.def(
        "inv_norm_cdf",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> u,
           const std::string& backend) {
            const auto be = parse_backend(backend);
            const auto buf = u.request();
            py::array_t<double> out(buf.shape);
            auto out_buf = out.request();
            const size_t n = static_cast<size_t>(buf.size);
            {
                py::gil_scoped_release release;
                mcpricing::inv_norm_cdf_array_native(
                    static_cast<const double*>(buf.ptr),
                    static_cast<double*>(out_buf.ptr),
                    n, be);
            }
            return out;
        },
        py::arg("u"), py::arg("backend") = "auto",
        "Evaluate the inverse standard normal CDF on an array of probabilities in (0, 1).");

    m.def(
        "price_asian",
        [](double spot, double rate, double dividend, double volatility,
           double strike, double maturity, const std::vector<double>& fixing_times,
           uint64_t n_paths, uint64_t seed, const std::string& method,
           double coefficient, double known_geometric,
           int threads, uint64_t chunk_obs, const std::string& backend) {
            const auto meth = parse_method(method);
            const auto be = parse_backend(backend);
            const auto sched = mcpricing::build_schedule(
                spot, rate, dividend, volatility, strike, maturity, fixing_times);
            mcpricing::EstimateResult res;
            {
                py::gil_scoped_release release;
                res = mcpricing::price_asian_native(
                    sched, meth, n_paths, seed, coefficient, known_geometric,
                    threads, chunk_obs, be);
            }
            return py::make_tuple(res.mean, res.standard_error, res.independent_samples);
        },
        py::arg("spot"), py::arg("rate"), py::arg("dividend"), py::arg("volatility"),
        py::arg("strike"), py::arg("maturity"), py::arg("fixing_times"),
        py::arg("n_paths"), py::arg("seed"), py::arg("method") = "iid",
        py::arg("coefficient") = 0.0, py::arg("known_geometric") = 0.0,
        py::arg("threads") = 1, py::arg("chunk_obs") = mcpricing::DEFAULT_CHUNK_OBS,
        py::arg("backend") = "auto");

    m.def(
        "fit_control",
        [](double spot, double rate, double dividend, double volatility,
           double strike, double maturity, const std::vector<double>& fixing_times,
           uint64_t pilot_paths, uint64_t seed,
           int threads, uint64_t chunk_obs, const std::string& backend) {
            const auto be = parse_backend(backend);
            const auto sched = mcpricing::build_schedule(
                spot, rate, dividend, volatility, strike, maturity, fixing_times);
            mcpricing::PilotResult res;
            {
                py::gil_scoped_release release;
                res = mcpricing::fit_control_native(
                    sched, pilot_paths, seed, threads, chunk_obs, be);
            }
            return py::make_tuple(res.coefficient, res.variance, res.covariance);
        },
        py::arg("spot"), py::arg("rate"), py::arg("dividend"), py::arg("volatility"),
        py::arg("strike"), py::arg("maturity"), py::arg("fixing_times"),
        py::arg("pilot_paths"), py::arg("seed"),
        py::arg("threads") = 1, py::arg("chunk_obs") = mcpricing::DEFAULT_CHUNK_OBS,
        py::arg("backend") = "auto");

    m.def(
        "payoffs_from_shocks",
        [](double spot, double rate, double dividend, double volatility,
           double strike, double maturity, const std::vector<double>& fixing_times,
           py::array_t<double, py::array::c_style | py::array::forcecast> shocks,
           const std::string& backend) {
            const auto be = parse_backend(backend);
            const auto buf = shocks.request();
            if (buf.ndim != 2 || static_cast<size_t>(buf.shape[1]) != fixing_times.size()) {
                throw std::invalid_argument("Shocks must have shape (paths, fixings).");
            }
            const size_t n_paths = static_cast<size_t>(buf.shape[0]);
            py::array_t<double> out_arith(n_paths);
            py::array_t<double> out_geom(n_paths);
            auto arith_buf = out_arith.request();
            auto geom_buf = out_geom.request();
            const auto sched = mcpricing::build_schedule(
                spot, rate, dividend, volatility, strike, maturity, fixing_times);
            {
                py::gil_scoped_release release;
                mcpricing::payoffs_from_shocks_native(
                    sched,
                    static_cast<const double*>(buf.ptr),
                    n_paths,
                    static_cast<double*>(arith_buf.ptr),
                    static_cast<double*>(geom_buf.ptr),
                    be);
            }
            return py::make_tuple(out_arith, out_geom);
        },
        py::arg("spot"), py::arg("rate"), py::arg("dividend"), py::arg("volatility"),
        py::arg("strike"), py::arg("maturity"), py::arg("fixing_times"),
        py::arg("shocks"), py::arg("backend") = "auto");

    m.def(
        "benchmark_stages",
        [](uint64_t n_paths, size_t n_fixings, uint64_t seed,
           const std::string& stage, const std::string& backend) {
            int stage_id = 0;
            if (stage == "philox") stage_id = 0;
            else if (stage == "philox_invnorm") stage_id = 1;
            else if (stage == "exp") stage_id = 2;
            else throw std::invalid_argument("stage must be philox, philox_invnorm or exp.");
            const auto be = parse_backend(backend);
            double sink = 0.0;
            {
                py::gil_scoped_release release;
                sink = mcpricing::benchmark_stages_native(n_paths, n_fixings, seed, stage_id, be);
            }
            return sink;
        },
        py::arg("n_paths"), py::arg("n_fixings"), py::arg("seed"),
        py::arg("stage"), py::arg("backend") = "auto");
}
