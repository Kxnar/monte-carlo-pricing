"""Tables and plots from the output of benchmarks.rqmc_study.

    python -m benchmarks.rqmc_analysis results/rqmc-v1

Reads accuracy-*.json, coverage-*.json and, if present, timings.json; writes summary.json,
summary.md, rmse-vs-n.svg and rmse-vs-seconds.svg into the same folder. No simulation here.

RMSE is that of one observation (one randomisation, or n independent paths) about the
deterministic reference. An estimate that averages R observations has RMSE / sqrt(R).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from mcpricing.qmc import CONSTRUCTIONS, average_variance_shares
from mcpricing.workbench import _decode_asian

BOOTSTRAPS = 4000
BOOTSTRAP_SEED = 20261226
SLOPE_N_MIN = 1024          # slopes are fitted on n >= 1024, away from the small-n regime
ROUNDING = 1e-10            # an RMSE below this is floating-point rounding, not sampling error
SOURCES = ("mc", "increments", "bridge", "pca")
LABELS = {"mc": "Monte Carlo", "increments": "RQMC increments", "bridge": "RQMC bridge", "pca": "RQMC PCA"}
PLOT_CASES = ("monthly-K100", "stress-52")
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")  # one per source, fixed order; markers differ too


def load(folder, part):
    files = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{part}-*.json"))]
    return {f["case"]["case_id"]: f for f in files}


def wilson(hits, n, z=1.959963984540054):
    p, scale = hits / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return centre - half, centre + half


def errors_of(record, cell, control):
    """Error of each observation under one frozen coefficient."""
    betas = record["pilot"]["coefficients"]
    beta = {"none": 0.0, "mc_pilot": betas["mc"], "unit": 1.0,
            "rqmc_pilot": betas[cell["source"]]}[control]
    return (np.array(cell["arithmetic"]) - record["reference"]
            - beta * (np.array(cell["geometric"]) - record["geometric_mean"]))


def rmse_table(record, rng):
    """RMSE per n and log-log slope, each with a 95% percentile bootstrap interval.

    Observations are resampled within each n. The cells at different n are independent runs, so
    the slope interval comes from refitting the line to independently resampled RMSEs.
    """
    rows = []
    for source in SOURCES:
        cells = sorted((c for c in record["cells"] if c["source"] == source), key=lambda c: c["n"])
        n = np.array([c["n"] for c in cells])
        for control in ("none", "mc_pilot"):
            squares = np.array([errors_of(record, c, control) ** 2 for c in cells])
            rmse = np.sqrt(squares.mean(axis=1))
            row = {"source": source, "control": control, "n": n.tolist(), "rmse": rmse.tolist()}
            if rmse.max() < ROUNDING:
                rows.append({**row, "note": "control is exact, error is rounding"})
                continue
            picks = rng.integers(0, squares.shape[1], (BOOTSTRAPS, *squares.shape))
            boot = np.sqrt(np.take_along_axis(squares[None], picks, axis=2).mean(axis=2))
            row["rmse_interval"] = np.quantile(boot, (0.025, 0.975), axis=0).T.tolist()
            fit = n >= SLOPE_N_MIN
            if fit.sum() >= 3:
                x = np.log(n[fit]) - np.log(n[fit]).mean()
                slope = lambda y: np.log(y[..., fit]) @ x / (x @ x)
                row["slope"] = float(slope(rmse))
                row["slope_interval"] = np.quantile(slope(boot), (0.025, 0.975)).tolist()
            rows.append(row)
    return rows


def coverage_table(record):
    rows = []
    for cell in record["cells"]:
        row = {k: cell[k] for k in ("source", "n", "control", "coefficient", "rmse", "rmse_relative_se",
                                    "bias", "sd", "skewness", "excess_kurtosis")}
        row["bias_z"] = cell["bias"] / cell["sd"] * math.sqrt(record["replicates"]) if cell["sd"] else None
        if cell["rmse"] < ROUNDING:
            row["note"] = "control is exact, error is rounding"
        else:
            row["coverage"] = []
            for i in cell["intervals"]:
                hits = i["intervals"] - i["too_low"] - i["too_high"]
                row["coverage"].append({"randomisations": i["randomisations"], "intervals": i["intervals"],
                                        "covered": hits / i["intervals"],
                                        "wilson": wilson(hits, i["intervals"]),
                                        "too_low": i["too_low"], "too_high": i["too_high"]})
        rows.append(row)
    return rows


def best_coefficients(record):
    """In-sample best beta and its RMSE from the 32,000 coverage observations (a bound, not a method)."""
    rows = []
    for cell in record["payoff_covariance"]:
        (va, cov), (_, vg) = cell["covariance"]
        beta = cov / vg if vg else 0.0
        rows.append({"source": cell["source"], "n": cell["n"], "beta": beta,
                     "sd": math.sqrt(max(va - beta * cov, 0.0))})
    return rows


def variance_shares(record):
    """Share of Var(arithmetic average) explained by the first 1, 2, 3 coordinates (exact)."""
    model, contract = _decode_asian(record["case"])
    return {c: average_variance_shares(model, contract, c)["cumulative"] for c in CONSTRUCTIONS}


def gain_table(rows):
    """RMSE ratios at equal n from the 32,000 coverage observations; above 1 means the second wins."""
    rmse = {(r["source"], r["control"], r["n"]): r["rmse"] for r in rows}
    gains = []
    for n in sorted({r["n"] for r in rows}):
        if rmse["mc", "mc_pilot", n] < ROUNDING:
            continue
        for source in SOURCES:
            gain = {"n": n, "source": source,
                    "over_mc_no_control": rmse["mc", "none", n] / rmse[source, "none", n],
                    "over_mc_both_with_control": rmse["mc", "mc_pilot", n] / rmse[source, "mc_pilot", n],
                    "from_adding_control": rmse[source, "none", n] / rmse[source, "mc_pilot", n]}
            gains.append(gain)
    return gains


def coefficient_table(rows, best):
    """RMSE of each frozen coefficient over that of the plain Monte Carlo pilot; below 1 is better."""
    best_sd = {(b["source"], b["n"]): b for b in best}
    rmse = {(r["source"], r["n"], r["control"]): r["rmse"] for r in rows}
    table = []
    for (source, n, control), value in rmse.items():
        if control == "rqmc_pilot" and rmse[source, n, "mc_pilot"] > ROUNDING:
            base = rmse[source, n, "mc_pilot"]
            table.append({"source": source, "n": n, "unit": rmse[source, n, "unit"] / base,
                          "rqmc_pilot": value / base, "best": best_sd[source, n]["sd"] / base,
                          "best_beta": best_sd[source, n]["beta"]})
    return table


def timing_table(record):
    return [{"case": c["case_id"], "n": c["n"], "method": c["method"],
             "median": float(np.median(c["seconds"])),
             "quartiles": np.quantile(c["seconds"], (0.25, 0.75)).tolist()} for c in record["cells"]]


def efficiency_table(coverage_rows, timings):
    """1 / (RMSE^2 x seconds), relative to Monte Carlo with the control; pilots are not counted."""
    seconds = {(t["case"], t["n"], t["method"]): t["median"] for t in timings}
    table = []
    for case, rows in coverage_rows.items():
        for n in (64, 1024):
            work = {}
            for r in rows:
                method = r["source"] + {"none": "", "mc_pilot": "+control"}.get(r["control"], "skip")
                if r["n"] == n and r["rmse"] > ROUNDING and (case, n, method) in seconds:
                    work[method] = r["rmse"] ** 2 * seconds[case, n, method]
            if "mc+control" in work:
                table.append({"case": case, "n": n, **{m: work["mc+control"] / w for m, w in work.items()}})
    return table


def markdown(summary):
    lines = ["# RQMC tables", "", "Generated by benchmarks/rqmc_analysis.py; see FINDINGS.md for the reading.", ""]
    for case, rows in summary["accuracy"].items():
        lines += [f"## {case}: RMSE of one observation", "",
                  "| method | control | " + " | ".join(f"n={n}" for n in rows[0]["n"]) + f" | slope (n>={SLOPE_N_MIN}) |",
                  "|---|---|" + "---|" * (len(rows[0]["n"]) + 1)]
        for r in rows:
            slope = r.get("note", "")
            if "slope" in r:
                slope = f"{r['slope']:.2f} [{r['slope_interval'][0]:.2f}, {r['slope_interval'][1]:.2f}]"
            lines.append(f"| {LABELS[r['source']]} | {r['control']} | "
                         + " | ".join(f"{v:.2e}" for v in r["rmse"]) + f" | {slope} |")
        lines.append("")
    lines += ["## Share of the variance of the arithmetic average in the first 1, 2, 3 coordinates", "",
              "Exact closed Sobol' index Var(E[average | z_1..z_k]) / Var(average).", "",
              "| case | increments | bridge | pca |", "|---|---|---|---|"]
    for case, shares in summary["variance_shares"].items():
        lines.append(f"| {case} | " + " | ".join(
            ", ".join(f"{100 * v:.2f}%" for v in shares[c]) for c in CONSTRUCTIONS) + " |")
    lines += ["", "## RMSE ratios at equal n (32,000 observations; control = plain Monte Carlo pilot)", "",
              "| case | n | method | over MC, no control | over MC, both with control | from adding the control |",
              "|---|---|---|---|---|---|"]
    for case, gains in summary["gains"].items():
        for g in gains:
            lines.append(f"| {case} | {g['n']} | {LABELS[g['source']]} | {g['over_mc_no_control']:.2f} | "
                         f"{g['over_mc_both_with_control']:.2f} | {g['from_adding_control']:.2f} |")
    lines += ["", "## Choice of control coefficient: RMSE over that of the plain Monte Carlo pilot coefficient", "",
              "'best' uses the evaluation data itself, so it is a bound and not a method.", "",
              "| case | n | method | beta = 1 | RQMC pilot | best | best beta |", "|---|---|---|---|---|---|---|"]
    for case, rows in summary["coefficients"].items():
        for r in rows:
            lines.append(f"| {case} | {r['n']} | {LABELS[r['source']]} | {r['unit']:.3f} | "
                         f"{r['rqmc_pilot']:.3f} | {r['best']:.3f} | {r['best_beta']:.3f} |")
    lines.append("")
    for case, rows in summary["coverage"].items():
        lines += [f"## {case}: coverage of the nominal 95% interval, and choice of coefficient", "",
                  "| method | n | control | beta | RMSE | bias z | skewness | excess kurtosis | R=8 | R=16 | R=32 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            head = (f"| {LABELS[r['source']]} | {r['n']} | {r['control']} | {r['coefficient']:.4f} "
                    f"| {r['rmse']:.3e} | ")
            if "note" in r:
                lines.append(head + f"{r['note']} | | | | | |")
                continue
            lines.append(head + f"{r['bias_z']:.1f} | {r['skewness']:.1f} | {r['excess_kurtosis']:.1f} | " + " | ".join(
                f"{100 * c['covered']:.1f} [{100 * c['wilson'][0]:.1f}, {100 * c['wilson'][1]:.1f}]"
                for c in r["coverage"]) + " |")
        lines.append("")
    if summary["timings"]:
        methods = [s + c for s in SOURCES for c in ("", "+control")]
        lines += ["## Efficiency 1 / (RMSE^2 x seconds), Monte Carlo with control = 1", "",
                  "RMSE from 32,000 observations, median seconds, pilots not counted.", "",
                  "| case | n | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
        for row in summary["efficiency"]:
            lines.append(f"| {row['case']} | {row['n']} | " + " | ".join(f"{row[m]:.3g}" for m in methods) + " |")
        lines.append("")
        lines += ["## Seconds per estimate (32 observations), median [quartiles]", "",
                  "| case | method | n | seconds |", "|---|---|---|---|"]
        for t in summary["timings"]:
            lines.append(f"| {t['case']} | {t['method']} | {t['n']} | {t['median']:.4f} "
                         f"[{t['quartiles'][0]:.4f}, {t['quartiles'][1]:.4f}] |")
        lines.append("")
    return "\n".join(lines)


def plot(summary, path, x_of, x_label):
    """Two cases side by side, without (top) and with (bottom) the geometric control."""
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "rqmc-v1", "font.size": 9, "axes.edgecolor": "#898781",
                         "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    colours = dict(zip(SOURCES, COLOURS))
    markers = dict(zip(SOURCES, "osD^"))
    figure, axes = plt.subplots(2, 2, figsize=(9, 7), sharex="col", sharey="col", layout="constrained")
    for column, case in enumerate(PLOT_CASES):
        for r in summary["accuracy"][case]:
            axis = axes[int(r["control"] != "none"), column]
            # Error and cost of the full estimate: the mean of 32 observations.
            points = [(x_of(case, r, n), v / math.sqrt(32), lo / math.sqrt(32), hi / math.sqrt(32))
                      for n, v, (lo, hi) in zip(r["n"], r["rmse"], r["rmse_interval"])]
            x, y, low, high = np.array([p for p in points if p[0] is not None]).T
            axis.errorbar(x, y, (y - low, high - y), color=colours[r["source"]], marker=markers[r["source"]],
                          markersize=5, linewidth=1.8, elinewidth=1, label=LABELS[r["source"]])
        axes[0, column].set_title(f"{case}, no control", loc="left")
        axes[1, column].set_title(f"{case}, geometric control", loc="left")
        axes[1, column].set_xlabel(x_label)
    for axis in axes.flat:
        axis.set(xscale="log", yscale="log")
        axis.grid(color="#e1e0d9", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("RMSE of the 32-observation estimate")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    figure.savefig(path, metadata={"Date": None})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    accuracy, coverage = load(folder, "accuracy"), load(folder, "coverage")
    timing_file = folder / "timings.json"
    timings = timing_table(json.loads(timing_file.read_text(encoding="utf-8"))) if timing_file.exists() else []
    hashes = {json.dumps(r["provenance"]["source_sha256"]) for r in (*accuracy.values(), *coverage.values())}
    if len(hashes) > 1:
        print("warning: accuracy and coverage files come from different source versions")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    coverage_rows = {case: coverage_table(r) for case, r in coverage.items()}
    summary = {"slope_n_min": SLOPE_N_MIN, "bootstraps": BOOTSTRAPS,
               "accuracy": {case: rmse_table(r, rng) for case, r in accuracy.items()},
               "variance_shares": {case: variance_shares(r) for case, r in accuracy.items()},
               "gains": {case: gain_table(rows) for case, rows in coverage_rows.items()},
               "coverage": coverage_rows,
               "coefficients": {case: coefficient_table(coverage_rows[case], best_coefficients(r))
                                for case, r in coverage.items()},
               "timings": timings, "efficiency": efficiency_table(coverage_rows, timings)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (folder / "summary.md").write_text(markdown(summary), encoding="utf-8", newline="\n")
    if all(case in accuracy for case in PLOT_CASES):
        plot(summary, folder / "rmse-vs-n.svg", lambda case, r, n: n, "points per observation, n")
        if timings:
            seconds = {(t["case"], t["method"], t["n"]): t["median"] for t in timings}
            suffix = {"none": "", "mc_pilot": "+control"}
            plot(summary, folder / "rmse-vs-seconds.svg",
                 lambda case, r, n: seconds.get((case, r["source"] + suffix[r["control"]], n)),
                 "seconds per estimate (pilot excluded)")


if __name__ == "__main__":
    main()
