"""Tables and the figure from the output of benchmarks.smooth_rqmc_study.

    python -m benchmarks.smooth_rqmc_analysis results/rqmc-smooth-v1

Writes summary.json, summary.md and rmse-vs-n.svg into the same folder. No simulation here.
RMSE is that of one observation about the deterministic reference; under Heston it contains the
time-stepping bias, so the standard deviation is given beside it.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.rqmc_analysis import wilson
from mcpricing.smooth_qmc import SCALE, WIDENED

BOOTSTRAPS = 4000
BOOTSTRAP_SEED = 20261231
SLOPE_N_MIN = 256
METHODS = ("plain", "control", "split", "smooth", "smooth-wide", "smooth-exact-law", "smooth-wide-exact-law")
SHOWN = {"plain": "plain put", "control": "geometric control", "split": "split", "smooth": "split + smoothing",
         "smooth-wide": "split + smoothing, wide tails"}
COLOURS = dict(zip(SHOWN, ("#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2")))
MARKERS = dict(zip(SHOWN, "osD^v"))


def load(folder, part):
    files = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{part}-*.json"))]
    names = [p.stem.removeprefix(part + "-") for p in sorted(folder.glob(f"{part}-*.json"))]
    return dict(zip(names, files))


def accuracy_rows(record, rng):
    """RMSE and standard deviation at each n, and the slope of the latter, with 95% bootstrap intervals.

    The split alone returns exactly its known part when no path lands between the edge and the strike, so
    several observations of a cell can be equal. "largest_tie" counts them. When a resample is all ties its
    standard deviation is zero and the slope has no interval: slope_interval is then null.
    """
    groups = {}
    for cell in record["cells"]:
        groups.setdefault((cell["strike"], cell["source"], cell["method"]), []).append(cell)
    rows = []
    for (strike, source, method), cells in groups.items():
        cells.sort(key=lambda c: c["n"])
        n = np.array([c["n"] for c in cells])
        errors = np.array([c["errors"] for c in cells])
        picks = rng.integers(0, errors.shape[1], (BOOTSTRAPS, *errors.shape))
        sample = np.take_along_axis(errors[None], picks, axis=2)
        sd, boot = errors.std(axis=1, ddof=1), sample.std(axis=2, ddof=1)
        rmse, boot_rmse = np.sqrt((errors**2).mean(axis=1)), np.sqrt((sample**2).mean(axis=2))
        fit = n >= SLOPE_N_MIN
        x = np.log(n[fit]) - np.log(n[fit]).mean()
        slope = lambda y: np.log(y[..., fit]) @ x / (x @ x)
        ties = [int(np.unique(e, return_counts=True)[1].max()) for e in errors]
        rows.append({"strike": strike, "source": source, "method": method, "n": n.tolist(),
                     "rmse": rmse.tolist(), "rmse_interval": np.quantile(boot_rmse, (.025, .975), axis=0).T.tolist(),
                     "sd": sd.tolist(), "largest_tie": ties,
                     "slope": float(slope(sd)) if (sd[fit] > 0).all() else None,
                     "slope_interval": np.quantile(slope(boot), (.025, .975)).tolist()
                     if (boot[:, fit] > 0).all() else None})
    return rows


def gain_rows(record, rng):
    """RMSE of independent paths over RMSE of scrambled points at equal n, same method, 95% bootstrap interval."""
    cells = {(c["strike"], c["method"], c["source"], c["n"]): np.array(c["errors"]) for c in record["cells"]}
    best = "pca" if any(source == "pca" for _, _, source, _ in cells) else "rqmc"
    rmse = lambda e: np.sqrt((e**2).mean(axis=-1))
    rows = []
    for (strike, method, source, n), mc in cells.items():
        if source == "mc":
            q = cells[strike, method, best, n]
            draw = lambda e: rmse(e[rng.integers(0, len(e), (BOOTSTRAPS, len(e)))])
            low, high = np.quantile(draw(mc) / draw(q), (.025, .975))
            rows.append({"strike": strike, "method": method, "n": n, "mc": float(rmse(mc)), "rqmc": float(rmse(q)),
                         "gain": float(rmse(mc) / rmse(q)), "interval": [float(low), float(high)]})
    return rows


def timing_rows(record, gains):
    """Median seconds, and efficiency: MSE times seconds of the first method over that of the second.

    MSE from the accuracy part at the same n; an efficiency above 1 favours the scrambled points.
    """
    seconds = {(c["case"], c["n"], c["method"], c["source"]): np.quantile(c["seconds"], (.25, .5, .75)).tolist()
               for c in record["cells"]}
    rows = []
    for (case, n, method, source), quartiles in seconds.items():
        row = {"case": case, "n": n, "method": method, "source": source, "quartiles": quartiles}
        if source == "rqmc":
            errors = {g["method"]: g for g in gains[case] if g["n"] == n and g["strike"] == record["strike"]}
            cost = lambda m, s: errors[m][s]**2 * seconds[case, n, m, s][1]
            row["over_own_mc"] = cost(method, "mc") / cost(method, "rqmc")
            row["over_control_mc"] = cost("control", "mc") / cost(method, "rqmc")
        rows.append(row)
    return rows


def pilot_choice(pilots):
    """Geometric mean over the cases of the standard deviation of each setting."""
    out = {}
    for group, cases in (("GBM", [c for c in pilots if len(c) > 1]), ("Heston", [c for c in pilots if len(c) == 1])):
        for kind in ("order", "width"):
            logs = {}
            for case in cases:
                for row in pilots[case]["rows"]:
                    if row["kind"] == kind:
                        logs.setdefault(json.dumps(row["setting"]), []).append(math.log(row["sd"]))
            out[f"{group} {kind}"] = sorted(((math.exp(np.mean(v)), json.loads(k), np.exp(v).tolist())
                                             for k, v in logs.items()), key=lambda t: t[0])
    return out


def coverage_rows(record):
    rows = []
    for cell in record["cells"]:
        row = {k: v for k, v in cell.items() if k not in ("of_reference", "of_own_mean")}
        for target in ("of_reference", "of_own_mean"):
            row[target] = []
            for c in cell[target]:
                hits = c["intervals"] - c["too_low"] - c["too_high"]
                row[target].append({"randomisations": c["randomisations"], "covered": hits / c["intervals"],
                                    "wilson": wilson(hits, c["intervals"])})
        rows.append(row)
    return rows


def percent(c):
    return f"{100 * c['covered']:.1f} [{100 * c['wilson'][0]:.1f}, {100 * c['wilson'][1]:.1f}]"


def slope_text(row):
    if row["slope"] is None:
        return "none"
    interval = row["slope_interval"]
    return f"{row['slope']:.2f} " + (f"[{interval[0]:.2f}, {interval[1]:.2f}]" if interval else "[no interval: ties]")


def markdown(s):
    lines = ["# RQMC on the smoothed remainder: tables", "",
             "Generated by benchmarks/smooth_rqmc_analysis.py; see FINDINGS.md for the reading.", ""]
    for name, rows in s["pilot"].items():
        lines += [f"## Pilot, {name}: standard deviation of one observation", "",
                  "| setting | geometric mean | by case |", "|---|---|---|"]
        lines += [f"| {setting} | {mean:.3e} | {', '.join(f'{v:.2e}' for v in each)} |" for mean, setting, each in rows]
        lines.append("")
    for case, rows in s["accuracy"].items():
        for strike in sorted({r["strike"] for r in rows}):
            chosen = [r for r in rows if r["strike"] == strike]
            lines += [f"## {case}, K = {strike:g}: RMSE of one observation (slope: of its standard deviation, "
                      f"n >= {SLOPE_N_MIN})", "",
                      "| method | source | " + " | ".join(f"n={n}" for n in chosen[0]["n"]) + " | sd at largest n | slope |",
                      "|---|---|" + "---|" * (len(chosen[0]["n"]) + 2)]
            for r in sorted(chosen, key=lambda r: (METHODS.index(r["method"]), r["source"] != "mc")):
                lines.append(f"| {r['method']} | {r['source']} | " + " | ".join(f"{v:.2e}" for v in r["rmse"])
                             + f" | {r['sd'][-1]:.2e} | {slope_text(r)} |")
            lines.append("")
    lines += ["## RMSE gain of scrambled points over independent paths, same method, equal n", "",
              "| case | K | method | n | MC | RQMC | gain [95%] |", "|---|---|---|---|---|---|---|"]
    for case, rows in s["gain"].items():
        lines += [f"| {case} | {r['strike']:g} | {r['method']} | {r['n']} | {r['mc']:.2e} | {r['rqmc']:.2e} | "
                  f"{r['gain']:.1f} [{r['interval'][0]:.1f}, {r['interval'][1]:.1f}] |"
                  for r in rows if r["n"] in (1024, 4096, 16384)]
    lines.append("")
    if s["timings"]:
        lines += ["## Seconds for 32 observations, K = 100: median [quartiles]", "",
                  "| case | n | method | source | seconds | efficiency over own MC | over control MC |",
                  "|---|---|---|---|---|---|---|"]
        for r in s["timings"]:
            low, median, high = r["quartiles"]
            ratios = " | ".join(f"{r[k]:.1f}" if k in r else "" for k in ("over_own_mc", "over_control_mc"))
            lines.append(f"| {r['case']} | {r['n']} | {r['method']} | {r['source']} | {median:.4f} "
                         f"[{low:.4f}, {high:.4f}] | {ratios} |")
        lines.append("")
    if s["bias"]:
        lines += ["## Time-stepping bias of the Heston remainder", "",
                  "| case | scheme | K | steps | bias | standard error | minus 4 steps | standard error |",
                  "|---|---|---|---|---|---|---|---|"]
        for case, record in s["bias"].items():
            for r in record["rows"]:
                lines.append(f"| {case} | {r['scheme']} | {r['strike']:g} | {r['steps']} | {r['bias']:.2e} | "
                             f"{r['standard_error']:.1e} | {r['minus_finest']:.2e} | "
                             f"{r['minus_finest_standard_error']:.1e} |")
        lines.append("")
    if s["coverage"]:
        lines += ["## Coverage of nominal 95% Student-t intervals, per cent", "",
                  "| case | K | n | method | skewness | excess kurtosis | target | R=8 | R=16 | R=32 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for case, rows in s["coverage"].items():
            for r in rows:
                for target in ("of_reference", "of_own_mean"):
                    lines.append(f"| {case} | {r['strike']:g} | {r['n']} | {r['method']} | {r['skewness']:.1f} | "
                                 f"{r['excess_kurtosis']:.1f} | {target[3:].replace('_', ' ')} | "
                                 + " | ".join(percent(c) for c in r[target]) + " |")
        lines.append("")
    return "\n".join(lines)


def plot(accuracy, path):
    """RMSE against n for two problems, independent paths beside scrambled points."""
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "rqmc-smooth-v1", "font.size": 9, "axes.edgecolor": "#898781",
                         "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    panels = (("monthly-K100", 100.0, "pca", "GBM monthly-K100"), ("B", 100.0, "rqmc", "Heston case B, K = 100"))
    figure, axes = plt.subplots(2, 2, figsize=(9, 7.5), sharex=True, sharey="row", layout="constrained")
    for i, (case, strike, rqmc, title) in enumerate(panels):
        for j, (source, words) in enumerate((("mc", "Monte Carlo"), (rqmc, "RQMC"))):
            axis = axes[i, j]
            for r in accuracy[case]:
                if r["strike"] == strike and r["source"] == source and r["method"] in SHOWN:
                    y, (low, high) = np.array(r["rmse"]), np.array(r["rmse_interval"]).T
                    axis.errorbar(r["n"], y, (y - low, high - y), color=COLOURS[r["method"]], linewidth=1.8,
                                  marker=MARKERS[r["method"]], markersize=5, elinewidth=1, label=SHOWN[r["method"]])
            axis.set_title(f"{title}, {words}", loc="left")
            axis.set(xscale="log", yscale="log")
            axis.grid(color="#e1e0d9", linewidth=0.6)
            axis.spines[["top", "right"]].set_visible(False)
        axes[i, 0].set_ylabel("RMSE of one observation")
    for axis in axes[1]:
        axis.set_xlabel("paths per observation, n")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    figure.savefig(path, **({"metadata": {"Date": None}} if path.suffix == ".svg" else {"dpi": 110}))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    accuracy = load(folder, "accuracy")
    summary = {"frozen_widening": [WIDENED, SCALE], "pilot": pilot_choice(load(folder, "pilot")),
               "accuracy": {c: accuracy_rows(r, rng) for c, r in accuracy.items()},
               "gain": {c: gain_rows(r, rng) for c, r in accuracy.items()},
               "bias": {c: {"rows": r["rows"], "table_error": r["table_error"]} for c, r in load(folder, "bias").items()},
               "coverage": {c: coverage_rows(r) for c, r in load(folder, "coverage").items()}}
    timings = folder / "timings.json"
    summary["timings"] = (timing_rows(json.loads(timings.read_text(encoding="utf-8")), summary["gain"])
                          if timings.exists() else [])
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (folder / "summary.md").write_text(markdown(summary), encoding="utf-8", newline="\n")
    if {"monthly-K100", "B"} <= set(summary["accuracy"]):
        plot(summary["accuracy"], folder / "rmse-vs-n.svg")


if __name__ == "__main__":
    main()
