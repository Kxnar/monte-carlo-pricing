"""Tables, figure and QuantLib check of basket_study.py.

    python benchmarks/basket_report.py quantlib --output DIR     writes DIR/quantlib.json
    python benchmarks/basket_study.py report --output DIR        prints the tables, draws DIR/law.svg

``quantlib`` prices every case of the families uneven, spots, hedged and equal-5 at volatility 20% with
Choi's (2018) quadrature engine at three settings. It is deterministic, and exact in the limit.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from split_figures import plt
from split_study import environment_metadata, recorded_command, write_json
from matplotlib.lines import Line2D
from basket_study import FAMILIES, METHODS, TARGETS, cases

POINTS = (10., 20., 26.)
COLOURS = {"Asian option": "#257de0", "basket": "#f47230", "Asian basket": "#00b894"}
KINDS = {"asian": ("Asian option", "o"), "asian-basket": ("Asian basket", "^"), "equal-2": ("basket", "s"), "equal-5": ("basket", "D"),
         "equal-30": ("basket", "h"), "uneven": ("basket", "v"), "hedged": ("basket", "X"), "spots": ("basket", "P"), "levelled": ("basket", "p")}
NAMES = {"equal-2": "2 equal assets", "equal-5": "5 equal assets", "equal-30": "30 equal assets", "uneven": "5 uneven assets",
         "hedged": "negative loading", "spots": "spots 80 to 120", "levelled": "the same, levelled", "asian": "Asian option", "asian-basket": "Asian basket"}
GAINS = METHODS[1:]


def quantlib(folder):
    import QuantLib as ql
    today, count = ql.Date(1, 1, 2025), ql.Actual365Fixed()
    ql.Settings.instance().evaluationDate = today
    flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0., count))
    rows = []
    for family in ("uneven", "spots", "hedged", "equal-5"):
        for parameters, average, strikes, reference in cases(family):
            if family == "equal-5" and parameters["vol"] != .2:
                continue
            vols = np.sqrt(np.diag(average.covariance))
            processes = ql.GeneralizedBlackScholesProcessVector([ql.BlackScholesMertonProcess(
                ql.QuoteHandle(ql.SimpleQuote(float(s))), flat, flat,
                ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), float(v), count)))
                for s, v in zip(average.forwards, vols)])
            matrix = ql.Matrix([[float(x) for x in row] for row in average.covariance/np.outer(vols, vols)])
            for strike in strikes:
                option = ql.BasketOption(ql.AverageBasketPayoff(ql.PlainVanillaPayoff(ql.Option.Put, strike), ql.Array(list(average.weights))),
                                         ql.EuropeanExercise(today+365))
                prices = []
                for points in POINTS:
                    option.setPricingEngine(ql.ChoiBasketEngine(processes, matrix, points))
                    prices.append(option.NPV())
                rows.append(dict(family=family, parameters=parameters, strike=strike, prices=prices, reference=reference(strike)))
        print(family, "done", flush=True)
    write_json(folder/"quantlib.json", dict(points=POINTS, rows=rows, command=recorded_command(), environment=environment_metadata()))


def constants(d, sd, cv2):
    """gain / R^p for p = 2, 3, 4 when V does not depend on G and has a gamma law (note, section 3)."""
    below = lambda n: .5*math.erfc((n*sd-d)/math.sqrt(2))
    density = math.exp(-.5*d*d)/math.sqrt(2*math.pi)
    # E[g^n 1{g < 1}] for g = G / K, whose logarithm is normal with mean -d sd.
    e0, e1, e2 = (math.exp(n*n*sd*sd/2-n*d*sd)*below(n) for n in (0, 1, 2))
    put = e0-e1
    total = (e0-2*e1+e2-put**2)/sd**2                                    # Var (1 - g)^+ / Var(log G)
    noise = e2*(1+cv2)-e1**2-(e1-e2-put*e1)**2/(total*sd**2)
    return np.array([4*total/noise, 24*total/density/((1+cv2)*(1+2*cv2)), 64*total/density**2/(2*cv2*(1+cv2)*(2+3*cv2))])


def slope(x, y, e):
    """Weighted slope of log y against log x and its standard error; relative errors below 1% count as 1%."""
    keep = np.array([v is not None and s is not None and s < .5*v for v, s in zip(y, e)], dtype=bool)
    x, y, e = np.log(np.array(x)[keep]), np.array(y, dtype=float)[keep], np.array(e, dtype=float)[keep]
    w = 1/np.maximum(e/y, .01)**2
    x = x-np.average(x, weights=w)
    return (w*x*np.log(y)).sum()/(w*x*x).sum(), 1/math.sqrt((w*x*x).sum())


def report(folder):
    data = {f: json.loads((folder/f"{f}.json").read_text(encoding="utf-8"))["rows"] for f in FAMILIES}
    for f, rows in data.items():
        for r, sd in zip(rows, [average.sd for _, average, strikes, _ in cases(f) for _ in strikes]):
            r["sd"] = sd
            if r["variance"][0] < 1e-18:                                # no plain path paid: rounding error only
                r["gains"] = r["gain_errors"] = [None]*3
    number = lambda x, e: "not measured" if x is None else f"{x:.3g} ({100*e/x:.1g}%)"

    print("Slopes of log gain against log R (standard error), at the money\n\n| family | varied | R | "+" | ".join(GAINS)+" |\n|---|---|---|"+"---:|"*3)
    chosen = [(f, "correlation, vol 20%", lambda r: r["parameters"].get("vol", .2) == .2) for f in ("equal-2", "equal-5", "equal-30", "asian-basket", "uneven", "spots", "levelled")]
    chosen += [("equal-5", "volatility, correlation .9", lambda r: r["parameters"]["rho"] == .9)]
    chosen += [(f, "volatility", lambda r: True) for f in ("asian", "hedged")]
    chosen += [("fixed-L", "E[V], Var(log G) = .04", lambda r: True), ("fixed-V", "Var(log G) up to .04", lambda r: r["parameters"]["log_g"] < .05),
               ("fixed-V", "Var(log G) from .16", lambda r: r["parameters"]["log_g"] > .15)]
    for f, varied, keep in chosen:
        rows = [r for r in data[f] if keep(r) and r["ratio"] and (r["strike"] == 100 or f.startswith("fixed"))]
        x = [r["ratio"] for r in rows]
        cells = [slope(x, [r["gains"][i] for r in rows], [r["gain_errors"][i] for r in rows]) for i in range(3)]
        print(f"| {f} | {varied} | {min(x):.3g} to {max(x):.3g} | "+" | ".join(f"{s:.2f} ({e:.2f})" for s, e in cells)+" |")

    print("\nSimulated gain / predicted gain: median and range, R >= 5, standard error under 10%; then the same for the closed form in d, sd(log G), R and c2\n")
    print("| family | "+" | ".join(GAINS)+" | "+" | ".join(f"{g}, closed form" for g in GAINS)+" |\n|---|"+"---:|"*6)
    for f in FAMILIES:
        cells = []
        for formula in (False, True):
            for i, power in enumerate((2, 3, 4)):
                q = [r["gains"][i]/(constants(r["d"], r["sd"], r["cv2"])[i]*r["ratio_at_strike"]**power if formula else r["predicted"][i]) for r in data[f]
                     if r["ratio"] and r["ratio"] >= 5 and r["gains"][i] and r["gain_errors"][i] < .1*r["gains"][i]]
                cells.append(f"{np.median(q):.2f}, {min(q):.2f} to {max(q):.2f} ({len(q)})" if q else "none")
        print(f"| {f} | "+" | ".join(cells)+" |")

    print("\n(estimate - deterministic price) / standard error\n\n| method | prices | beyond 1.96 | largest |\n|---|"+"---:|"*3)
    for i, m in enumerate(METHODS):
        # Fewer than 100 paths in the band: the split has no usable standard error.
        z = np.array([(r["estimate"][i]-r["price"])/r["standard_error"][i] for f in FAMILIES for r in data[f]
                      if r["price"] is not None and r["standard_error"][i] > 1e-15 and (m != "split" or r["paths_in_band"] >= 100)])
        print(f"| {m} | {len(z)} | {np.sum(abs(z) > 1.96)} | {abs(z).max():.2f} |")
    pairs = [(r["estimate"][i]-r["estimate"][3])/math.hypot(r["standard_error"][i], r["standard_error"][3])
             for f in FAMILIES for r in data[f] if r["price"] is None for i in (1, 2) if i == 1 or r["paths_in_band"] >= 100]
    print(f"\nNo deterministic price: control and split against smooth, {len(pairs)} differences, {np.sum(np.abs(pairs) > 1.96)} beyond 1.96, largest {np.abs(pairs).max():.2f}")

    print("\nNegative loading\n\n| volatility | strike | R | price | nearest piece only, error | smooth, error (standard error) | "+" | ".join(GAINS)+" |\n|"+"---:|"*9)
    for r in data["hedged"]:
        print(f"| {r['parameters']['vol']} | {r['strike']:.0f} | {r['ratio']:.3g} | {r['price']:.5f} | {r['nearest_piece_only']-r['price']:.2g} | "
              f"{r['estimate'][3]-r['price']:.1g} ({r['standard_error'][3]:.1g}) | "+" | ".join(number(g, e) for g, e in zip(r["gains"], r["gain_errors"]))+" |")

    for f in ("equal-30", "uneven", "spots", "levelled", "asian-basket"):
        print(f"\nGains, {NAMES[f]}, strike 100\n\n| correlation | volatility | R | "+" | ".join(GAINS)+" |\n|"+"---:|"*6)
        for r in data[f]:
            if r["strike"] == 100:
                print(f"| {r['parameters']['rho']} | {r['parameters'].get('vol', .2)} | {r['ratio_at_strike']:.3g} | "+" | ".join(number(g, e) for g, e in zip(r["gains"], r["gain_errors"]))+" |")
    losses = [(f, r["parameters"], r["strike"], round(r["ratio_at_strike"], 2), m, round(g, 3)) for f in FAMILIES for r in data[f] for m, g in zip(GAINS, r["gains"]) if g is not None and g < 1]
    print(f"\nWorse than plain: {len(losses)}", *losses, sep="\n")
    figure(folder, data)
    if (folder/"time.json").exists():
        seconds(json.loads((folder/"time.json").read_text(encoding="utf-8")))
    if (folder/"quantlib.json").exists():
        check(json.loads((folder/"quantlib.json").read_text(encoding="utf-8")), data)


def seconds(data):
    """CPU seconds per path are totals over the repeats; the time to an error is set-up + variance / error^2 * seconds per path."""
    print(f"\n30 assets, volatility 20%, strike 100: CPU seconds to a standard error, {data['paths']} paths x repeats\n")
    print("| correlation | method | CPU us per path | wall us per path, median (quartiles) | set-up ms | rms error / mean standard error | variance per path | "+" | ".join(f"{t:g}" for t in TARGETS)+" |\n|---:|---|"+"---:|"*(5+len(TARGETS)))
    for rho in sorted({r["rho"] for r in data["runs"]}):
        for m in METHODS:
            runs = [r for r in data["runs"] if r["rho"] == rho and r["method"] == m]
            get = lambda key: np.array([r[key] for r in runs])
            setup, wall = np.median(get("setup")), (get("wall")-get("setup"))/data["paths"]
            # CPU time has a resolution of 1/64 s, so it is used through its total only.
            cpu = (get("cpu").sum()-get("setup").sum())/len(runs)/data["paths"]
            variance = np.mean(get("standard_error")**2)*data["paths"]
            rms = math.sqrt(np.mean((get("estimate")-data["prices"][str(rho)])**2)/np.mean(get("standard_error")**2))
            low, mid, high = np.quantile(wall, (.25, .5, .75))*1e6
            # At least 1024 paths, so that the standard error itself means something.
            cells = [setup+cpu*max(1024, variance/t**2) for t in TARGETS]
            print(f"| {rho} | {m} | {cpu*1e6:.3g} | {mid:.3g} ({low:.3g} to {high:.3g}) | {setup*1e3:.2g} | {rms:.2f} | {variance:.3g} | "+" | ".join(f"{c:.2g}" for c in cells)+" |")


def check(data, study):
    """The engine picks its grid from the setting in whole steps, so the change between settings does not bound its error."""
    print("\nQuantLib, Choi's engine at its finest setting\n\n| family | prices | largest distance from the deterministic reference | largest distance from smooth | largest standard error of smooth |\n|---|"+"---:|"*4)
    for f in dict.fromkeys(r["family"] for r in data["rows"]):
        rows = [r for r in data["rows"] if r["family"] == f]
        own = {(json.dumps(r["parameters"]), r["strike"]): r for r in study[f]}
        same = [own[json.dumps(r["parameters"]), r["strike"]] for r in rows]
        exact = [abs(r["prices"][-1]-r["reference"]) for r in rows if r["reference"] is not None]
        print(f"| {f} | {len(rows)} | {f'{max(exact):.1e}' if exact else 'none'} | {max(abs(m['estimate'][3]-r['prices'][-1]) for m, r in zip(same, rows)):.1e} | "
              f"{max(m['standard_error'][3] for m in same):.1e} |")


def figure(folder, data):
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), sharex=True)
    titles = ("geometric control: power 2", "split: power 3", "split, smoothed: power 4")
    line = np.geomspace(.4, 1500, 50)
    for i, (title, power) in enumerate(zip(titles, (2, 3, 4))):
        top, bottom = axes[:, i]
        for n in (2, 5, 30):
            level = constants(0., 1e-3, 2/(n-1))[i]
            top.loglog(line, level*line**power, color="#b5b5b5", lw=1, zorder=1)
            if i == 2:
                top.annotate(f"{n} assets", (line[-1], level*line[-1]**power), xytext=(3, 0), textcoords="offset points", va="center",
                             fontsize=7.5, color="#666666")
        bottom.loglog(line, line**power, color="#b5b5b5", lw=1, zorder=1)
        for f, (kind, marker) in KINDS.items():
            style = dict(color=COLOURS[kind], ls="", marker=marker, ms=6, markeredgecolor="white", markeredgewidth=.8, zorder=2 if kind == "basket" else 3)
            rows = [r for r in data[f] if r["gains"][i] and r["gain_errors"][i] and r["gain_errors"][i] < .3*r["gains"][i]]
            at = [r for r in rows if r["strike"] == 100]
            top.loglog([r["ratio_at_strike"] for r in at], [r["gains"][i] for r in at], **style)
            bottom.loglog([r["ratio_at_strike"] for r in rows], [r["gains"][i]/constants(r["d"], r["sd"], r["cv2"])[i] for r in rows], **style)
        top.set_title(title, loc="left", fontsize=9.5, color="#191919")
        bottom.set_xlabel("R at the strike")
        for axis in (top, bottom):
            axis.minorticks_off()
            axis.set_xlim(.35, 9000)
    axes[0, 0].set_ylabel("gain over plain Monte Carlo, strike 100")
    axes[1, 0].set_ylabel("gain / constant(d, s, c²), all strikes")
    handles = [Line2D([], [], color=COLOURS[k], marker=m, ls="", ms=6, label=NAMES[f]) for f, (k, m) in KINDS.items()]
    figure.legend(handles=handles, loc="lower center", ncols=5, frameon=False, labelcolor="#666666")
    figure.tight_layout(rect=(0, .08, 1, 1))
    figure.savefig(folder/"law.svg", metadata={"Date": None})
    figure.savefig(folder/"law.png", dpi=110) if folder.name == "draft" else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("quantlib",))
    parser.add_argument("--output", type=Path, required=True)
    quantlib(parser.parse_args().output)
