"""Audit local ledgers and export only aggregate statistics and a trailing-only figure."""
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np


def audit(folder, period):
    """Recheck the original cash identities and interval from the rounded local CSV."""
    report = json.loads((folder / f"{period}.json").read_text())
    with (folder / f"{period}-trades.csv").open() as f:
        rows = list(csv.DictReader(f))
    primary = {}
    for r in rows:
        parts = sum(float(r[k]) for k in ("variance", "jump", "remainder", "timing",
                                         "fee", "spread", "funding", "borrow"))
        net, price = float(r["net"]), float(r["premium"])
        if not (abs(net - parts) < 1e-9 and abs(net + .1 * price - float(r["net10"])) < 1e-9):
            raise ValueError("Cash reconciliation failed")
        if (r["model"], r["hedge"]) == ("trail", "daily"):
            key = r["entry"], r["market"]
            if key in primary:
                raise ValueError("Duplicate trade")
            primary[key] = (net, price)
    n = {"dev": 65, "test": 96}[period]
    start = {"dev": date(2023, 9, 4), "test": date(2025, 1, 6)}[period]
    cash = np.array([[primary[str(start + timedelta(weeks=i)), asset] for asset in ("BTC", "ETH")]
                     for i in range(n)]).sum(axis=1)
    starts = np.random.default_rng(271828).integers(n, size=(10000, (n + 12) // 13))
    totals = sum(cash[(starts[:, i // 13] + i % 13) % n] for i in range(n))
    ci = np.percentile(-100 * totals[:, 0] / totals[:, 1], [2.5, 97.5])
    stats = report["results"]["trail_daily"]
    np.testing.assert_allclose(ci, stats["ci"]["13"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(cash.sum(axis=0), [stats["net"], stats["premium"]], rtol=0, atol=1e-7)
    return report["results"], cash


def export(folder):
    # Never serialize a complete report. It also contains individual worst trades.
    output = []
    for period in ("dev", "test"):
        results, weekly = audit(folder, period)
        for model in ("trail", "bvol"):
            for hedge in ("none", "daily", "band"):
                r = results[f"{model}_{hedge}"]
                if r["n"] < 100:
                    raise ValueError("Expected full two-market books")
                numbers = (r["be"], *r["ci"]["13"], r["net"], r["net"] + .1 * r["premium"],
                           r["drawdown10"], r["sd"], r["mean_orders"], r["doubled_be"])
                output.append([period, model, hedge, int(r["n"]), *(f"{float(x):.2f}" for x in numbers)])
        if period == "test":
            render(folder, results["trail_daily"], weekly)
    with (folder / "books.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["period", "model", "hedge", "contracts", "break_even_pct", "lo95_pct",
                         "hi95_pct", "net0", "net10", "drawdown10", "sd", "orders_mean", "double_cost_pct"])
        writer.writerows(output)


def render(folder, stats, weekly):
    first = date(2025, 1, 27)  # One week before the first expiry.
    net, premium = np.cumsum(weekly.reshape(24, 4, 2).sum(axis=1), axis=0).T
    lo, hi = stats["ci"]["13"]
    ink, muted = "#15283c", "#485d72"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="590" viewBox="0 0 1060 590">',
           '<title>Settled P&amp;L at three hypothetical Asian put prices</title>',
           '<rect width="1060" height="590" rx="12" fill="#f9faf8"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=16, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    def x(day):
        return 84 + (day - first).days / 7 * 8

    def y(amount):
        return 321 - 1.58 * amount

    label(36, 38, "BTC + ETH     /     DAILY HEDGES     /     TEST PERIOD", 15, muted, 700)
    label(36, 81, "Inconclusive at a 10% markup", 34, ink, 700)
    label(36, 113, f"Break-even {stats['be']:.1f}%   ·   95% interval {lo:.1f}% to {hi:.1f}%   ·   Cumulative P&amp;L after costs, USDT", 19)
    left = x(date(2025, 10, 10))
    svg.append(f'<rect x="{left:.1f}" y="173" width="33" height="315" fill="#f3e3cc"/>')
    label(left + 16, 161, "October sell-off", 15, "#794719", 700, "middle")
    for tick in range(-100, 101, 50):
        color = "#83919e" if not tick else "#d8e0e4"
        svg.append(f'<path d="M84 {y(tick)}H852" stroke="{color}" stroke-width="1.5"/>')
        label(70, y(tick) + 6, str(tick).replace("-", "−"), 16, muted, anchor="end")
    for day, text in (("2025-02-03", "Feb 2025"), ("2025-07-01", "Jul"), ("2026-01-01", "Jan 2026"),
                      ("2026-07-01", "Jul"), ("2026-11-30", "Nov")):
        label(x(date.fromisoformat(day)), 517, text, 16, muted, anchor="middle")
    for m, color in ((25, "#00746a"), (10, "#294bb3"), (0, "#a33d27")):
        line = net + m / 100 * premium
        points = "".join(f" h32 V{y(v):.2f}" for v in line)
        svg.append(f'<path d="M84 321{points}" fill="none" stroke="{color}" stroke-width="3.2" '
                   'stroke-linejoin="round"/>')
        end = y(line[-1])
        svg.append(f'<circle cx="852" cy="{end:.2f}" r="5" fill="{color}"/>')
        label(871, end - 5, f"{m}% markup", 17, color, 700)
        label(871, end + 20, f"{line[-1]:+.2f}".replace("-", "−"), 20, color, 700)
    label(36, 552, "Each step groups eight puts over four expiries. Shading marks expiries exposed to the 10 Oct 2025 sell-off.", 16)
    label(36, 577, "Derived from Binance Vision   ·   CC BY-NC-SA 4.0   ·   Hypothetical sales at trailing-volatility quotes", 15, muted)
    (folder / "settled.svg").write_text("\n".join(svg + ["</g></svg>", ""]), encoding="utf-8")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
