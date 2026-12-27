"""Draw settled P&L from the frozen trade table, without opening the market data."""
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np


def render(folder):
    stats = json.loads((folder / "test.json").read_text())["results"]["trail_daily"]
    with (folder / "test-trades.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "trail" and r["hedge"] == "daily"]
    first = date.fromisoformat(rows[0]["entry"]) + timedelta(days=21)
    cash = np.array([[float(r["net"]), float(r["premium"])] for r in rows])
    net, premium = np.cumsum(cash.reshape(-1, 2, 2).sum(axis=1), axis=0).T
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
    label(36, 81, f"Break-even was {stats['be']:.1f}% above the model price", 34, ink, 700)
    label(36, 113, f"95% block interval   {lo:.1f}% to {hi:.1f}%     ·     Cumulative P&amp;L after costs, USDT", 19)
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
        points = "".join(f" h8 V{y(v):.2f}" for v in line)
        svg.append(f'<path d="M84 321{points}" fill="none" stroke="{color}" stroke-width="3.2" '
                   'stroke-linejoin="round"/>')
        end = y(line[-1])
        svg.append(f'<circle cx="852" cy="{end:.2f}" r="5" fill="{color}"/>')
        label(871, end - 5, f"{m}% markup", 17, color, 700)
        label(871, end + 20, f"{line[-1]:+.2f}".replace("-", "−"), 20, color, 700)
    label(36, 552, "Two 100 USDT puts per week, booked at expiry. Shading marks the four expiries exposed to 10 Oct 2025.", 16)
    label(36, 577, "Derived from Binance Vision   ·   CC BY-NC-SA 4.0   ·   Hypothetical sales at trailing-volatility quotes", 15, muted)
    (folder / "settled.svg").write_text("\n".join(svg + ["</g></svg>", ""]), encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
