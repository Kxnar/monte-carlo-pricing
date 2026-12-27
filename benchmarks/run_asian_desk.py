"""Run one frozen period offline, preserving both the trades and book-level risk."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from asian_data import DAY, MARKETS, PERIODS, ROOT, START, inputs, mondays
from asian_desk import DAYS, PARTS, evaluate, forecast


def market(args):
    cache, period, asset = args
    prices, index = inputs(cache, period, asset)
    trades = []
    for entry in mondays(period):
        t = (entry - START).days * 24
        for model, sigma in (("trail", forecast(prices[:t+1])), ("bvol", index.get(entry))):
            if sigma is None:
                continue
            for rule, trade in evaluate(prices[t:t+24*DAYS+2], sigma).items():
                trade.row = dict(entry=str(entry), market=asset, model=model, hedge=rule, **trade.row)
                trades.append(trade)
    return trades


def blocks(n, length, draws=10000):
    """One row of calendar indices per draw. Keep both coins and every variant together."""
    rng = np.random.default_rng(271828)
    starts = rng.integers(n, size=(draws, (n + length - 1) // length))
    return ((starts[:, :, None] + np.arange(length)) % n).reshape(draws, -1)[:, :n]


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def book(trades, calendar):
    # Each change posts once, so matured trades stay in cumulative P&L.
    n = 7 * len(calendar) + DAYS + 2
    changes, premium, collateral, exposure = np.zeros((4, n))
    for t in trades:
        i = calendar[t.row["entry"]] * 7
        changes[i+1:i+DAYS+2] += np.diff(t.equity)
        premium[i] += t.row["premium"]
        collateral[i:i+DAYS] += 100
        exposure[i:i+DAYS] += t.exposure
    risk = dict(collateral=collateral.max(), short=exposure.max())
    for markup in (0, 10):
        equity = np.r_[0., np.cumsum(changes + markup / 100 * premium)]
        if not np.isclose(equity[-1], sum(t.row["net"] + markup / 100 * t.row["premium"] for t in trades)):
            raise ArithmeticError("Book mismatch")
        risk[f"drawdown{markup}"] = (np.maximum.accumulate(equity) - equity).max()
    return risk


def weekly(trades, calendar):
    data = np.zeros((len(calendar), 3))
    for t in trades:
        r = t.row
        data[calendar[r["entry"]]] += (1, r["premium"], r["net"])
    return data


def summary(trades, calendar, draws):
    rows = [t.row for t in trades]
    _, premium, net = weekly(trades, calendar).T
    actual = np.array([r["net"] for r in rows])
    costs = sum(r[k] for k in PARTS[-4:] for r in rows)
    return dict(n=len(rows), premium=premium.sum(), net=net.sum(),
                be=-100 * net.sum() / premium.sum(),
                ci={k: interval(-100 * net[b].sum(axis=1) / premium[b].sum(axis=1))
                    for k, b in draws.items()},
                doubled_be=-100 * (net.sum() + costs) / premium.sum(),
                mean_orders=np.mean([r["orders"] for r in rows]), sd=actual.std(ddof=1),
                worst=min(rows, key=lambda r: r["net"]), **book(trades, calendar),
                totals={k: sum(r[k] for r in rows)
                        for k in (*PARTS, "payoff", "gain", "turnover", "jump_steps")})


def comparison(a, b, calendar, draw):
    """A minus B on the same available market-weeks, in USDT per contract."""
    keys = {(t.row["entry"], t.row["market"]) for t in a}
    paired = [t for t in b if (t.row["entry"], t.row["market"]) in keys]
    na, pa, xa = weekly(a, calendar).T
    nb, pb, xb = weekly(paired, calendar).T
    if not np.array_equal(na, nb):
        raise ValueError("Mismatched panel")
    diff = xa - xb
    fixed_quote = diff - (pa - pb)
    return dict(n=len(a), net=diff.sum() / len(a), quote=(pa - pb).sum() / len(a),
                fixed_quote=fixed_quote.sum() / len(a),
                fixed_ci=interval(fixed_quote[draw].sum(axis=1) / na[draw].sum(axis=1)),
                ci=interval(diff[draw].sum(axis=1) / na[draw].sum(axis=1)),
                base_be=-100 * xb.sum() / pb.sum())


def report(trades, period):
    dates = mondays(period)
    calendar = {str(d): i for i, d in enumerate(dates)}
    draws = {k: blocks(len(dates), k) for k in (8, 13, 26)}
    groups = defaultdict(list)
    for t in trades:
        groups[t.row["model"] + "_" + t.row["hedge"]].append(t)
    results = {k: summary(v, calendar, draws) for k, v in groups.items()}
    compare = {k: comparison(v, groups["trail_" + k.split("_")[1] if k.startswith("bvol")
                                       else "trail_daily"], calendar, draws[13])
               for k, v in groups.items() if k != "trail_daily"}
    present = {(t.row["entry"], t.row["market"]) for t in groups["bvol_daily"]}
    missing = [(d, a) for d in calendar for a in MARKETS if (d, a) not in present]
    return dict(period=period, weeks=len(dates), missing_bvol=missing, results=results, paired=compare,
                bootstrap=dict(seed=271828, samples=10000), python=sys.version.split()[0],
                numpy=np.__version__, sha256={p.name: sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__), Path(__file__).with_name("asian_desk.py"),
                              Path(__file__).with_name("asian_data.py"), ROOT / "archives.csv",
                              ROOT / "PLAN.md", ROOT.parents[1] / "mcpricing/convolution.py",
                              ROOT.parents[1] / "mcpricing/gbm.py"]})


def run(cache, period, output):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f"{period}{ext}").exists() for ext in ("-trades.csv", ".json")):
        raise FileExistsError("Choose a fresh output directory")
    with ThreadPoolExecutor(max_workers=2) as pool:
        trades = sum(pool.map(market, [(cache, period, a) for a in MARKETS]), [])
    trades.sort(key=lambda t: (t.row["entry"], t.row["market"]))
    results = report(trades, period)
    with (output / f"{period}-trades.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=trades[0].row, lineterminator="\n")
        writer.writeheader()
        for trade in trades:
            writer.writerow({k: f"{x:.10f}" if isinstance(x, float) else x for k, x in trade.row.items()})
    (output / f"{period}.json").write_text(json.dumps(results, indent=2, default=int, allow_nan=False) + "\n")
    print(period, results["results"]["trail_daily"]["be"], results["results"]["trail_daily"]["ci"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.period, args.output)
