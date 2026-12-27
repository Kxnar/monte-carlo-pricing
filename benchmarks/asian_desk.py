"""Short four-fixing arithmetic puts. All amounts per 100 USDT strike."""
from dataclasses import dataclass
from math import sqrt

import numpy as np

from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM

DAYS = 28
STEPS = 4 * DAYS
FEE, SPREAD = .001, .0002
COLLATERAL, BORROW = .05, .03
RULES = ("none", "daily", "band")
PARTS = ("variance", "remainder", "jump", "timing", "fee", "spread", "funding", "borrow")


def mark(spot, sigma, step, fixed_sum):
    """After any fixing at this step. Delta and gamma hold fixed_sum constant."""
    left = 4 - step // 28
    budget = 400 - fixed_sum
    if not left:
        return max(budget / 4, 0.), 0., 0.
    if budget <= 0:
        return 0., 0., 0.
    times = tuple((28 * i - step) / 1460 for i in range(5 - left, 5))
    contract = AsianPut(budget / left, times, times[-1])
    ref = asian_put_reference(GBM(spot, rate=0, volatility=sigma), contract,
                              points_per_sd=1.5, width=7)
    return tuple(x * left / 4 for x in (ref.price, ref.delta, ref.gamma))


def path_marks(path, sigma):
    # Six-hourly observations. Never use the entry price as a fixing.
    fixed, marks = 0., []
    for step, spot in enumerate(path):
        if step and step % 28 == 0:
            fixed += spot
        marks.append(mark(spot, sigma, step, fixed))
    return np.array(marks).T


def forecast(history):
    """Hourly opens ending at the entry print."""
    if len(history) < 721:
        raise ValueError("Need 30 complete returns")
    return np.std(np.diff(np.log(history[-721::24])), ddof=1) * sqrt(365)


def positions(delta, rule):
    if rule == "none":
        return np.zeros_like(delta)
    if rule == "daily":
        return delta.copy()
    if rule != "band":
        raise ValueError(rule)
    held = 0.
    units = []
    for target in delta:
        if abs(target - held) > sqrt(2 * (FEE + SPREAD)):
            held = target
        units.append(held)
    return np.array(units)


def attribution(path, sigma, value, delta, gamma):
    move = np.diff(path)
    gain = delta[:-1] * move
    error = gain - np.diff(value)
    large = abs(np.diff(np.log(path))) > 3 * sigma / sqrt(1460)
    variance = .5 * gamma[:-1] * ((path[:-1] * sigma)**2 / 1460 - move**2)
    return dict(variance=variance[~large].sum(), remainder=(error - variance)[~large].sum(),
                jump=error[large].sum(), jump_steps=int(large.sum())), gain.sum()


@dataclass
class Trade:
    row: dict
    units: np.ndarray
    # Marks at 00:00 before today's fill. Last observation is cash at final exit +1h.
    equity: np.ndarray
    exposure: np.ndarray


def pnl(premium, payoff, units, fills, charges):
    """Single trade or columns of independent paths. Final liquidation is implicit."""
    gain = np.sum(units * np.diff(fills, axis=0), axis=0)
    return gain, premium - payoff + gain - charges


def ledger(midnight, fills, value, units, benchmark, parts):
    """Self-financing gains and an independent cash/inventory reconstruction."""
    premium, payoff = value[0], value[-1]
    orders = np.diff(units, prepend=0., append=0.)
    turnover = abs(orders) * fills
    borrowed = -units * fills[:-1] * BORROW / 365
    funding = 100 * COLLATERAL / 365
    costs = turnover * (FEE + SPREAD)
    gain, net = pnl(premium, payoff, units, fills, costs.sum() + borrowed.sum() + DAYS * funding)
    row = dict(premium=premium, payoff=payoff, gain=gain, orders=np.count_nonzero(orders),
               turnover=turnover.sum(), **parts, timing=gain - benchmark, fee=-FEE * turnover.sum(),
               spread=-SPREAD * turnover.sum(), funding=-DAYS * funding, borrow=-borrowed.sum(),
               net=net, net10=net + .10 * premium)

    # Post borrow in full at the day's fill. Collateral accrues to next midnight.
    cash = premium - np.cumsum(orders * fills + costs + np.r_[borrowed + funding, 0.])
    marks = cash[:-1] + units * midnight[1:] - value[1:]
    equity = np.r_[0., marks, cash[-1] - payoff]
    if max(abs(equity[-1] - net), abs(sum(row[k] for k in PARTS) - net)) > 1e-9:
        raise ArithmeticError("Ledger did not reconcile")
    return Trade(row, units, equity, -units * fills[:-1])


def evaluate(opens, sigma):
    """Input runs from 00:00 entry to 01:00 on expiry day inclusive."""
    if len(opens) != 24 * DAYS + 2 or not 0 < sigma < np.inf:
        raise ValueError("Invalid path length or volatility")
    prices = opens * (100 / opens[0])
    path, fills = prices[::6], prices[1::24]
    value, delta, gamma = path_marks(path, sigma)
    parts, benchmark = attribution(path, sigma, value, delta, gamma)
    return {rule: ledger(path[::4], fills, value[::4], positions(delta[:-1:4], rule), benchmark, parts)
            for rule in RULES}


def simulation(n=32768, seed=314159):
    """Matched GBM check. Interpolate homogeneous deltas only for this large path panel."""
    sigma = .60
    rng = np.random.default_rng(seed)
    sd = sigma / sqrt(1460)
    path = np.empty((STEPS + 1, n))
    path[0] = 100.
    fixed = np.zeros(n)
    premium = mark(100, sigma, 0, 0)[0]
    deltas = np.empty((STEPS, n))
    for step in range(STEPS):
        if step and step % 28 == 0:
            fixed += path[step]
        scale = (400 - fixed) / (4 - step // 28)
        grid = np.exp(np.linspace(-8, 8, 101) * sd * sqrt(STEPS - step))
        table = [mark(100 * x, sigma, step, 100 * (step // 28))[1] for x in grid]
        ratio = np.divide(path[step], scale, out=np.full(n, np.inf), where=scale > 0)
        deltas[step] = np.interp(ratio, grid, table, right=0.)
        path[step + 1] = path[step] * np.exp(sd * rng.standard_normal(n) - .5 * sd**2)
    payoff = np.maximum(100 - path[28::28].mean(axis=0), 0)
    stats = {}
    for stride in (28, 4, 1):
        _, net = pnl(premium, payoff, deltas[::stride], path[::stride], 0.)
        stats[stride] = dict(mean=net.mean(), sd=net.std(ddof=1), se=net.std(ddof=1) / sqrt(n))
    return stats
