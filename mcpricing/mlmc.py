"""Multilevel Monte Carlo (Giles, 2008, 2015) with a separate pilot and a frozen plan.

Level l has a finer grid than level l - 1. With X_l the payoff on grid l,

    E[X_L] = E[X_0] + sum_{l=1..L} E[X_l - X_{l-1}],

and each term is estimated from its own independent samples. Inside one sample X_l
and X_{l-1} share their randomness, so the corrections have small variance and few
expensive samples are needed. The sum telescopes only if X_{l-1} has the same mean
as the coarse half of level l and as the fine half of level l - 1; ``consistency``
tests this.

A control needs no change to the argument. For Q_l = P_l - b (G_l - g), with the
SAME b and g on every level, the corrections are P_l - P_{l-1} - b (G_l - G_{l-1}):
g cancels, the sum still telescopes to E[Q_L], and any fixed b is valid. Its limit
is E[P] when g is the continuous-time mean of G. A b that changed with the level
would leave terms (b_l - b_{l-1}) (E[G_{l-1}] - g) behind.

Quantity estimated: E[X_L], for the finest level L of the plan. The estimate is
unbiased for that and biased by E[X_L] - E[X] for the limit. The pilot chooses L
and the sample sizes and is then discarded. Giles' adaptive algorithm reuses it,
which saves its cost but makes the sample sizes depend on the averaged values and
so adds a small bias. One observation is one coupled sample; the pilot's cost is
reported separately.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class LevelStatistics:
    """Pilot moments on one level. Arrays hold one entry per output of the sampler."""
    level: int
    samples: int
    cost: float                 # cost of one coupled sample, in the sampler's units
    mean: np.ndarray            # of the correction X_l - X_{l-1}; of X_0 on level 0
    variance: np.ndarray
    kurtosis: np.ndarray
    fine_mean: np.ndarray
    fine_variance: np.ndarray
    coarse_mean: np.ndarray     # zero on level 0
    coarse_variance: np.ndarray


@dataclass(frozen=True)
class Plan:
    finest: int
    samples: tuple              # per level; a single-level plan has zeros below the finest
    single_level: bool
    bias: float                 # pilot estimate of E[X] - E[X_L]
    bias_error: float           # its standard error, extrapolated part included
    predicted_cost: float
    met: bool                   # False: no pilot level had a small enough bias


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float       # sampling error only
    bias_bound: float           # |pilot bias| + 2 standard errors
    cost: float
    level_means: tuple
    level_variances: tuple

    @property
    def interval(self):
        """Estimate -/+ (1.96 standard errors + bias bound).

        About 95% or more, provided that the pilot bias is right: it assumes that
        beyond the last pilot level the corrections keep shrinking at the assumed
        rate. That cannot be proved from samples.
        """
        half = 1.96*self.standard_error+self.bias_bound
        return self.value-half, self.value+half


def level_statistics(sampler, level, cost, n_samples, rng, block=4096):
    """``sampler(level, n, rng)`` returns (fine, coarse), each (n,) or (n, outputs); coarse is 0 on level 0."""
    if n_samples < 2:
        raise ValueError("At least two samples are needed on every level.")
    powers = halves = None
    for start in range(0, n_samples, block):
        n = min(block, n_samples-start)
        fine, coarse = (np.asarray(x, dtype=float).reshape(n, -1) for x in sampler(level, n, rng))
        if powers is None:
            # Powers about the first block's mean: raw fourth powers would lose digits.
            centre, fine_centre, coarse_centre = (fine-coarse).mean(0), fine.mean(0), coarse.mean(0)
            powers, halves = np.zeros((4, fine.shape[1])), np.zeros((4, fine.shape[1]))
        d, f, c = fine-coarse-centre, fine-fine_centre, coarse-coarse_centre
        powers += [(d**p).sum(0) for p in (1, 2, 3, 4)]
        halves += [f.sum(0), (f*f).sum(0), c.sum(0), (c*c).sum(0)]
    m1, m2, m3, m4 = powers/n_samples
    f1, f2, c1, c2 = halves/n_samples
    second = m2-m1**2
    fourth = m4-4*m1*m3+6*m1**2*m2-3*m1**4
    unbias = n_samples/(n_samples-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kurtosis = np.where(second > 0, fourth/second**2, np.nan)
    return LevelStatistics(level, n_samples, float(cost), centre+m1, second*unbias, kurtosis,
                           fine_centre+f1, (f2-f1**2)*unbias, coarse_centre+c1, (c2-c1**2)*unbias)


def consistency(statistics):
    """z-scores of E[X_{l-1}] as the fine half of level l - 1 against the coarse half of level l."""
    return [(b.coarse_mean-a.fine_mean)/np.sqrt(b.coarse_variance/b.samples+a.fine_variance/a.samples)
            for a, b in zip(statistics, statistics[1:])]


def remaining_bias(statistics, output=0, alpha=1.0):
    """E[X] - E[X_L] for each L, with standard errors, from pilot corrections.

    The corrections above L are summed. What lies beyond the last pilot level M is
    extrapolated as mean_M / (2^alpha - 1), as if they shrank by 2^-alpha per level.
    """
    mean = np.array([s.mean[output] for s in statistics])
    variance = np.array([s.variance[output]/s.samples for s in statistics])
    weight = np.ones(len(statistics))
    weight[-1] += 1/(2**alpha-1)
    bias, error = np.zeros(len(mean)), np.zeros(len(mean))
    for L in range(len(mean)):
        # On the last level only the extrapolated part is left.
        w = weight[L+1:] if L+1 < len(mean) else weight[-1:]-1
        part = slice(L+1, None) if L+1 < len(mean) else slice(-1, None)
        bias[L] = w @ mean[part]
        error[L] = math.sqrt(w**2 @ variance[part])
    return bias, error


def make_plan(statistics, rmse, *, output=0, alpha=1.0, single_level=False, single_costs=None):
    """The cheapest plan whose pilot bias allows a root-mean-square error ``rmse``.

    A finest level L qualifies if |bias| + its standard error <= rmse / sqrt(2). The
    rest of rmse^2 is sampling variance. For multilevel the variance sum V_l / N_l is
    met at least cost sum N_l C_l by N_l proportional to sqrt(V_l / C_l). Single-level
    plans follow the same rule, with the variance of X_L and its cost alone.
    """
    if not math.isfinite(rmse) or rmse <= 0:
        raise ValueError("The target error must be positive and finite.")
    if single_level and single_costs is None:
        raise ValueError("A single-level plan needs the cost of the fine grid alone on each level.")
    bias, error = remaining_bias(statistics, output, alpha)
    bound = np.abs(bias)+error
    allowed = [L for L in range(len(statistics)) if bound[L] <= rmse/math.sqrt(2)]
    met = bool(allowed)
    plans = []
    for L in allowed or [len(statistics)-1]:
        budget = rmse**2-min(bound[L]**2, 0.5*rmse**2)
        if single_level:
            variances, costs = np.array([statistics[L].fine_variance[output]]), np.array([single_costs[L]])
        else:
            variances = np.array([s.variance[output] for s in statistics[:L+1]])
            costs = np.array([s.cost for s in statistics[:L+1]])
        scale = np.sqrt(variances*costs).sum()/budget
        counts = [max(2, math.ceil(scale*math.sqrt(v/c))) for v, c in zip(variances, costs)]
        cost = float(np.dot(counts, costs))
        samples = (0,)*L+tuple(counts) if single_level else tuple(counts)
        plans.append(Plan(L, samples, single_level, float(bias[L]), float(error[L]), cost, met))
    return min(plans, key=lambda p: p.predicted_cost)


def run_plan(sampler, plan, costs, rng, block=4096):
    """Evaluate a frozen plan on a stream that the pilot has not used.

    ``sampler`` has one output here. In a single-level plan only the fine value counts,
    so the sampler should then simulate the fine grid alone.
    """
    value = variance = cost = 0.0
    means, variances = [], []
    for level, n in enumerate(plan.samples):
        if not n:
            continue
        s = level_statistics(sampler, level, costs[level], n, rng, block)
        mean, spread = (s.fine_mean, s.fine_variance) if plan.single_level else (s.mean, s.variance)
        value += float(mean[0])
        variance += float(spread[0])/n
        cost += n*costs[level]
        means.append(float(mean[0]))
        variances.append(float(spread[0]))
    return Estimate(value, math.sqrt(variance), abs(plan.bias)+2*plan.bias_error, cost,
                    tuple(means), tuple(variances))


@dataclass(frozen=True)
class Rate:
    value: float
    error: float                # standard error; nan when unresolved
    levels: tuple               # the levels that entered the fit


def fit_rate(levels, values, errors, resolve=3.0):
    """Weighted fit of |values| ~ 2^(-rate * level).

    Levels whose value is within ``resolve`` standard errors of zero are left out: the
    log of noise is not data. Fewer than three levels left means "not resolved". The
    error is scaled up when the points scatter more than their own errors explain.
    """
    levels, values, errors = (np.asarray(x, dtype=float) for x in (levels, values, errors))
    keep = np.abs(values) > resolve*errors
    used = tuple(int(x) for x in levels[keep])
    if len(used) < 3:
        return Rate(math.nan, math.nan, used)
    x, y = levels[keep], np.log2(np.abs(values[keep]))
    w = (np.abs(values[keep])*math.log(2)/errors[keep])**2
    centre = np.average(x, weights=w)
    spread = np.sum(w*(x-centre)**2)
    slope = np.sum(w*(x-centre)*y)/spread
    residual = y-np.average(y, weights=w)-slope*(x-centre)
    scatter = max(1.0, float(np.sum(w*residual**2)/(len(x)-2)))
    return Rate(-float(slope), math.sqrt(scatter/spread), used)


def level_rates(statistics, output=0):
    """(alpha, beta): decay of |E[correction]| and of Var[correction], from level 1 up."""
    s = statistics[1:]
    levels = [x.level for x in s]
    alpha = fit_rate(levels, [x.mean[output] for x in s],
                     [math.sqrt(x.variance[output]/x.samples) for x in s])
    beta = fit_rate(levels, [x.variance[output] for x in s],
                    [x.variance[output]*math.sqrt(max(x.kurtosis[output]-1, 0)/x.samples) for x in s])
    return alpha, beta
