"""Reproduce the two Heston C diagnostics independently of the pricing kernels.

    python benchmarks/heston_diagnostics.py

The control and split share an arithmetic put. Subtracting their biases removes
that unknown mean. Compute the remaining geometric and known-part means by
Fourier inversion under the continuous law and the simulated monthly law.
For coverage, integrate the conditional payoff by normal CDF differences.
"""
import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
V0, KAPPA, THETA, XI, RHO = .04, .5, .04, 1., -.9  # case C, zero rates
DT = 1/12


def affine(z, b, dt, discrete):
    """Log transform of one return and terminal variance, affine in initial variance."""
    if discrete:
        # Gaussian return with trapezoidal area followed by the CIR transition MGF.
        g = RHO/XI*z
        area = .5*dt*(KAPPA*g + .5*((1-RHO**2)*z*z-z))
        decay = math.exp(-KAPPA*dt)
        x = b+g+area
        den = 1-x*(XI**2/(2*KAPPA))*(1-decay)
        return (-KAPPA*THETA*dt*g-(2*KAPPA*THETA/XI**2)*np.log(den),
                area-g+decay*x/den)
    a, d, c = XI**2/2, RHO*XI*z-KAPPA, .5*(z*z-z)
    s = np.sqrt(d*d-4*a*c)
    r = -np.expm1(-s*dt)/s
    den = 1-r*((s+d)/2+a*b)
    return -KAPPA*THETA/a*((s+d)*dt/2+np.log(den)), (b+r*((d-s)*b/2+c))/den


def means(strikes, *, discrete=False, steps=1):
    """Geometric put and known part, by midpoint inversion under cash and asset tilts."""
    step = .25
    u = np.r_[0., np.arange(step/2, 1200, step)]
    a = np.zeros((2, len(u)), complex)
    b = np.zeros_like(a)
    for j in range(12):
        w = (j+1)/12
        z = np.vstack([1j*u*w, (1+1j*u)*w, np.broadcast_to(1+1j*u*w, (j+1, len(u)))])
        a, b = np.vstack((a, a[0])), np.vstack((b, b[0]))
        for _ in range(steps):
            increment, b = affine(z, b, DT/steps, discrete)
            a += increment
    t = np.exp(a+V0*b)
    transforms = np.stack([t[0], t[1], t[2:].mean(axis=0)])
    k = np.asarray(strikes)[:, None]
    below = .5*transforms[:, 0].real-step/np.pi*(
        np.exp(-1j*np.log(k/100)*u[1:]) @ (transforms[:, 1:]/u[1:]).T).imag
    return k*below[:, :1]-100*below[:, 1:]


def pilot_slopes():
    """Use the original pilot streams and only the single control."""
    from frontier import Problem, PILOT_BLOCKS, stable_seed
    record = json.loads((RESULTS / "frontier-v1/frontier-C-100.json").read_text(encoding="utf-8"))
    problem = Problem("C", (100.,))
    for method, n, run, *_ in record["rows"]:
        if method == "geometric":
            seed = stable_seed(record["root_seed"], "C-100", method, n, run, "pilot")
            a, g = problem.pilot_averages(np.random.default_rng(seed), PILOT_BLOCKS)
            y, x = np.maximum(100-a, 0), np.maximum(100-g, 0)
            x -= x.mean()
            yield (x @ (y-y.mean()))/(x @ x)


def draw(rng, n):
    """Monthly variance endpoints and conditional log prices, relative to spot."""
    decay = math.exp(-KAPPA*DT)
    scale = XI**2/(4*KAPPA)*(1-decay)
    v = np.full(n, V0)
    mu, sd = np.empty((12, n)), np.empty((12, n))
    for j in range(12):
        start = v
        v = scale*rng.noncentral_chisquare(4*KAPPA*THETA/XI**2, decay/scale*v)
        area = (start+v)*(.5*DT)
        mu[j] = RHO/XI*(v-start-KAPPA*THETA*DT+KAPPA*area)-area/2
        sd[j] = np.sqrt((1-RHO**2)*area)
    np.cumsum(mu, axis=0, out=mu)
    return np.cumsum(rng.standard_normal(sd.shape)*sd, axis=0)+mu, mu, sd


def smooth(k, x, mu, sd):
    """Locate A=K and integrate up to G=K, independently of six-node quadrature."""
    from scipy.special import ndtr
    m = len(x)
    cov = np.cumsum(sd**2*(np.arange(m, 0, -1)/m)[:, None], axis=0)
    s = np.sqrt(cov.mean(axis=0))
    slope = cov/s
    intercept = x-slope*((x-mu).mean(axis=0)/s)
    top = (np.log(k/100)-mu.mean(axis=0))/s
    lo = top.copy()
    for _ in range(20):
        stocks = np.exp(intercept+slope*lo)
        delta = (stocks.sum(axis=0)-m*k/100)/(stocks*slope).sum(axis=0)
        lo -= delta
        if abs(delta).max() < 1e-10:
            break
    else:
        raise ArithmeticError("Arithmetic crossing did not converge")
    asset = np.exp(intercept+.5*slope**2)*(ndtr(top-slope)-ndtr(lo-slope))
    return 100*asset.mean(axis=0)-k*(ndtr(top)-ndtr(lo))


def coverage(repeats=2048):
    reference = json.loads((RESULTS / "heston-reference-v1/case-C.json").read_text(encoding="utf-8"))
    truth = reference["prices"][0]  # strike 80
    known = means([80])[0, 1]
    hits = {256: 0, 4096: 0}
    for seed in np.random.SeedSequence([127431, 0]).spawn(repeats):
        values = known + smooth(80, *draw(np.random.default_rng(seed), 4096))
        for n in hits:
            sample = values[:n]
            hits[n] += int(abs(sample.mean()-truth) <= 1.96*sample.std(ddof=1)/math.sqrt(n))
    return hits


if __name__ == "__main__":
    slopes = np.array(list(pilot_slopes()))
    geometric, known = (means([100], discrete=True)-means([100]))[0]
    difference = known-slopes*geometric
    print("Control minus split bias across", len(slopes), "pilots")
    rms = np.sqrt(np.mean(difference**2))
    print("min, max, RMS", difference.min(), difference.max(), rms)
    if len(slopes) != 128 or not np.all(difference < -1e-4) or abs(rms-0.000759) > 5e-7:
        raise AssertionError("Monthly control bias no longer reproduces the reported result")
    counts = coverage()
    for n, count in counts.items():
        print(f"K=80, {n} paths: {count}/2048 ({count/2048:.1%})")
    if counts != {256: 1544, 4096: 1875}:
        raise AssertionError(f"Independent interval coverage changed: {counts}")
