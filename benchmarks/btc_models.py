"""BTC study models. All vanilla prices are in forward units."""
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre

from benchmarks import btc_surface as v1
from mcpricing.heston import Heston, half_line, log_geometric_transform
from mcpricing.heston_paths import return_moments


def jump_exponent(z, rate, mean, sd):
    """Log moment per year of the compensated compound Poisson factor."""
    return rate*(np.expm1(z*mean+.5*(sd*z)**2)-z*np.expm1(mean+.5*sd**2))


class Bates(v1.Premium):
    def __init__(self, x, t):
        super().__init__(x, t)
        self.tail = {}

    def __call__(self, params):
        model = Heston(1, 0, 0, *params[:5])
        jumps = jump_exponent(self.z, *params[5:])
        out = np.exp(np.minimum(self.x, 0.))
        for term, i, kernel in self.parts:
            cf = log_geometric_transform(model, [term], self.z)*np.exp(term*jumps)
            out[i] -= (kernel @ cf).real
            # Slow decay is possible at low variance and high correlation.
            # Extend the v1 rule in panels narrow enough to resolve the wings.
            for start in range(1024, 16384, 1024):
                if abs(cf[-1]) < 1e-10:
                    break
                if (term, start) not in self.tail:
                    u, w = roots_legendre(32)
                    y = (start+np.arange(64, 1024, 128)[:, None]+64*u).ravel()
                    z = .5+1j*y
                    weights = np.tile(64*w, 8)/(math.pi*(.25+y*y))
                    self.tail[term, start] = z, np.exp(self.x[i, None]*(1-z))*weights
                z, matrix = self.tail[term, start]
                cf = log_geometric_transform(model, [term], z)*np.exp(term*jump_exponent(z, *params[5:]))
                out[i] -= (matrix @ cf).real
        return out


def fit_bates(x, t, band):
    engine = Bates(x, t)
    lo, mid, hi = band
    scale = np.maximum(.01, (hi-lo)/2)
    bounds = (v1.BOUNDS[0]+(0., -.35, .01), v1.BOUNDS[1]+(25., .35, .45))
    fits = []
    for h, j in zip(v1.STARTS, [(1., -.1, .15), (6., 0., .08), (3., .08, .2)]):
        result = least_squares(lambda p: (engine.vols(p)-mid)/scale, h+j,
                               bounds=bounds, x_scale="jac", diff_step=1e-4, max_nfev=180)
        fits.append(dict(params=result.x.tolist(), loss=2*result.cost, status=result.status))
    return fits, np.array(min(fits, key=lambda f: f["loss"])["params"])


def quantlib_bates(x, t, params):
    """Independent QuantLib inversion on a one-year clock, as in v1."""
    import QuantLib as ql
    settings = ql.Settings.instance()
    old = settings.evaluationDate
    day = ql.Date(1, 1, 2023)
    try:
        settings.evaluationDate = day
        zero = ql.YieldTermStructureHandle(ql.FlatForward(day, 0., ql.Actual365Fixed()))
        spot = ql.QuoteHandle(ql.SimpleQuote(1.))
        out = np.empty_like(x)
        v, k, theta, xi, rho, rate, mean, sd = params
        for term in np.unique(t):
            process = ql.BatesProcess(zero, zero, spot, term*v, term*k, term*theta,
                                      term*xi, rho, term*rate, mean, sd)
            engine = ql.BatesEngine(ql.BatesModel(process), 1e-11, 100000)
            for i in np.flatnonzero(t == term):
                side = ql.Option.Put if x[i] < 0 else ql.Option.Call
                payoff = ql.PlainVanillaPayoff(side, math.exp(x[i]))
                option = ql.VanillaOption(payoff, ql.EuropeanExercise(day+365))
                option.setPricingEngine(engine)
                out[i] = option.NPV()
        return out
    finally:
        settings.evaluationDate = old


def geometric_put(params, times):
    """Spot and strike 100. Each jump affects all subsequent fixings."""
    model = Heston(100, 0, 0, *params[:5])
    gaps = np.diff(times, prepend=0.)
    weights = np.arange(len(times), 0, -1)/len(times)

    def integrand(u):
        z = .5+1j*u
        exponent = gaps @ jump_exponent(weights[:, None]*z, *params[5:])
        cf = log_geometric_transform(model, times, z)*np.exp(exponent)
        return np.array([cf/(math.pi*(.25+u*u))])

    capped, _, _ = half_line(integrand, 1e-11)
    return 100*(1-capped[0])


def asian(params, paths=65536, seed=2026):
    """Nested timesteps with exact variance transitions and geometric control."""
    times = np.arange(1, 5)*7/365
    steps = (64, 16, 4)
    rate, mean, sd = params[5:]
    model = Heston(100, 0, 0, *params[:5])
    rng = np.random.default_rng(seed)
    control = geometric_put(params, times)
    blocks = []
    for start in range(0, paths, 4096):
        n = min(4096, paths-start)
        log_s = np.zeros((len(steps), n))
        total, logs = np.zeros_like(log_s), np.zeros_like(log_s)
        for drift, vol in return_moments(model, times, steps, n, rng, "exact"):
            # Conditional on N, the sum of N Gaussian jumps is Gaussian.
            intensity = rate*7/365
            count = rng.poisson(intensity, n)
            drift += count*mean-intensity*np.expm1(mean+.5*sd**2)
            log_s += drift+np.sqrt(vol**2+count*sd**2)*rng.standard_normal(n)
            total += np.exp(log_s)
            logs += log_s
        a = 100*np.maximum(1-total/4, 0)
        g = 100*np.maximum(1-np.exp(logs/4), 0)
        blocks.append(a-g+control)
    values = np.hstack(blocks)
    return [dict(steps=k, price=row.mean(), se=row.std(ddof=1)/np.sqrt(paths))
            for k, row in zip(steps, values)]


def svi(x, term, p):
    """Raw SVI in scaled coordinates, parameterised by minimum volatility."""
    floor, b, rho, m, s = p
    z = x/np.sqrt(term)-m
    radius = np.hypot(z, s)
    w = term*(floor**2+b*(rho*z+radius-s*np.sqrt(1-rho**2)))
    first = np.sqrt(term)*b*(rho+z/radius)
    second = b*s*s/radius**3
    g = (1-x*first/(2*w))**2 - first**2*(1/w+.25)/4 + second/2
    return w, g


def fit_svi(x, t, band):
    """Fit short to long, penalising negative density and calendar crossings."""
    grid = np.linspace(-.35, .35, 141)
    previous = np.zeros_like(grid)
    slices = []
    for term in np.unique(t):
        mask = t == term
        lo, mid, hi = band[:, mask]
        scale = np.maximum(.01, (hi-lo)/2)

        def residual(p):
            w, g = svi(grid, term, p)
            vol = np.sqrt(svi(x[mask], term, p)[0]/term)
            # Weak shape regularisation keeps sparse wings from dominating.
            return np.r_[(vol-mid)/scale, p[1], p[2], p[3], p[4]-.25,
                         1e4*np.minimum(g-.002, 0), 1e5*np.minimum(w-previous-1e-6, 0)]

        fits = [least_squares(residual, [np.median(mid), b, 0, 0, s],
                              bounds=([.01, .0001, -.95, -1, .025], [3., 1., .95, 1, 2.]),
                              max_nfev=300, x_scale="jac") for b, s in ((.1, .1), (.4, .5))]
        best = min(fits, key=lambda r: r.cost)
        previous = svi(grid, term, best.x)[0]
        slices.append(best.x)
    return np.array(slices)


def interpolate(terms, values, t):
    """Interpolate rows in time, extending the end values flat."""
    right = np.searchsorted(terms, t).clip(0, len(terms)-1)
    left = (right-1).clip(0)
    dt = terms[right]-terms[left]
    alpha = np.clip((t-terms[left])/np.where(dt > 0, dt, 1.), 0, 1)
    i = np.arange(len(t))
    return (1-alpha)*values[left, i]+alpha*values[right, i]


def fit(x, t, band):
    """Return predictions for arbitrary target coordinates and solver records."""
    terms = np.unique(t)
    lo, mid, hi = band
    weight = 1/np.maximum(.01, (hi-lo)/2)
    flat = np.average(mid, weights=weight**2)
    z = x/np.sqrt(t)
    mat = np.column_stack((t[:, None] == terms, z, z*z))
    beta = np.linalg.lstsq(mat*weight[:, None], mid*weight, rcond=None)[0]
    smiles = fit_svi(x, t, band)
    h_fits, h = v1.calibrate(x, t, band)
    b_fits, b = fit_bates(x, t, band)

    def predict(k, tau):
        z = k/np.sqrt(tau)
        quad = np.interp(tau, terms, beta[:-2])+beta[-2]*z+beta[-1]*z*z
        linear = np.array([np.interp(k, x[t == u], mid[t == u]) for u in terms])
        variances = np.array([svi(k, u, p)[0] for u, p in zip(terms, smiles)])
        vol = np.sqrt(interpolate(terms, variances, tau)/np.clip(tau, terms[0], terms[-1]))
        return dict(flat=np.full_like(k, flat), quadratic=quad,
                    linear=interpolate(terms, linear, tau), svi=vol,
                    heston=v1.Premium(k, tau).vols(h), bates=Bates(k, tau).vols(b))

    return predict, dict(heston=h_fits, bates=b_fits), h, b
