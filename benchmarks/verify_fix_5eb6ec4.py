"""Step 2 check of commit 5eb6ec4 (_variance_range, TOLERANCE refusal, predicted_gains guard)."""
import math
import numpy as np

from mcpricing.gbm import AsianPut, GBM
from mcpricing.heston import Heston
from mcpricing.heston_asian_reference import _variance_range, heston_asian_put_references
from mcpricing.scaling import predicted_gains
from benchmarks.verify_common import save_result


def main():
    m12 = tuple(k / 12.0 for k in range(1, 13))
    m24_2y = tuple(k / 12.0 for k in range(1, 25))
    daily5 = tuple(k / 252.0 for k in range(1, 6))
    daily252 = tuple(k / 252.0 for k in range(1, 253))
    cases = [
        ("feller-40-default", Heston(100, 0.03, 0.0, 0.04, 4.0, 0.04, 0.0894, -0.7), m12, {}),
        ("feller-100-default", Heston(100, 0.03, 0.0, 0.04, 5.0, 0.04, 0.06324555, -0.7), m12, {}),
        ("pos-rho-xi0.9-1y", Heston(100, 0.03, 0.0, 0.04, 1.0, 0.04, 0.9, 0.8), m12, {}),
        ("pos-rho-xi0.9-2y", Heston(100, 0.03, 0.0, 0.04, 1.0, 0.04, 0.9, 0.8), m24_2y, {}),
        ("pos-rho-xi1.5-1y", Heston(100, 0.03, 0.0, 0.04, 1.0, 0.04, 1.5, 0.8), m12, {}),
        ("pos-rho-xi1.5-1y-wide", Heston(100, 0.03, 0.0, 0.04, 1.0, 0.04, 1.5, 0.8), m12,
         dict(variance_max=100.0, variance_nodes=96, half_range=4.5)),
        ("v0-far-above-theta-0.5", Heston(100, 0.03, 0.0, 0.50, 2.0, 0.04, 0.3, -0.7), m12, {}),
        ("v0-far-above-theta-1.0", Heston(100, 0.03, 0.0, 1.00, 2.0, 0.04, 0.3, -0.7), m12, {}),
        ("v0-far-above-theta-1.0-wide", Heston(100, 0.03, 0.0, 1.00, 2.0, 0.04, 0.3, -0.7), m12,
         dict(half_range=5.0, variance_nodes=64)),
        ("daily-5-must-raise", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), daily5, {}),
        ("uneven-1d-1y-must-raise", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), (1.0 / 365.0, 1.0), {}),
        ("daily-252-must-raise", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), daily252,
         dict(frequency=400.0, variance_nodes=48)),
    ]
    rows = []
    for cid, mod, ft, kw in cases:
        rec = dict(id=cid, feller=mod.feller_ratio, rho=mod.rho, xi=mod.xi, kappa=mod.kappa,
                   v0=mod.v0, theta=mod.theta, kappa_tilted=mod.kappa - mod.rho * mod.xi,
                   default_vmax=_variance_range(mod), kw=kw)
        try:
            ref = heston_asian_put_references(mod, ft, [100.0], **kw)
            rec.update(status="OK", price=ref.prices[0], mass_error=ref.mass_error, forward_error=ref.forward_error)
        except Exception as exc:
            rec["status"] = f"RAISED: {type(exc).__name__}: {exc}"
        print(f"  {cid:28s}: {rec['status']}")
        rows.append(rec)

    ft_5y = tuple(5.0 * k / 12.0 for k in range(1, 13))
    pg_rows = []
    for sig in (0.05, 0.02, 0.01, 0.005):
        K = 100.0 * math.exp((0.20 - 0.5 * sig * sig) * float(np.mean(ft_5y)))
        try:
            g = predicted_gains(GBM(100.0, 0.20, 0.0, sig), AsianPut(K, ft_5y, 5.0))
            pg_rows.append(dict(sig=sig, status="OK", gains=str(g)))
        except Exception as exc:
            pg_rows.append(dict(sig=sig, status=f"RAISED: {type(exc).__name__}: {exc}"))
        print(f"  predicted_gains sig={sig:5.3f}: {pg_rows[-1]['status']}")

    save_result(
        "results/verify-references-v1/stage5_fix_check.json",
        "Step 2: sceptical check of commit 5eb6ec4",
        ["mcpricing/heston_asian_reference.py", "mcpricing/scaling.py", "benchmarks/verify_fix_5eb6ec4.py"],
        dict(heston_asian_reference=rows, predicted_gains_guard=pg_rows),
    )


if __name__ == "__main__":
    main()
