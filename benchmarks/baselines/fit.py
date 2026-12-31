"""Binary-only SVD and multi-start bounded least squares, independent per pair and T."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from benchmarks.common import CONFIG, RESULTS, TEMP, grid, labels, systems

OUT = RESULTS / "fits"
ALPHA = CONFIG["alpha"]
STARTS = [(0, 0), (2, -2), (-2, 2), (2, 2), (-2, -2)]


def nrtl_binary(tau, x):
    a, b = tau
    ga, gb = np.exp(-ALPHA * tau)
    u, v = x.T
    da, db = v + ga * u, u + gb * v
    return np.column_stack(
        (
            v**2 * (b * (gb / db) ** 2 + a * ga / da**2),
            u**2 * (a * (ga / da) ** 2 + b * gb / db**2),
        )
    )


def fit_pair(target):
    x = grid(2)[1]

    def residual(tau):
        return (nrtl_binary(tau, x) - target).ravel()

    best = None
    logs = {}
    for j, start in enumerate(STARTS):
        res = least_squares(residual, start, bounds=(-20, 20), max_nfev=2000)
        logs.update({f"status{j}": res.status, f"nfev{j}": res.nfev, f"cost{j}": res.cost})
        if res.success and (best is None or best.cost > res.cost):
            best = res
            logs["selected"] = j
    if best is None:
        return dict(
            success=False,
            tau12=np.nan,
            tau21=np.nan,
            reason="no_converged_start",
            **logs,
        )
    return dict(
        success=True,
        tau12=best.x[0],
        tau21=best.x[1],
        bound=np.any(abs(best.x) > 19.99999),
        mae=abs(best.fun).mean(),
        reason="",
        **logs,
    )


def rk_basis(x, degree):
    u, v = x.T
    z = u - v
    terms = []
    for k in range(degree + 1):
        f = u * v * z**k
        deriv = (v - u) * z**k + (2 * u * v * k * z ** (k - 1) if k else 0.0)
        terms.append(np.column_stack([f + v * deriv, f - u * deriv]))
    return np.stack(terms, axis=-1)


def rk_fit(ell, degree, base):
    design = rk_basis(grid(2)[1], degree)

    def solve(mask):
        a = design[mask].reshape(-1, degree + 1)
        b = ell[:, mask].reshape(len(ell), -1)
        coef, _, rank, s = np.linalg.lstsq(a, b.T, rcond=None)
        err = np.abs(np.einsum("ckp,ps->sck", design, coef) - ell)
        return coef.T, rank, s[0] / s[-1], err

    _, _, _, hidden = solve(base)
    coef, rank, cond, err = solve(np.ones_like(base))
    assert rank == degree + 1
    frame = pd.DataFrame(coef, columns=[f"A{k}" for k in range(degree + 1)])
    frame["rank"], frame["condition"] = rank, cond
    frame["mae"], frame["hidden_mae"] = err.mean((1, 2)), hidden[:, ~base].mean((1, 2))
    return frame


def main():
    OUT.mkdir(exist_ok=True)
    sid, mol = systems(2)
    keys = pd.DataFrame(
        dict(
            system_id=np.repeat(sid, 5),
            first=np.repeat(mol[:, 0], 5),
            second=np.repeat(mol[:, 1], 5),
            temperature_id=np.tile(np.arange(5), len(sid)),
            T=np.tile(TEMP, len(sid)),
        )
    )
    ell = labels(2)[..., :2].reshape(-1, 39, 2)
    for degree in CONFIG["rk_orders"]:
        rk = rk_fit(ell, degree, grid(2)[2])
        pd.concat([keys, rk], axis=1).to_parquet(OUT / f"rk{degree}.parquet", index=False)
        print("RK", degree, rk.mae.mean(), rk.hidden_mae.mean())
    with ProcessPoolExecutor(max_workers=8) as pool:
        fits = []
        for rec in pool.map(fit_pair, ell, chunksize=16):
            fits.append(rec)
            if len(fits) % 1000 == 0:
                print("NRTL", len(fits))
    nrtl = pd.concat([keys, pd.DataFrame(fits)], axis=1)
    nrtl.to_parquet(OUT / "nrtl.parquet", index=False)
    nrtl.loc[~nrtl.success].to_csv(OUT / "failures.csv", index=False)
    print("NRTL", nrtl.success.mean(), nrtl.bound.mean(), nrtl.mae.mean())


if __name__ == "__main__":
    main()
