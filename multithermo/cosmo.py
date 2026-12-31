"""COSMO-RS activities and molar Gibbs energies relative to pure liquids."""

from importlib.metadata import version
from math import exp, fsum, isfinite, log
from time import perf_counter

import numpy as np
from opencosmorspy.cosmors import COSMORS

from .grid import canonical

T = 298.15
PARAM = "default_orca"
ENGINE = version("opencosmorspy")


def sample_id(ids, weights):
    return "-".join(map(str, ids)) + ":" + "-".join(map(str, canonical(weights)))


def calculate(task):
    """Evaluate integer mole ratios for a single system at one temperature."""
    ids, paths, weights, *temperature = task
    temp = temperature[0] if temperature else T
    rt = 8.314462618 * temp
    start = perf_counter()
    model = COSMORS(PARAM)
    try:
        for path in paths:
            model.add_molecule([str(path)])
        load = perf_counter() - start
        for w in weights:
            model.add_job(np.array(w, dtype=float) / sum(w), temp, refst="pure_component")
        result = model.calculate()
        elapsed = perf_counter() - start
        rows = []
        for i, w in enumerate(weights):
            x = [v / sum(w) for v in w]
            lng = list(map(float, result["tot"]["lng"][i]))
            residual = list(map(float, result["enth"]["lng"][i]))
            comb = list(map(float, result["comb"]["lng"][i]))
            gamma = [exp(v) for v in lng]
            ge = fsum(a * b for a, b in zip(x, lng))
            mix = ge + fsum(a * log(a) for a in x if a)
            if not all(map(isfinite, lng + gamma + residual + comb + [ge, mix])) or min(gamma) <= 0:
                raise ValueError("Invalid thermodynamic result")
            rows.append(
                dict(
                    sample_id=sample_id(ids, w),
                    mole_fractions=x,
                    reduced_weights=w,
                    ln_gamma=lng,
                    gamma=gamma,
                    ln_gamma_residual=residual,
                    ln_gamma_combinatorial=comb,
                    activity=[a * b for a, b in zip(x, gamma)],
                    gE_RT=ge,
                    gE=rt * ge,
                    gmix_RT=mix,
                    gmix=rt * mix,
                )
            )
        return ids, rows, load, elapsed, None
    except Exception as error:
        return ids, [], None, perf_counter() - start, f"{type(error).__name__}: {error}"
