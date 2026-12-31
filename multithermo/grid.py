"""Composition grids and exact projections onto nonempty component subsets."""

from fractions import Fraction
from itertools import combinations
from math import gcd
from operator import index

# The order follows temperature_id in the data tables.
TEMPS = (298.15, 278.15, 318.15, 338.15, 358.15)


def canonical(weights):
    """Reduce integer mole amounts to their lowest ratio."""
    weights = tuple(map(index, weights))
    if not weights or min(weights) < 0 or sum(weights) == 0:
        raise ValueError("Amounts must be nonnegative with a positive sum.")
    divisor = gcd(*weights)
    return tuple(w // divisor for w in weights)


def simplex(n, total):
    """All strictly positive integer compositions of total into n parts."""
    return [
        tuple(b - a for a, b in zip((0, *cuts), (*cuts, total)))
        for cuts in combinations(range(1, total), n - 1)
    ]


def subsets(weights):
    for size in range(1, len(weights) + 1):
        for positions in combinations(range(len(weights)), size):
            selected = tuple(weights[i] for i in positions)
            yield positions, canonical(selected), Fraction(sum(selected), sum(weights))


BASE = {1: [(1,)], 2: simplex(2, 20), 3: simplex(3, 10), 4: simplex(4, 10)}
_pool = {n: set() for n in BASE}
for grid in BASE.values():
    for weights in grid:
        for positions, ratio, mass in subsets(weights):
            _pool[len(positions)].add(ratio)
POINTS = {n: sorted(ws) for n, ws in _pool.items()}
INDEX = {n: {w: i for i, w in enumerate(ws)} for n, ws in POINTS.items()}
BASE_IDS = {n: {INDEX[n][canonical(w)] for w in ws} for n, ws in BASE.items()}
PROJECTIONS = {
    (n, cid): [(pos, INDEX[len(pos)][w], mass) for pos, w, mass in subsets(weights)]
    for n, points in POINTS.items()
    for cid, weights in enumerate(points)
}


def composition_id(weights):
    """Find the grid ID for an integer ratio in ascending molecule-ID order."""
    w = canonical(weights)
    try:
        return INDEX[len(w)][w]
    except KeyError as exc:
        raise ValueError(f"Ratio {w} is outside the composition grid.") from exc


def system_id(ids):
    """Encode one to four distinct molecule IDs in ascending component order."""
    ids = tuple(sorted(map(index, ids)))
    if not 1 <= len(ids) <= 4 or len(set(ids)) != len(ids) or ids[0] < 1 or ids[-1] > 50:
        raise ValueError("Use one to four distinct molecule IDs from 1 to 50.")
    return sum(i << (6 * j) for j, i in enumerate(ids))


def molecule_ids(sid):
    """Decode a stored system ID into ordered molecule IDs."""
    sid = index(sid)
    if not 0 < sid < 2**24:
        raise ValueError(f"Invalid system ID {sid}.")
    ids = tuple((sid >> shift) & 63 for shift in range(0, sid.bit_length(), 6))
    if system_id(ids) != sid:
        raise ValueError(f"Invalid component order for system {sid}.")
    return ids


def projection(sid, cid, tid, *, include_parent=True):
    """List (zero-based positions, state key, retained mole fraction) for each subset."""
    ids = molecule_ids(sid)
    if index(tid) not in range(len(TEMPS)) or index(cid) not in range(len(POINTS[len(ids)])):
        raise ValueError("Temperature or composition ID outside the grid.")
    return [
        (pos, (system_id(ids[i] for i in pos), sub, tid), mass)
        for pos, sub, mass in PROJECTIONS[len(ids), cid]
        if include_parent or len(pos) < len(ids)
    ]
