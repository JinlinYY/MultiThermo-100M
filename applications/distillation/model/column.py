"""Steady isobaric equilibrium-stage column. Flows kmol/h, kPa, K, kJ/mol. No CMO in final equations."""

import numpy as np
from numba import njit
from scipy.linalg import solve_banded

from applications.distillation.model.surface import Rgas, inputs


@njit(cache=True)
def excess(x, t, ex, c):
    n = x.size
    q = (t - 318.15) / 40.0
    m = ex[0].sum()
    powers = np.ones((n, m + 1))
    for i in range(n):
        for k in range(m):
            powers[i, k + 1] = powers[i, k] * x[i]
    f = 0.0
    d = 0.0
    lg = np.zeros(n)
    for a in range(len(ex)):
        cf = c[a, 0] + q * (c[a, 1] + q * (c[a, 2] + q * c[a, 3]))
        dc = c[a, 1] + q * (2 * c[a, 2] + q * 3 * c[a, 3])
        v = 1.0
        for i in range(n):
            v *= powers[i, ex[a, i]]
        f += v * cf
        d += v * dc
        for i in range(n):
            k = ex[a, i]
            if k:
                if abs(x[i]) > 1e-16:
                    lg[i] += cf * v * k / x[i]
                else:
                    w = cf * k
                    for j in range(n):
                        w *= powers[j, ex[a, j] - (j == i)]
                    lg[i] += w
    for i in range(n):
        lg[i] += (1 - m) * f
    return lg, -Rgas * t * t * d / 40


@njit(cache=True)
def props_at(x, t, P, a):
    ex, c, p0, cp, hv = a
    lg, he = excess(x, t, ex, c)
    q = (t - 318.15) / 40.0
    K = np.zeros(len(x))
    vap = np.zeros_like(K)
    h = he
    for i in range(len(x)):
        p = 0.0
        h0 = 0.0
        v = 0.0
        for k in range(8, -1, -1):
            p = p * q + p0[i, k]
            h0 = h0 * q + cp[i, k] / (k + 1)
            v = v * q + hv[i, k]
        K[i] = np.exp(min(50.0, lg[i] + p)) / P
        h0 *= q * 0.04
        h += x[i] * h0
        vap[i] = h0 + v
    return K, h, vap


@njit(cache=True)
def stream(m, t, a):
    return m.sum() * props_at(m / m.sum(), t, 100.0, a)[1]


@njit(cache=True)
def bubble(x, p, a):
    t = 320.0
    for _ in range(30):
        k = props_at(x, t, p, a)[0]
        f = np.log(x @ k)
        if abs(f) < 1.0e-11:
            break
        der = (np.log(x @ props_at(x, t + 0.01, p, a)[0]) - f) * 100.0
        t = min(max(t - f / der, 272.0), 396.0)
    return t


@njit(cache=True)
def init(a, P, n, R, D, feed, kind):
    M = feed.shape[1]
    V = D * (1.0 + R)
    L = feed.sum(axis=1).cumsum() + D * R
    L[-1] -= V
    x = np.empty((n, M))
    z = feed.sum(axis=0)
    for j in range(n):
        x[j] = z / z.sum()
    T = np.zeros(n)
    K = np.empty((n, M))
    for its in range(24):
        for j in range(n):
            T[j] = bubble(x[j], P, a)
            K[j] = props_at(x[j], T[j], P, a)[0]
        d = x.copy()
        for i in range(M):
            # Solve tridiagonal component balances at fixed K, L and V only to initialize.
            up = np.zeros(n)
            for j in range(n):
                b = L[j] + V * K[j, i]
                r = feed[j, i]
                if j == 0:
                    b -= D * R * K[j, i]
                else:
                    b += L[j - 1] * up[j - 1]
                    r += L[j - 1] * d[j - 1, i]
                d[j, i] = max(1.0e-16, r / b)
                if j < n - 1:
                    up[j] = -V * K[j + 1, i] / b
            for j in range(n - 2, -1, -1):
                d[j, i] -= up[j] * d[j + 1, i]
        for j in range(n):
            x[j] = 0.35 * x[j] + 0.65 * d[j] / d[j].sum()
    u = np.empty((n, M + 2))
    for j in range(n):
        u[j, :M] = L[j] * x[j]
        u[j, M] = V
        u[j, M + 1] = bubble(x[j], P, a)
    return u


@njit(cache=True)
def detail(u, P, a):
    liquid = u[:-2]
    V = u[-2]
    t = u[-1]
    L = liquid.sum()
    x = liquid / L
    k, h, vap = props_at(x, t, P, a)
    y = x * k
    return y, V * y, L * h, V * (y @ vap)


@njit(cache=True)
def local(u, P, a, top, bottom, R, tc, bset, targ):
    m = len(u) - 2
    y, v, hl, hv = detail(u, P, a)
    liquid = u[:-2]
    # Three residual blocks affected by this stage
    row = np.zeros((3, m + 2))
    row[0, :m] = -v
    row[0, m] = -hv / 30.0
    row[1, :m] = liquid + v
    row[1, m] = (hl + hv) / 30.0
    if top:
        r = R / (R + 1)
        row[1, :m] -= r * v
        row[1, m] -= r * stream(v, tc, a) / 30.0
    if bottom:
        if targ > 0:
            row[1, m] = liquid[0] + liquid[1] - targ * liquid.sum()
        else:
            row[1, m] = liquid.sum() - bset
    row[1, m + 1] = 100 * (y.sum() - 1.0)
    row[2, :m] = -liquid
    row[2, m] = -hl / 30.0
    return row


@njit(cache=True)
def fJ(u, P, a, feed, H, R, tc, bset, targ, need):
    n, b = u.shape
    f = np.zeros((n + 2, b))
    J = np.zeros((4 * b - 1, n * b if need else 1))
    for j in range(n):
        u0 = u[j].copy()
        val = local(u0, P, a, j == 0, j == n - 1, R, tc, bset, targ)
        f[j : j + 3] += val
        f[j + 1, : b - 2] -= feed[j]
        f[j + 1, b - 2] -= H[j] / 30
        if need:
            for k in range(b):
                dx = 1e-6 * max(1.0, abs(u0[k]))
                u0[k] += dx
                diff = (local(u0, P, a, j == 0, j == n - 1, R, tc, bset, targ) - val) / dx
                u0[k] = u[j, k]
                for q in range(3):
                    for r in range(b):
                        if j + q == n and q == 2 and r == b - 2:
                            continue
                        J[2 * b - 1 + (q - 1) * b + r - k, j * b + k] = diff[q, r]
    f[n, b - 2] = local(u[n - 1], P, a, False, True, R, tc, bset, targ)[1, b - 2]
    return f[1 : n + 1].flatten(), J


def column(a, P, n, R, D, feeds, tc, targ=0.0, guess=None, verbose=False):
    m = a[0].shape[1]
    F = np.zeros((n, m))
    H = np.zeros(n)
    for pos, mass, entalpy in feeds:
        F[pos - 1] += mass
        H[pos - 1] += entalpy
    bset = F.sum() - D
    if guess is not None:
        u = guess.copy()
    elif len(feeds) == 2:
        # Seed extraction and stripping sections separately so solvent and raw feed
        # changes are represented even at high tray counts.
        ff, fs = feeds[0][0] - 1, feeds[1][0] - 1
        u = np.zeros((n, m + 2))
        for j in range(n):
            sv = F[fs, 2:]
            if j < fs:
                u[j, 2:m] = sv * 0.022 * 0.55 ** (fs - 1 - j)
                h = D * R * 1.07 - u[j, 2:m].sum()
                frac = 0.007
            elif j < ff:
                u[j, 2:m] = sv * 1.036
                h = D * R * 1.16
                frac = 0.005 + 0.395 * np.exp(-0.34 * (ff - 1 - j))
            elif j < n - 1:
                u[j, 2:m] = sv * (1.039 + 0.14 * np.exp(-1.9 * (n - 2 - j)))
                h = D * R * 1.18 + 103
                frac = 1 - 0.58 / (1 + np.exp(0.59 * (j - n + 7.0)))
            else:
                u[j, 2:m] = sv * 0.999
                h = bset - u[j, 2:m].sum()
                frac = 0.983
            u[j, :2] = [h * (1 - frac), h * frac]
            u[j, m] = D * (1 + R) * (1.0 + 0.065 * (j > 0) + 0.10 * (j > fs) + 0.05 * (j > ff))
            u[j, m + 1] = bubble(u[j, :m] / u[j, :m].sum(), P, a)
    else:
        u = init(a, P, n, R, D, F, int(targ > 0))
    args = (P, a, F, H, R, tc, bset, targ)
    for count in range(70):
        f, J = fJ(u, *args, True)
        err = np.linalg.norm(f)
        if verbose:
            print(count, round(err, 8), u.min(), u[:, -1].min(), u[:, -1].max())
        if err < 2e-8:
            break
        if not np.isfinite(err):
            raise ArithmeticError("nonfinite")
        step = solve_banded(
            (2 * m + 3, 2 * m + 3), J, -f, overwrite_ab=True, check_finite=False
        ).reshape(u.shape)
        fac = 1.0
        for k in range(20):
            t = u + step * fac
            # Enforce positivity during the line search, without truncating the
            # final balance check. Trace components otherwise arrest Newton steps.
            t[:, :m] = np.maximum(1e-16, t[:, :m])
            if (
                t[:, -1].min() > 264.0
                and t[:, -1].max() < 405.0
                and t[:, :-1].min() > -1e-7
                and np.linalg.norm(fJ(t, *args, False)[0]) < err
            ):
                break
            fac *= 0.5
        else:
            raise ArithmeticError("stalled %.6g" % err)
        u = t
    else:
        raise ArithmeticError("iteration limit")
    y, v, h0, hv = detail(u[0], P, a)
    dist = v / (1 + R)
    bot = u[-1, :m]
    hD = stream(dist, tc, a)
    QC = hv - (1 + R) * hD
    hB = detail(u[-1], P, a)[2]
    QR = detail(u[-1], P, a)[2] + detail(u[-1], P, a)[3] - detail(u[-2], P, a)[2] - H[-1]
    dE = H.sum() + QR - QC - hD - hB
    dM = np.max(abs(F.sum(0) - dist - bot))
    assert abs(dE) < 1e-4 and dM < 1e-6 and min(QC, QR) > 0 and u[:, :-1].min() > -1e-7
    return dict(
        u=u,
        D=dist,
        B=bot,
        QR=QR,
        QC=QC,
        hD=hD,
        hB=hB,
        dE=dE,
        dM=dM,
        err=err,
        Tmin=min(u[:, -1]),
        Tmax=max(u[:, -1]),
        it=count,
    )


if __name__ == "__main__":
    ids = (7, 6, 48)
    a = inputs(ids)
    ff = np.array([50.0, 50.0, 0.0])
    s = np.array([0.1, 3.0, 150.0])
    z = column(
        a,
        26.0,
        32,
        2.0,
        50.0,
        [(19, ff, stream(ff, 298.15, a)), (5, s, stream(s, 310.15, a))],
        301.0,
        verbose=True,
    )
    print({k: v for k, v in z.items() if k != "u"})
    zz = column(
        a,
        8.0,
        12,
        0.6,
        z["B"][:2].sum() - 0.03 * 150 / 0.97,
        [(6, z["B"], z["hB"])],
        281.0,
        0.03,
        verbose=True,
    )
    print({k: v for k, v in zz.items() if k != "u"})
