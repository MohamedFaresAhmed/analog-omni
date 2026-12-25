"""Interpolation on a (l, vsb, vds, vgs) lookup grid.

Multilinear in l, vsb and vds (l optionally on a log scale); along vgs linear or PCHIP.
"pchip-log" works on log(y) throughout (PCHIP along vgs and multilinear across the other
axes) wherever all values involved are positive, and falls back to "pchip" elsewhere: this
suits quantities that vary exponentially with bias, such as id in weak inversion, which is
exponential in vsb as well as vgs. "auto" (table.lookup) picks per quantity from AUTO, chosen on the IHP SG13G2 lv NMOS
holdout of 2026-12-25 (400 points, seed 0) and confirmed on fresh seeds: "pchip-log" on a
log-L axis for everything except the quantities that change sign (ig, cds, csd), which use
"pchip" on a linear-L axis. PCHIP follows Fritsch and Carlson (monotone, no overshoot), with the
same three-point end conditions SciPy's PchipInterpolator uses. Points outside the grid,
on any axis, give NaN: the tables are never extrapolated.
"""
from __future__ import annotations

import itertools

import numpy as np

METHODS = ("linear", "pchip", "pchip-log")
# (method, l_scale) per quantity for method "auto"; anything not listed uses AUTO_DEFAULT.
AUTO_DEFAULT = ("pchip-log", "log")
AUTO = {"ig": ("pchip", "linear"), "cds": ("pchip", "linear"), "csd": ("pchip", "linear")}


def method_for(name: str, method: str, l_scale: str = "auto") -> tuple[str, str]:
    """Resolve "auto" method and l_scale to the per-quantity choice."""
    auto_m, auto_s = AUTO.get(name, AUTO_DEFAULT)
    return (auto_m if method == "auto" else method), (auto_s if l_scale == "auto" else l_scale)
_CHUNK = 4096


def _bracket(x: np.ndarray, p: np.ndarray):
    """Lower index and fraction for points p on increasing axis x; inside[] marks valid points."""
    n = x.size
    if n == 1:
        inside = np.isclose(p, x[0], rtol=0.0, atol=1e-12 * max(1.0, abs(x[0])))
        return np.zeros(p.shape, dtype=np.intp), np.zeros(p.shape), inside
    span = x[-1] - x[0]
    tol = 1e-12 * span
    inside = (p >= x[0] - tol) & (p <= x[-1] + tol)
    pc = np.clip(p, x[0], x[-1])
    i = np.clip(np.searchsorted(x, pc, side="right") - 1, 0, n - 2)
    t = (pc - x[i]) / (x[i + 1] - x[i])
    return i, t, inside


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Slopes of the monotone cubic through each row of y (shape (m, k)) at nodes x (k,)."""
    k = x.size
    h = np.diff(x)
    delta = np.diff(y, axis=1) / h
    d = np.zeros_like(y)
    if k == 2:
        d[:, 0] = delta[:, 0]
        d[:, 1] = delta[:, 0]
        return d
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    dl, dr = delta[:, :-1], delta[:, 1:]
    same = (np.sign(dl) * np.sign(dr)) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = (w1 + w2) / (w1 / dl + w2 / dr)
    d[:, 1:-1] = np.where(same, hm, 0.0)

    def edge(h0, h1, m0, m1):
        e = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        e = np.where(np.sign(e) != np.sign(m0), 0.0, e)
        clamp = (np.sign(m0) != np.sign(m1)) & (np.abs(e) > np.abs(3.0 * m0))
        return np.where(clamp, 3.0 * m0, e)

    d[:, 0] = edge(h[0], h[1], delta[:, 0], delta[:, 1])
    d[:, -1] = edge(h[-1], h[-2], delta[:, -1], delta[:, -2])
    return d


def _along_vgs(x: np.ndarray, curves: np.ndarray, p: np.ndarray, method: str):
    """Evaluate each row of curves (m, k) at its own point p (m,) on axis x (k,).

    Returns (value, log_value, use_log): log_value is the interpolant of log(y) where
    use_log is true (method "pchip-log" and the whole row positive), NaN elsewhere.
    """
    m = curves.shape[0]
    no_log = (np.full(m, np.nan), np.zeros(m, dtype=bool))
    if x.size == 1:
        return (curves[:, 0], *no_log)
    i, t, _ = _bracket(x, p)
    rows = np.arange(m)
    y0, y1 = curves[rows, i], curves[rows, i + 1]
    if method == "linear":
        return (y0 + t * (y1 - y0), *no_log)
    use_log = np.zeros(m, dtype=bool)
    work = curves
    if method == "pchip-log":
        with np.errstate(invalid="ignore"):
            use_log = np.all(curves > 0, axis=1)
        if np.any(use_log):
            work = curves.copy()
            work[use_log] = np.log(curves[use_log])
    d = _pchip_slopes(x, work)
    h = x[i + 1] - x[i]
    w0, w1 = work[rows, i], work[rows, i + 1]
    d0, d1 = d[rows, i], d[rows, i + 1]
    t2, t3 = t * t, t * t * t
    y = (2 * t3 - 3 * t2 + 1) * w0 + (t3 - 2 * t2 + t) * h * d0 + (-2 * t3 + 3 * t2) * w1 + (t3 - t2) * h * d1
    with np.errstate(over="ignore"):
        value = np.where(use_log, np.exp(y), y)
    return value, np.where(use_log, y, np.nan), use_log


def interpolate(axes, values, l, vsb, vds, vgs, method: str = "pchip-log", l_scale: str = "log"):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if l_scale not in ("log", "linear"):
        raise ValueError("l_scale must be 'log' or 'linear'")
    values = np.asarray(values, dtype=np.float64)
    pts = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (l, vsb, vds, vgs)))
    out_shape = pts[0].shape
    flat = [p.ravel() for p in pts]
    xl = np.asarray(axes["l"], dtype=np.float64)
    pl = flat[0]
    if l_scale == "log":
        xl = np.log(xl)
        with np.errstate(divide="ignore", invalid="ignore"):
            pl = np.log(pl)
    xs = [xl, np.asarray(axes["vsb"], float), np.asarray(axes["vds"], float)]
    xg = np.asarray(axes["vgs"], dtype=np.float64)
    result = np.full(pl.shape, np.nan)
    for start in range(0, pl.size, _CHUNK):
        sl = slice(start, start + _CHUNK)
        brackets = [_bracket(x, p[sl]) for x, p in zip(xs, (pl, flat[1], flat[2]))]
        _, _, in_g = _bracket(xg, flat[3][sl])
        inside = in_g & brackets[0][2] & brackets[1][2] & brackets[2][2]
        acc = np.zeros(inside.shape)
        acc_log = np.zeros(inside.shape)
        all_log = np.full(inside.shape, method == "pchip-log")
        for corner in itertools.product((0, 1), repeat=3):
            idx, weight = [], np.ones(inside.shape)
            for (i, t, _), c, x in zip(brackets, corner, xs):
                if x.size == 1:
                    if c == 1:
                        weight = weight * 0.0
                    idx.append(i)
                else:
                    idx.append(i + c)
                    weight = weight * (t if c else 1.0 - t)
            if not np.any(weight):
                continue
            curves = values[idx[0], idx[1], idx[2], :]
            val, logval, use_log = _along_vgs(xg, curves, flat[3][sl], method)
            used = weight != 0
            acc = acc + np.where(used, weight * val, 0.0)
            acc_log = acc_log + np.where(used & use_log, weight * logval, 0.0)
            all_log &= use_log | ~used
        with np.errstate(over="ignore"):
            blended = np.where(all_log, np.exp(acc_log), acc)
        result[sl] = np.where(inside, blended, np.nan)
    return result.reshape(out_shape)
