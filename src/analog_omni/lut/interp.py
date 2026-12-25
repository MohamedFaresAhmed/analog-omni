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

That multilinear reader is reader "A". The default is reader "E" (read_e, end of this
module): PCHIP on a local stencil along every axis, log decided per point, and a vds ratio
for id and gm. A stays selectable for comparison.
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


# ------------------------------------------------------------------ reader E
# Interpolation task of 2026-12-25 (phase 1 step 2), variant E of its ablation, chosen by
# Mohamed the same day; variants B to D survive only in commit a3ab9d0. Every axis uses
# PCHIP on the 4 nodes around the point; their Fritsch-Carlson slopes equal those of a PCHIP
# through the whole axis, end conditions included. One-dimensional passes in the order vgs,
# vds, vsb, l. Log or linear is decided per query point, on the values the point's own
# stencil uses: log(y) where all of them are positive, y elsewhere. id and gm are read as
# y0 + vds * r, r = (y - y0)/vds, y0 = y at vds = 0, whose limit at vds = 0 is gds(vds=0) for
# id and d gds(vds=0)/d vgs for gm. The ratio needs a vds axis that starts at 0; without one,
# id and gm are read like the other quantities.
READERS = ("E", "A")
DEFAULT_READER = "E"
RATIO_QUANTITIES = ("id", "gm")


def reader_spec(reader: str = DEFAULT_READER) -> dict:
    """What fixes a reader's result, for the holdout protocol."""
    if reader == "A":
        return {"name": "A", "vgs": "per AUTO (pchip or pchip-log)", "l_vsb_vds": "multilinear",
                "log_rule": "whole vgs row of each of the 8 corners positive"}
    if reader == "E":
        return {"name": "E", "axes": "pchip on every axis, 4-node local stencil", "pass_order": "vgs, vds, vsb, l",
                "log_rule": "per point: all values its stencil uses positive (quantities whose AUTO method "
                            "is pchip-log), on the transformed quantity",
                "vds_ratio": list(RATIO_QUANTITIES),
                "ratio_limit": "id: gds(vds=0); gm: d gds(vds=0)/d vgs, central difference of log gds "
                               "where its 3 nodes are positive, else of gds",
                "nan_rule": "NaN outside the grid or where a value the stencil uses is NaN"}
    raise ValueError(f"reader must be one of {READERS}")


def _local_axis(x: np.ndarray, p: np.ndarray):
    """Stencil of 4 node indices (i-1 .. i+2, clipped) per point, the positions PCHIP uses,
    the fraction t in [x_i, x_i+1], whether the point is inside, and the node coordinates.
    On a node (t = 0 or 1) only that node is used, so nodes are reproduced exactly."""
    n = x.size
    if n == 1:
        inside = np.isclose(p, x[0], rtol=0.0, atol=1e-12 * max(1.0, abs(x[0])))
        idx = np.zeros(p.shape + (4,), dtype=np.intp)
        used = np.zeros(p.shape + (4,), dtype=bool)
        used[:, 1] = True
        return idx, used, np.zeros(p.shape), inside, np.zeros(p.shape + (4,))
    i, t, inside = _bracket(x, p)
    raw = i[:, None] + np.arange(-1, 3)[None, :]
    idx = np.clip(raw, 0, n - 1)
    used = (raw >= 0) & (raw <= n - 1)
    used[t == 0.0] = [False, True, False, False]
    used[t == 1.0] = [False, False, True, False]
    return idx, used, t, inside, x[idx]


def _interior_slope(hl, hr, dl, dr):
    w1 = 2.0 * hr + hl
    w2 = hr + 2.0 * hl
    same = (np.sign(dl) * np.sign(dr)) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = (w1 + w2) / (w1 / dl + w2 / dr)
    return np.where(same, hm, 0.0)


def _edge_slope(h0, h1, m0, m1):
    with np.errstate(invalid="ignore", divide="ignore"):
        e = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    e = np.where(np.sign(e) != np.sign(m0), 0.0, e)
    clamp = (np.sign(m0) != np.sign(m1)) & (np.abs(e) > np.abs(3.0 * m0))
    return np.where(clamp, 3.0 * m0, e)


def _pchip_last(w: np.ndarray, t: np.ndarray, xs: np.ndarray, n: int) -> np.ndarray:
    """PCHIP along the last axis (4 stencil positions) of w, shape (m, ..., 4); t (m,), xs (m, 4)."""
    extra = (1,) * (w.ndim - 2)
    tt = t.reshape((-1,) + extra)
    y0, y1, y2, y3 = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    if n == 1:
        return y1
    x0, x1, x2, x3 = (xs[:, k].reshape((-1,) + extra) for k in range(4))
    hm, h0, hp = x1 - x0, x2 - x1, x3 - x2
    has_m, has_p = hm > 0, hp > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dm = (y1 - y0) / np.where(has_m, hm, 1.0)
        d0 = (y2 - y1) / h0
        dp = (y3 - y2) / np.where(has_p, hp, 1.0)
        if n == 2:
            s1 = s2 = d0
        else:
            s1 = np.where(has_m, _interior_slope(hm, h0, dm, d0), _edge_slope(h0, hp, d0, dp))
            s2 = np.where(has_p, _interior_slope(h0, hp, d0, dp), _edge_slope(h0, hm, d0, dm))
        t2, t3 = tt * tt, tt * tt * tt
        out = ((2 * t3 - 3 * t2 + 1) * y1 + (t3 - 2 * t2 + tt) * h0 * s1
               + (-2 * t3 + 3 * t2) * y2 + (t3 - t2) * h0 * s2)
    out = np.where(tt == 0.0, y1, out)
    return np.where(tt == 1.0, y2, out)


def _interpolate_local(axes, values, l, vsb, vds, vgs, allow_log: bool = True, l_scale: str = "log"):
    """PCHIP on the local 4-node stencil of every axis; NaN outside the grid and wherever a value
    the point's stencil uses is NaN. With allow_log, points whose used values are all positive
    are interpolated in log."""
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
    xs = (xl, np.asarray(axes["vsb"], float), np.asarray(axes["vds"], float), np.asarray(axes["vgs"], float))
    result = np.full(pl.size, np.nan)
    for start in range(0, pl.size, _CHUNK):
        sl = slice(start, start + _CHUNK)
        info = [_local_axis(x, p[sl]) for x, p in zip(xs, (pl, flat[1], flat[2], flat[3]))]
        inside = info[0][3] & info[1][3] & info[2][3] & info[3][3]
        (il, ul, *_), (ib, ub, *_), (id_, ud, *_), (ig, ug, *_) = info
        w = values[il[:, :, None, None, None], ib[:, None, :, None, None],
                   id_[:, None, None, :, None], ig[:, None, None, None, :]]
        used = (ul[:, :, None, None, None] & ub[:, None, :, None, None]
                & ud[:, None, None, :, None] & ug[:, None, None, None, :])
        m = w.shape[0]
        bad = np.any((np.isnan(w) & used).reshape(m, -1), axis=1)
        use_log = np.zeros(m, dtype=bool)
        if allow_log:
            with np.errstate(invalid="ignore"):
                use_log = np.all((w > 0) | ~used, axis=(1, 2, 3, 4)) & ~bad
            if np.any(use_log):
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = np.where(use_log[:, None, None, None, None], np.log(w), w)
        for k in (3, 2, 1, 0):          # vgs, vds, vsb, l: each pass removes the last axis
            _, _, t, _, xk = info[k]
            w = _pchip_last(w, t, xk, xs[k].size)
        with np.errstate(over="ignore"):
            val = np.where(use_log, np.exp(w), w)
        result[sl] = np.where(inside & ~bad, val, np.nan)
    return result.reshape(out_shape)


def vds_ratio_tables(axes, data, name: str):
    """(y0, r): y at vds = 0 (shape (nl, nvsb, 1, nvgs)) and r = (y - y0)/vds, with its vds = 0
    limit gds0 = gds(vds = 0) for id and d gds0/d vgs for gm. The derivative is a central
    difference (second order at the ends) of log gds0, which is near linear in vgs in weak
    inversion, wherever the 3 nodes it uses are positive, else of gds0 itself."""
    vds = np.asarray(axes["vds"], float)
    if vds.size < 2 or vds[0] != 0.0:
        raise ValueError("the vds ratio needs a vds axis that starts at 0")
    if name not in RATIO_QUANTITIES:
        raise ValueError(f"no vds ratio defined for {name!r}")
    y = np.asarray(data[name], float)
    y0 = y[:, :, :1, :]
    r = np.empty_like(y)
    with np.errstate(invalid="ignore"):
        r[:, :, 1:, :] = (y[:, :, 1:, :] - y0) / vds[None, None, 1:, None]
    gds0 = np.asarray(data["gds"], float)[:, :, 0, :]
    if name == "id":
        r[:, :, 0, :] = gds0
    else:
        vgs = np.asarray(axes["vgs"], float)
        plain = np.gradient(gds0, vgs, axis=-1, edge_order=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(np.where(gds0 > 0, gds0, np.nan))
            logd = gds0 * np.gradient(lg, vgs, axis=-1, edge_order=2)
        r[:, :, 0, :] = np.where(np.isfinite(logd), logd, plain)
    return y0, r


def read_e(axes, data, name: str, l, vsb, vds, vgs, allow_log: bool = True, l_scale: str = "log"):
    """Reader E for data[name]; data must also hold gds when name is id or gm."""
    vds_ax = np.asarray(axes["vds"], float)
    if name in RATIO_QUANTITIES and vds_ax.size > 1 and vds_ax[0] == 0.0 and "gds" in data:
        y0, r = vds_ratio_tables(axes, data, name)
        l_, vsb_, vds_, vgs_ = np.broadcast_arrays(*(np.asarray(v, float) for v in (l, vsb, vds, vgs)))
        axes0 = dict(axes, vds=np.array([0.0]))
        base = _interpolate_local(axes0, y0, l_, vsb_, np.zeros_like(vds_), vgs_, allow_log, l_scale)
        rv = _interpolate_local(axes, r, l_, vsb_, vds_, vgs_, allow_log, l_scale)
        return base + vds_ * rv
    return _interpolate_local(axes, data[name], l, vsb, vds, vgs, allow_log, l_scale)
