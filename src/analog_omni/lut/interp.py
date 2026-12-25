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


# ----------------------------------------------------------- local-stencil scheme
# Interpolation task of 2026-12-25 (phase 1 step 2). Each axis is either "linear" (2 nodes) or
# "pchip" (the Fritsch-Carlson slopes of the 4 nodes around the point, which equal the slopes of
# a PCHIP through the whole axis, end conditions included). One-dimensional passes in the
# order vgs, vds, vsb, l. Log or linear is decided per query point, on the values the point's
# own stencil uses: log(y) where all of them are positive, y elsewhere. With vds_ratio, id and
# gm are interpolated as id0 + vds * r, r = (y - y0)/vds, whose limit at vds = 0 is gds(vds=0)
# for id and d gds(vds=0)/d vgs for gm; this needs a vds axis that starts at 0.
AXIS_METHODS = ("linear", "pchip")
RATIO_QUANTITIES = ("id", "gm")


class Scheme:
    """Per-axis methods and the vds ratio for interpolate_local (immutable)."""

    __slots__ = ("vgs", "vds", "vsb", "l", "vds_ratio")

    def __init__(self, vgs: str = "pchip", vds: str = "linear", vsb: str = "linear", l: str = "linear",
                 vds_ratio: bool = True):
        for a, m in (("vgs", vgs), ("vds", vds), ("vsb", vsb), ("l", l)):
            if m not in AXIS_METHODS:
                raise ValueError(f"{a}: method must be one of {AXIS_METHODS}")
            object.__setattr__(self, a, m)
        object.__setattr__(self, "vds_ratio", bool(vds_ratio))

    def __setattr__(self, *_):
        raise AttributeError("Scheme is immutable")

    def __repr__(self):
        return (f"Scheme(vgs={self.vgs!r}, vds={self.vds!r}, vsb={self.vsb!r}, l={self.l!r}, "
                f"vds_ratio={self.vds_ratio})")


def _local_axis(x: np.ndarray, p: np.ndarray, method: str):
    """Stencil of 4 node indices (i-1 .. i+2, clipped) per point, the positions the method uses,
    the fraction t in [x_i, x_i+1], and whether the point is inside the axis."""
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
    exists = (raw >= 0) & (raw <= n - 1)
    used = np.zeros(idx.shape, dtype=bool)
    if method == "linear" or n == 2:
        used[:, 1] = t < 1.0
        used[:, 2] = t > 0.0
    else:
        used[:] = exists
        at0, at1 = t == 0.0, t == 1.0
        used[at0] = [False, True, False, False]
        used[at1] = [False, False, True, False]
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


def _reduce_last(w: np.ndarray, t: np.ndarray, xs: np.ndarray, n: int, method: str) -> np.ndarray:
    """Interpolate the last axis (4 stencil positions) of w, shape (m, ..., 4); t (m,), xs (m, 4)."""
    extra = (1,) * (w.ndim - 2)
    tt = t.reshape((-1,) + extra)
    y0, y1, y2, y3 = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    with np.errstate(invalid="ignore"):
        lin = y1 + tt * (y2 - y1)
    if n == 1:
        return y1
    if method == "linear" or n == 2:
        out = lin
    else:
        x0, x1, x2, x3 = (xs[:, k].reshape((-1,) + extra) for k in range(4))
        hm, h0, hp = x1 - x0, x2 - x1, x3 - x2
        has_m, has_p = hm > 0, hp > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            dm = (y1 - y0) / np.where(has_m, hm, 1.0)
            d0 = (y2 - y1) / h0
            dp = (y3 - y2) / np.where(has_p, hp, 1.0)
            s1 = np.where(has_m, _interior_slope(hm, h0, dm, d0), _edge_slope(h0, hp, d0, dp))
            s2 = np.where(has_p, _interior_slope(h0, hp, d0, dp), _edge_slope(h0, hm, d0, dm))
            t2, t3 = tt * tt, tt * tt * tt
            out = ((2 * t3 - 3 * t2 + 1) * y1 + (t3 - 2 * t2 + tt) * h0 * s1
                   + (-2 * t3 + 3 * t2) * y2 + (t3 - t2) * h0 * s2)
    out = np.where(tt == 0.0, y1, out)
    return np.where(tt == 1.0, y2, out)


def interpolate_local(axes, values, l, vsb, vds, vgs, scheme: Scheme, allow_log: bool = True,
                      l_scale: str = "log") -> np.ndarray:
    """Interpolate values (l, vsb, vds, vgs) with per-axis local stencils (see Scheme).

    NaN outside the grid, and wherever a value the point's stencil uses is NaN (masked).
    With allow_log, a point whose used stencil values are all positive is interpolated in log.
    """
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
    methods = (scheme.l, scheme.vsb, scheme.vds, scheme.vgs)
    result = np.full(pl.size, np.nan)
    for start in range(0, pl.size, _CHUNK):
        sl = slice(start, start + _CHUNK)
        info = [_local_axis(x, p[sl], m) for x, p, m in zip(xs, (pl, flat[1], flat[2], flat[3]), methods)]
        inside = info[0][3] & info[1][3] & info[2][3] & info[3][3]
        (il, ul, _, _, _), (ib, ub, _, _, _), (id_, ud, _, _, _), (ig, ug, _, _, _) = info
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
        # passes: vgs (axis 4), vds (3), vsb (2), l (1); each removes the last axis
        for k in (3, 2, 1, 0):
            _, _, t, _, xk = info[k]
            w = _reduce_last(w, t, xk, xs[k].size, methods[k])
        with np.errstate(over="ignore"):
            val = np.where(use_log, np.exp(w), w)
        result[sl] = np.where(inside & ~bad, val, np.nan)
    return result.reshape(out_shape)


def vds_ratio_tables(axes, data, name: str):
    """(y0, r): y at vds = 0 (shape (nl, nvsb, 1, nvgs)) and r = (y - y0)/vds, with its vds = 0
    limit from gds(vds = 0): gds0 for id, d gds0/d vgs for gm (taken on log(gds0), which is
    near linear in vgs in weak inversion, where gds0 > 0 along the whole row)."""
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
        pos = np.all(gds0 > 0, axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            logd = gds0 * np.gradient(np.log(np.where(gds0 > 0, gds0, 1.0)), vgs, axis=-1, edge_order=2)
        r[:, :, 0, :] = np.where(pos, logd, plain)
    return y0, r


def lookup_local(axes, data, name: str, l, vsb, vds, vgs, scheme: Scheme, allow_log: bool,
                 l_scale: str) -> np.ndarray:
    """interpolate_local for data[name], through the vds ratio where the scheme asks for it."""
    vds_ax = np.asarray(axes["vds"], float)
    if scheme.vds_ratio and name in RATIO_QUANTITIES and vds_ax[0] == 0.0 and "gds" in data:
        y0, r = vds_ratio_tables(axes, data, name)
        l_, vsb_, vds_, vgs_ = np.broadcast_arrays(*(np.asarray(v, float) for v in (l, vsb, vds, vgs)))
        axes0 = dict(axes, vds=np.array([0.0]))
        base = interpolate_local(axes0, y0, l_, vsb_, np.zeros_like(vds_), vgs_, scheme, allow_log, l_scale)
        rv = interpolate_local(axes, r, l_, vsb_, vds_, vgs_, scheme, allow_log, l_scale)
        return base + vds_ * rv
    return interpolate_local(axes, data[name], l, vsb, vds, vgs, scheme, allow_log, l_scale)
