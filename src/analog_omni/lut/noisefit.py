"""Fit drain-noise spectra to S(f) = sfl / f**af + sth + s2 * f**2.

``sth`` is the white part the tables store, ``sfl``/f**af the flicker part, and ``s2`` f**2
a rise seen above about 100 MHz in PSP103 drain-noise spectra (ngspice 47); its origin has
not been verified. It is fitted only so that it does not bias ``sth``. For a fixed exponent af the model is linear in
(sfl, sth, s2); it is solved by weighted least squares (weights 1/S, i.e. relative error)
with every coefficient kept non-negative by trying each subset of active terms. The
exponent is found by a golden-section search on [af_min, af_max]. Vectorized over spectra.

With ``max_residual`` set, the band is adaptive: rows whose full-band fit misses the limit
are refitted with the highest frequency dropped, then the next, down to ``min_points``
frequencies, and keep the first fit that meets the limit. In PSP103 long-channel devices
the spectrum rises above the white level well below 1 GHz (from about 10 MHz at L = 10 um,
ngspice 47, 2026-12-25) and not as f**2, which would otherwise bias the white part.
"""
from __future__ import annotations

import itertools

import numpy as np

_GOLD = (np.sqrt(5.0) - 1.0) / 2.0
_SUBSETS = [s for r in (3, 2, 1) for s in itertools.combinations(range(3), r)]


def _solve(freqs: np.ndarray, spectra: np.ndarray, af: np.ndarray):
    """Non-negative weighted least squares per row; returns coef (m, 3), objective, worst rel. residual."""
    m = spectra.shape[0]
    basis = np.stack([freqs[None, :] ** (-af[:, None]),
                      np.ones((m, freqs.size)),
                      np.broadcast_to(freqs[None, :] ** 2, (m, freqs.size))], axis=2)  # (m, k, 3)
    a = basis / spectra[:, :, None]  # weighted columns; weighted rhs is 1
    ata = np.einsum("mki,mkj->mij", a, a)
    atb = a.sum(axis=1)
    best_obj = np.full(m, np.inf)
    best = np.zeros((m, 3))
    for sub in _SUBSETS:
        idx = list(sub)
        sub_ata = ata[:, idx][:, :, idx]
        sub_atb = atb[:, idx]
        with np.errstate(all="ignore"):
            det_ok = np.abs(np.linalg.det(sub_ata)) > 0
            sol = np.full((m, len(idx)), np.nan)
            if np.any(det_ok):
                sol[det_ok] = np.linalg.solve(sub_ata[det_ok], sub_atb[det_ok][..., None])[..., 0]
        coef = np.zeros((m, 3))
        coef[:, idx] = sol
        feasible = det_ok & np.all(sol >= 0, axis=1)
        with np.errstate(all="ignore"):
            r = np.einsum("mki,mi->mk", a, coef) - 1.0
            obj = np.sum(r * r, axis=1)
        take = feasible & (obj < best_obj)
        best_obj = np.where(take, obj, best_obj)
        best[take] = coef[take]
    with np.errstate(all="ignore"):
        model = np.einsum("mki,mi->mk", basis, best)
        resid = np.max(np.abs(model / spectra - 1.0), axis=1)
    return best, best_obj, resid


def fit_noise(freqs, spectra, af_min: float = 0.5, af_max: float = 1.5, iters: int = 40, chunk: int = 20000,
              max_residual: float | None = None, min_points: int = 6, return_fmax: bool = False):
    """Fit each row of ``spectra`` (A^2/Hz, shape (m, k)) sampled at ``freqs`` (Hz, k >= 4).

    Returns (sfl, sth, af, residual, s2), each shape (m,), plus fmax (the highest frequency
    used) when ``return_fmax``. ``residual`` is the largest relative misfit over the
    frequencies used. Rows with a non-positive or non-finite value give NaN. Where the
    flicker term is zero, af is meaningless and returned as NaN.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    out = list(_fit_band(freqs, spectra, af_min, af_max, iters, chunk))
    fmax = np.full(spectra.shape[0], freqs[-1] if freqs.size else np.nan)
    if max_residual is not None:
        order = np.argsort(freqs)
        for keep in range(freqs.size - 1, max(min_points, 4) - 1, -1):
            redo = np.flatnonzero(np.isfinite(out[3]) & (out[3] > max_residual))
            if redo.size == 0:
                break
            cols = order[:keep]
            sub = _fit_band(freqs[cols], spectra[np.ix_(redo, cols)], af_min, af_max, iters, chunk)
            better = sub[3] <= max_residual
            for a, b in zip(out, sub):
                a[redo[better]] = b[better]
            fmax[redo[better]] = freqs[cols].max()
    out = tuple(out)
    return out + (fmax,) if return_fmax else out


def _fit_band(freqs, spectra, af_min, af_max, iters, chunk):
    freqs = np.asarray(freqs, dtype=np.float64)
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    if freqs.ndim != 1 or freqs.size < 4 or spectra.shape[1] != freqs.size:
        raise ValueError("need at least 4 frequencies, one per spectrum column")
    m = spectra.shape[0]
    out = {k: np.full(m, np.nan) for k in ("sfl", "sth", "af", "res", "s2")}
    good = np.all(np.isfinite(spectra) & (spectra > 0), axis=1)
    rows = np.flatnonzero(good)
    for start in range(0, rows.size, chunk):
        r = rows[start:start + chunk]
        sp = spectra[r]
        n = r.size
        lo, hi = np.full(n, af_min), np.full(n, af_max)
        c = hi - _GOLD * (hi - lo)
        d = lo + _GOLD * (hi - lo)
        fc = _solve(freqs, sp, c)[1]
        fd = _solve(freqs, sp, d)[1]
        for _ in range(iters):
            left = fc < fd
            hi = np.where(left, d, hi)
            lo = np.where(left, lo, c)
            c = hi - _GOLD * (hi - lo)
            d = lo + _GOLD * (hi - lo)
            fc = _solve(freqs, sp, c)[1]
            fd = _solve(freqs, sp, d)[1]
        af = 0.5 * (lo + hi)
        coef, _, res = _solve(freqs, sp, af)
        out["sfl"][r], out["sth"][r], out["s2"][r] = coef[:, 0], coef[:, 1], coef[:, 2]
        out["af"][r] = np.where(coef[:, 0] > 0, af, np.nan)
        out["res"][r] = res
    return out["sfl"], out["sth"], out["af"], out["res"], out["s2"]


def noise_quality(freqs, spectra, sfl, sth, af, fmax):
    """Per row: (white_dominance, fknee_fit, band_ok).

    white_dominance is the largest share of the measured spectrum that the white part takes
    at any frequency inside the fitted band (f <= fmax). fknee_fit = (sfl / sth)**(1 / af) is
    the fitted flicker corner (0 without flicker). band_ok requires, where the band was
    truncated (fmax below the top frequency), fmax >= 10 * fknee_fit, so the white plateau
    lies inside the band and sth is not an extrapolation. A full band always passes: at short
    L the corner itself can reach 100 MHz to 250 MHz, and there the three-term fit still
    reproduces the model's sid to 1e-6 (checked on IHP sg13_lv_pmos, 2026-12-25).
    """
    freqs = np.asarray(freqs, float)
    spectra = np.atleast_2d(np.asarray(spectra, float))
    sfl, sth, af, fmax = (np.asarray(a, float).ravel() for a in (sfl, sth, af, fmax))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        share = sth[:, None] / spectra
        share = np.where(freqs[None, :] <= fmax[:, None] * (1 + 1e-9), share, np.nan)
        white = np.where(np.all(np.isnan(share), axis=1), np.nan,
                         np.max(np.where(np.isnan(share), -np.inf, share), axis=1))
        fknee = np.where(sfl > 0, (sfl / sth) ** (1.0 / af), 0.0)
        band_ok = (fmax >= 10.0 * fknee * (1 - 1e-9)) | (fmax >= freqs[-1] * (1 - 1e-9))
    return white, fknee, band_ok
