"""Holdout validation of a lookup table against direct simulation.

Points are drawn by a seeded Latin hypercube over the table's box (length on a log scale)
and pushed off the grid in every voltage axis (``margin`` of a cell from any node); half of
them also take an off-grid length. A small share sits exactly on grid nodes: there the
table must reproduce a direct operating-point run to simulator precision, which checks the
sweep mechanics independently of interpolation.

Each point becomes its own device instance with its own sources in a chunk netlist: one
operating-point analysis evaluates all of them, then one noise analysis per instance gives
its drain noise spectrum. The reference values go through the same derivation as the table
(``ngspice.derive_dc`` and the noise fit), so differences measure the table and its
interpolation, not the formulas (those were checked against AC analysis separately).

Acceptance follows the legacy validator's structure: per quantity at least ``min_points``
points, at least ``min_coverage`` with a finite table value and reference, at least
``min_pass`` of those within ``rtol * |ref| + atol``, at least ``min_offgrid`` of the points
off the grid, and no extrapolation. id also passes a point within ID_GATE_REFERRED_V of gate
voltage (|error| / gm_ref); the plain rate is reported beside it. A separate sizing check
compares id at the reference's gm/ID (see sizing_check). The table is read with reader E
unless another is asked for. The tolerances in DEFAULT_TOLERANCES are proposals.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from . import schema
from .ngspice import (OPVARS, NgspiceConfig, _unwrap, derive_dc, opvar_prefix, spiceinit_text,
                      white_without_rg)
from .noisefit import fit_noise
from .rawfile import read_raw
from .table import LookupTable

# (rtol, atol) per quantity. Proposals only: Mohamed sets the final values.
DEFAULT_TOLERANCES = {
    "id": (0.01, 1e-12), "ig": (0.05, 1e-15),
    "gm": (0.02, 1e-11), "gds": (0.05, 1e-11), "gmb": (0.03, 1e-11),
    **{c: (0.02, 2e-17) for c in schema.CAPACITANCES},
    "rg": (0.01, 1e-3), "rs": (0.01, 1e-3), "rd": (0.01, 1e-3),
    "vth": (0.005, 1e-4), "vdsat": (0.02, 1e-3),
    "sth": (0.03, 1e-27), "sfl": (0.05, 1e-28),
}
CRITERIA = {"min_points": 20, "min_coverage": 0.98, "min_pass": 0.95, "min_offgrid": 0.25}
# Capacitances: the absolute tolerance is at least this share of the local |cgg|, so that small
# entries (cds, csd) are judged against the matrix scale, which also scales with W.
CAP_ATOL_REL_CGG = 0.005
# On-grid points must reproduce a direct operating point: rtol here, with atol 1e-3 of the
# quantity's tolerance, or a fixed ON_GRID_CURRENT_ATOL for the currents id and ig: one abstol
# (1e-12 A) for the table and one for the reference. The table's DC sweep accepts a solution
# within abstol of a branch current, a direct operating point does not need to: at the two IHP
# points that failed 1e-13 A, the sweep differed from the direct point by 9.9e-13 and 6.9e-13 A
# at abstol 1e-12 and by under 1e-21 A at 1e-15 (2026-12-25). Was 10 x abstol, then 1e-13.
ON_GRID_RTOL = 1e-6
ON_GRID_CURRENT_ATOL = 2e-12
# id: a point also passes if |id_table - id_ref| / gm_ref <= this (gm_ref > 0).
ID_GATE_REFERRED_V = 1e-3
# Sizing check: at each off-grid point with id_ref, gm_ref > 0, solve the table's vgs for the
# reference gm/ID at the same l, vsb and vds, on the branch above the curve's gm/ID peak, and
# compare id there with id_ref. Gated only in saturation (vds >= vdsat_ref), where id_ref >
# id_floor and where the target is at most peak_fraction of the peak; the peak is taken where
# id > id_floor only (id crosses zero at low vgs; below the floor gate leakage keeps gm/ID low,
# so such references lie below the peak, off the branch solved for). Points with no solution
# count as misses.
SIZING = {"rtol": 0.01, "peak_fraction": 0.8, "id_floor": 1e-9, "vgs_step": 1e-2, "bisection_steps": 30,
          "gate": "saturation (vds >= vdsat_ref), id_ref > id_floor and target <= peak_fraction * peak",
          "branch": "first crossing above the gm/ID peak", "no_solution": "miss",
          "min_pass": CRITERIA["min_pass"], "min_points": CRITERIA["min_points"]}


def protocol() -> dict:
    """Everything that fixes a holdout verdict except the seed; hashed into every report."""
    from .interp import AUTO, AUTO_DEFAULT, DEFAULT_READER, reader_spec

    return {"tolerances": {k: list(v) for k, v in sorted(DEFAULT_TOLERANCES.items())},
            "criteria": dict(CRITERIA), "cap_atol_rel_cgg": CAP_ATOL_REL_CGG, "on_grid_rtol": ON_GRID_RTOL,
            "on_grid_current_atol": ON_GRID_CURRENT_ATOL,
            "id_gate_referred": {"v": ID_GATE_REFERRED_V,
                                 "rule": "pass if within rtol*|ref| + atol, or |id_t - id_ref| / gm_ref <= v "
                                         "with gm_ref > 0; the plain rate is reported"},
            "sizing": dict(SIZING), "reader": reader_spec(DEFAULT_READER),
            "auto": {k: list(v) for k, v in sorted(AUTO.items())}, "auto_default": list(AUTO_DEFAULT),
            "sampling": {"on_grid_fraction": 0.1, "margin": 0.15},
            # The table-side rules that decide which points are compared at all.
            "noise": {"max_residual": NgspiceConfig.noise_max_residual,
                      "min_white_dominance": NgspiceConfig.noise_min_white, "min_band_points": 6,
                      "band_rule": "fmax >= 10 * fknee_fit where the band was truncated"},
            "ok": "required quantities finite; optional ones (ig, vth, vdsat) never void ok"}


def protocol_hash() -> str:
    import hashlib

    return hashlib.sha256(json.dumps(protocol(), sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------- sampling
def sample_points(axes: dict, n: int, seed: int = 0, on_grid_fraction: float = 0.1,
                  margin: float = 0.15) -> dict:
    """Return {"l", "vsb", "vds", "vgs", "on_grid", "l_on_grid"} arrays of length n."""
    rng = np.random.default_rng(seed)
    n_on = int(round(n * on_grid_fraction))
    n_off = n - n_on
    out = {a: np.empty(n) for a in schema.AXES}
    for a in schema.AXES:
        ax = np.asarray(axes[a], float)
        coord = np.log(ax) if a == "l" else ax
        cells = len(ax) - 1
        # Latin hypercube in continuous index space [0, cells).
        u = (rng.permutation(n_off) + rng.random(n_off)) / n_off * cells
        idx = np.minimum(np.floor(u).astype(int), cells - 1)
        frac = margin + (u - idx) * (1 - 2 * margin)
        val = coord[idx] + frac * (coord[idx + 1] - coord[idx])
        out[a][:n_off] = np.exp(val) if a == "l" else val
        nodes = rng.integers(0, len(ax), n_on)
        out[a][n_off:] = ax[nodes]
    # Half the off-grid points keep an on-grid length, to separate the length interpolation error.
    l_nodes = np.asarray(axes["l"], float)
    half = rng.permutation(n_off)[: n_off // 2]
    out["l"][half] = l_nodes[rng.integers(0, len(l_nodes), half.size)]
    out["on_grid"] = np.zeros(n, bool)
    out["on_grid"][n_off:] = True
    out["l_on_grid"] = np.isin(out["l"], l_nodes)
    return out


# -------------------------------------------------------------------- netlist
def holdout_netlist(cfg: NgspiceConfig, pts: dict, idx: np.ndarray, chunk: int, noise: bool = True,
                    prefix: str = "holdout") -> str:
    s = cfg.sign
    nz = cfg.noise
    opts = " ".join(f"{k}={v:g}" for k, v in cfg.options.items())
    lines = [f"* Omni lookup-table holdout, chunk {chunk}: {cfg.device} ({cfg.polarity}), corner {cfg.corner}",
             f".lib {cfg.lib_file} {cfg.lib_section}", f".options {opts}", f".temp {cfg.temperature_c:g}"]
    vecs = []
    for j, k in enumerate(idx):
        inst = {"w": cfg.w, "l": float(pts["l"][k]), **cfg.instance}
        inst_txt = " ".join(f"{a}={v:.12g}" if isinstance(v, float) else f"{a}={v}" for a, v in inst.items())
        lines += [
            f"Vg{j} g{j} 0 dc {s * pts['vgs'][k]:.12g} ac 1",
            f"Vd{j} d{j} 0 dc {s * pts['vds'][k]:.12g}",
            f"Vb{j} b{j} 0 dc {-s * pts['vsb'][k]:.12g}",
            f"XM{j} d{j} g{j} 0 b{j} {cfg.device} {inst_txt}",
            f"H{j} nid{j} 0 Vd{j} 1",
        ]
        pre = opvar_prefix(cfg, f"xm{j}")
        vecs.append(" ".join([f"i(vd{j})", f"i(vg{j})"] + [f"{pre}[{q}]" for q in OPVARS[cfg.model_family]]))
    lines += [".control", "set filetype=binary", "set numdgt=15", "set wr_singlescale", "set appendwrite"]
    for j in range(len(idx) if noise else 0):
        lines += [f"noise v(nid{j}) Vg{j} dec {nz['points_per_decade']} {nz['fstart']:g} {nz['fstop']:g}",
                  "setplot noise1", f"let tag = frequency*0 + {j}",
                  f"wrdata {prefix}_noise_C{chunk}.txt onoise_spectrum tag", "destroy all"]
    # One save line per instance: ngspice refuses a save with too many arguments; saves accumulate.
    lines += ["save " + v for v in vecs]
    lines += ["op", f"write {prefix}_op_C{chunk}.raw", "quit", ".endc", ".end", ""]
    return "\n".join(lines)


def _run_chunk(cfg: NgspiceConfig, workdir: Path, pts: dict, idx: np.ndarray, chunk: int,
               noise: bool = True, prefix: str = "holdout") -> dict:
    name = f"{prefix}_C{chunk}.cir"
    (workdir / name).write_text(holdout_netlist(cfg, pts, idx, chunk, noise, prefix), encoding="utf-8",
                                newline="\n")
    for old in (workdir / f"{prefix}_noise_C{chunk}.txt", workdir / f"{prefix}_op_C{chunk}.raw"):
        if old.exists():
            old.unlink()
    sub = {"workdir": shlex.quote(cfg.sim_path(workdir)), "netlist": shlex.quote(name),
           "log": shlex.quote(f"{prefix}_C{chunk}.log")}
    t0 = time.perf_counter()
    proc = subprocess.run([p.format(**sub) for p in cfg.command], capture_output=True, text=True,
                          timeout=cfg.timeout_s)
    return {"chunk": chunk, "returncode": proc.returncode, "seconds": round(time.perf_counter() - t0, 2)}


def simulate(cfg: NgspiceConfig, workdir: str | Path, pts: dict, chunk_size: int = 40,
             skip_run: bool = False, noise: bool = True, prefix: str = "holdout") -> dict:
    """Reference values (schema quantities plus native sid/fknee) at the sample points."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / ".spiceinit").write_text(spiceinit_text(cfg), encoding="utf-8", newline="\n")
    n = len(pts["l"])
    chunks = [np.arange(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
    runs = []
    if not skip_run:
        with cf.ThreadPoolExecutor(max_workers=max(1, cfg.jobs)) as pool:
            futs = [pool.submit(_run_chunk, cfg, workdir, pts, idx, c, noise, prefix)
                    for c, idx in enumerate(chunks)]
            runs = sorted((f.result() for f in futs), key=lambda r: r["chunk"])
    ops = {q: np.full(n, np.nan) for q in OPVARS[cfg.model_family]}
    i_vd, i_vg = np.full(n, np.nan), np.full(n, np.nan)
    freqs, spectra = None, None
    for c, idx in enumerate(chunks):
        raw = workdir / f"{prefix}_op_C{c}.raw"
        if raw.exists():
            vec = {_unwrap(k): v for k, v in read_raw(raw)[0]["data"].items()}
            for j, k in enumerate(idx):
                pre = opvar_prefix(cfg, f"xm{j}")
                for q in ops:
                    ops[q][k] = vec[f"{pre}[{q}]"][0]
                i_vd[k], i_vg[k] = vec[f"i(vd{j})"][0], vec[f"i(vg{j})"][0]
        txt = workdir / f"{prefix}_noise_C{c}.txt"
        if txt.exists():
            rows = np.loadtxt(txt, ndmin=2)
            tags = np.rint(rows[:, 2]).astype(int)
            if freqs is None:
                freqs = rows[tags == tags[0], 0]
                spectra = np.full((n, freqs.size), np.nan)
            for j, k in enumerate(idx):
                sel = rows[tags == j]
                if sel.shape[0] == freqs.size:
                    spectra[k] = sel[:, 1] ** 2
    ref = derive_dc(cfg, ops, i_vd, i_vg)
    if spectra is not None and freqs.size >= 4:
        sfl, sth_rg, af, resid, s2 = fit_noise(freqs, spectra, max_residual=cfg.noise_max_residual)
        ref["sth"] = white_without_rg(cfg, sth_rg, ref["rg"], ref["gm"])
        ref["sfl"], ref["af"], ref["noise_residual"] = sfl, af, resid
    else:
        for q in ("sth", "sfl", "af", "noise_residual"):
            ref[q] = np.full(n, np.nan)
    ref["sid"], ref["fknee"] = ops["sid"], ops["fknee"]
    ref["_runs"] = runs
    return ref


# --------------------------------------------------------------------- compare
def region_labels(ref: dict) -> np.ndarray:
    """off (id < 1 nA), weak (gm/id >= 20 /V), moderate (10..20), strong (< 10)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        gmid = ref["gm"] / ref["id"]
    lab = np.where(gmid >= 20, "weak", np.where(gmid >= 10, "moderate", "strong")).astype(object)
    lab[~(ref["id"] > 1e-9)] = "off"
    return lab


def compare(table: LookupTable, pts: dict, ref: dict, tolerances: dict | None = None,
            criteria: dict | None = None, method: str = "auto", current_atol: float | None = None,
            reader: str | None = None) -> dict:
    """Score the table against the reference at the holdout points. Overriding tolerances,
    criteria, method, reader or the on-grid current allowance drops the protocol hash."""
    from .interp import DEFAULT_READER

    reader = reader or DEFAULT_READER
    default = (tolerances is None and criteria is None and current_atol is None and method == "auto"
               and reader == DEFAULT_READER)
    cur_atol = ON_GRID_CURRENT_ATOL if current_atol is None else float(current_atol)
    tol = dict(DEFAULT_TOLERANCES, **(tolerances or {}))
    crit = dict(CRITERIA, **(criteria or {}))
    regions = region_labels(ref)
    sat = np.where(pts["vds"] >= ref["vdsat"], "sat", "triode")
    n = len(pts["l"])
    offgrid_share = float(np.mean(~pts["on_grid"]))
    report = {"n_points": n, "offgrid_share": offgrid_share, "method": method, "reader": reader, "criteria": crit,
              "protocol_sha256": protocol_hash() if default else None,
              "tolerances": {k: list(v) for k, v in tol.items()}, "quantities": {}, "on_grid": {}}
    inside = np.ones(n, bool)
    for a in schema.AXES:
        ax = table.axes[a]
        inside &= (pts[a] >= ax[0]) & (pts[a] <= ax[-1])
    report["extrapolated_points"] = int((~inside).sum())
    overall = report["extrapolated_points"] == 0 and offgrid_share >= crit["min_offgrid"]
    for name in table.data:
        if name in schema.MASKS or name not in ref or name not in tol:
            continue
        got = table.lookup(name, pts["l"], pts["vsb"], pts["vds"], pts["vgs"], method=method, reader=reader)
        r = np.asarray(ref[name], float)
        rtol, atol = tol[name]
        atol_v = np.full(n, float(atol))
        if name in schema.CAPACITANCES:
            atol_v = np.maximum(atol_v, CAP_ATOL_REL_CGG * np.abs(np.asarray(ref["cgg"], float)))
        valid = np.isfinite(r)
        covered = valid & np.isfinite(got)
        err = np.abs(got - r)
        ok = covered & (err <= rtol * np.abs(r) + atol_v)
        ok_plain = ok
        if name == "id" and "gm" in ref:
            gmr = np.asarray(ref["gm"], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                ok = ok | (covered & (gmr > 0) & (err / gmr <= ID_GATE_REFERRED_V))
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = err / np.abs(r)
        off = ~pts["on_grid"]
        n_valid = int((valid & off).sum())
        cov = float(covered[off].sum() / max(1, n_valid))
        pas = float(ok[off & covered].mean()) if (off & covered).any() else 0.0
        q = {"n": n_valid, "coverage": cov, "pass": pas,
             **({"pass_plain": float(ok_plain[off & covered].mean()) if (off & covered).any() else 0.0}
                if ok_plain is not ok else {}),
             "median_rel": _pct(rel[off & covered], 50), "p95_rel": _pct(rel[off & covered], 95),
             "max_rel": _pct(rel[off & covered], 100), "by_region": {}, "worst": []}
        for reg in ("off", "weak", "moderate", "strong"):
            for vr in ("triode", "sat"):
                sel = off & covered & (regions == reg) & (sat == vr)
                if sel.any():
                    q["by_region"][f"{reg}/{vr}"] = {"n": int(sel.sum()), "pass": float(ok[sel].mean()),
                                                     "p95_rel": _pct(rel[sel], 95)}
                    if ok_plain is not ok:
                        q["by_region"][f"{reg}/{vr}"]["pass_plain"] = float(ok_plain[sel].mean())
        bad = np.flatnonzero(off & covered & ~ok)
        bad = bad[np.argsort(-rel[bad])][:5]
        q["worst"] = [{"l": float(pts["l"][k]), "vsb": float(pts["vsb"][k]), "vds": float(pts["vds"][k]),
                       "vgs": float(pts["vgs"][k]), "table": float(got[k]), "ref": float(r[k]),
                       "rel": float(rel[k]), "region": str(regions[k])} for k in bad]
        on = pts["on_grid"] & covered
        og_atol = cur_atol if name in ("id", "ig") else 1e-3 * atol
        og_bad = on & ~(err <= ON_GRID_RTOL * np.abs(r) + og_atol)
        og_ok = not bool(og_bad.any())
        if on.any():
            report["on_grid"][name] = {"n": int(on.sum()), "max_rel": _pct(rel[on], 100),
                                       "max_abs": float(np.max(err[on])), "atol": og_atol, "pass": og_ok,
                                       "failed": [{"l": float(pts["l"][k]), "vsb": float(pts["vsb"][k]),
                                                   "vds": float(pts["vds"][k]), "vgs": float(pts["vgs"][k]),
                                                   "table": float(got[k]), "ref": float(r[k]),
                                                   "abs": float(err[k])} for k in np.flatnonzero(og_bad)]}
        q["accepted"] = bool(n_valid >= crit["min_points"] and cov >= crit["min_coverage"]
                             and pas >= crit["min_pass"] and og_ok)
        overall &= q["accepted"]
        report["quantities"][name] = q
    if all(k in ref for k in ("id", "gm", "vdsat")) and "id" in table.data and "gm" in table.data:
        report["sizing"] = sizing_check(table, pts, ref, reader=reader, method=method)
        overall &= report["sizing"]["accepted"]
    report["accepted"] = bool(overall)
    return report


def sizing_check(table: LookupTable, pts: dict, ref: dict, reader: str | None = None,
                 method: str = "auto", details: bool = False) -> dict:
    """id at the reference's gm/ID: see SIZING. Off-grid points only. With details, the result
    also holds per-point arrays under "points" (not JSON-serializable)."""
    p = SIZING
    look = lambda name, *a: table.lookup(name, *a, method=method, **({"reader": reader} if reader else {}))
    idr, gmr = np.asarray(ref["id"], float), np.asarray(ref["gm"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        target = gmr / idr
    off = ~np.asarray(pts["on_grid"], bool)
    has = off & (idr > 0) & (gmr > 0) & np.isfinite(target)
    with np.errstate(invalid="ignore"):
        sat = np.asarray(pts["vds"], float) >= np.asarray(ref["vdsat"], float)
    vg = np.asarray(table.axes["vgs"], float)
    grid = np.arange(vg[0], vg[-1], p["vgs_step"])
    grid = np.append(grid[grid < vg[-1] - 1e-12], vg[-1])
    idx = np.flatnonzero(has)
    m = idx.size
    peak = np.full(pts["l"].shape, np.nan)
    vstar = np.full(pts["l"].shape, np.nan)
    id_t = np.full(pts["l"].shape, np.nan)
    if m:
        at = lambda a: np.asarray(pts[a], float)[idx][:, None]
        args = (at("l"), at("vsb"), at("vds"), grid[None, :])
        i_c, g_c = look("id", *args), look("gm", *args)
        with np.errstate(divide="ignore", invalid="ignore"):
            gmid = np.where(i_c > p["id_floor"], g_c / i_c, np.nan)
        anyv = np.any(np.isfinite(gmid), axis=1)
        kpk = np.argmax(np.where(np.isfinite(gmid), gmid, -np.inf), axis=1)
        pk = np.where(anyv, gmid[np.arange(m), kpk], np.nan)
        peak[idx] = pk
        g = target[idx]
        col = np.arange(grid.size)[None, :]
        with np.errstate(invalid="ignore"):
            cross = (col > kpk[:, None]) & (gmid <= g[:, None])
        j = np.argmax(cross, axis=1)
        found = anyv & cross.any(axis=1) & (g <= pk)
        jm = np.maximum(j - 1, 0)
        with np.errstate(invalid="ignore"):
            found &= np.isfinite(gmid[np.arange(m), jm]) & (gmid[np.arange(m), jm] > g)
        if found.any():
            k = np.flatnonzero(found)
            lo, hi = grid[jm[k]], grid[j[k]]
            sub = tuple(np.asarray(pts[a], float)[idx[k]] for a in ("l", "vsb", "vds"))
            for _ in range(p["bisection_steps"]):
                mid = 0.5 * (lo + hi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = look("gm", *sub, mid) / look("id", *sub, mid) - g[k]
                above = f > 0
                lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
            v = 0.5 * (lo + hi)
            vstar[idx[k]] = v
            id_t[idx[k]] = look("id", *sub, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(id_t - idr) / idr
        gated = (has & sat & (idr > p["id_floor"]) & np.isfinite(peak)
                 & (target <= p["peak_fraction"] * peak))
    solved = np.isfinite(id_t)
    ok = solved & (rel <= p["rtol"])
    ng = int(gated.sum())
    pas = float(ok[gated].mean()) if ng else 0.0
    ungated = has & ~gated
    regions = region_labels(ref)
    out = {"n_target": int(has.sum()), "n_gated": ng, "pass": pas,
           "no_solution_gated": int((gated & ~solved).sum()),
           "p95_rel_gated": _pct(rel[gated & solved], 95), "max_rel_gated": _pct(rel[gated & solved], 100),
           "ungated": {"n": int(ungated.sum()), "solved": int((ungated & solved).sum()),
                       "pass_of_solved": float(ok[ungated & solved].mean()) if (ungated & solved).any() else None,
                       "triode": int((ungated & ~sat).sum()),
                       "below_id_floor": int((ungated & sat & ~(idr > p["id_floor"])).sum()),
                       "above_peak_fraction": int((ungated & sat & (idr > p["id_floor"]) & np.isfinite(peak)).sum()),
                       "no_peak": int((has & ~np.isfinite(peak)).sum())},
           "by_region": {}, "worst": []}
    for reg in ("off", "weak", "moderate", "strong"):
        sel = gated & (regions == reg)
        if sel.any():
            out["by_region"][reg] = {"n": int(sel.sum()), "pass": float(ok[sel].mean()),
                                     "no_solution": int((sel & ~solved).sum())}
    bad = np.flatnonzero(gated & ~ok)
    bad = bad[np.argsort(-np.where(np.isfinite(rel[bad]), rel[bad], np.inf))][:5]
    out["worst"] = [{"l": float(pts["l"][k]), "vsb": float(pts["vsb"][k]), "vds": float(pts["vds"][k]),
                     "vgs_ref": float(pts["vgs"][k]), "vgs_table": float(vstar[k]), "gmid_ref": float(target[k]),
                     "peak": float(peak[k]), "id_table": float(id_t[k]), "id_ref": float(idr[k]),
                     "rel": float(rel[k]), "region": str(regions[k])} for k in bad]
    out["accepted"] = bool(ng >= p["min_points"] and pas >= p["min_pass"])
    if details:
        out["points"] = {"gated": gated, "solved": solved, "ok": ok, "rel": rel, "vgs_table": vstar,
                         "peak": peak, "target": target, "id_table": id_t}
    return out


def _pct(x: np.ndarray, p: float) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else None


def format_report(rep: dict) -> str:
    lines = [f"holdout: {rep['n_points']} points, off-grid share {rep['offgrid_share']:.2f}, "
             f"extrapolated {rep['extrapolated_points']}, reader {rep.get('reader', 'A')}, method {rep['method']}",
             f"{'qty':6s} {'n':>4s} {'cover':>6s} {'pass':>6s} {'med rel':>9s} {'p95 rel':>9s} "
             f"{'max rel':>9s} {'on-grid max rel':>16s}  verdict"]
    for name, q in rep["quantities"].items():
        og = rep["on_grid"].get(name, {}).get("max_rel")
        f = lambda v: "      n/a" if v is None else f"{v:9.2e}"
        lines.append(f"{name:6s} {q['n']:4d} {q['coverage']:6.3f} {q['pass']:6.3f} {f(q['median_rel'])} "
                     f"{f(q['p95_rel'])} {f(q['max_rel'])} {f(og):>16s}  "
                     f"{'ACCEPT' if q['accepted'] else 'REJECT'}")
    q = rep["quantities"].get("id", {})
    if "pass_plain" in q:
        lines.append(f"id: pass {q['pass']:.3f} with the {ID_GATE_REFERRED_V * 1e3:g} mV gate-referred rule, "
                     f"plain 1 % rule {q['pass_plain']:.3f}; by region (rule / plain): " + "; ".join(
                         f"{k} {v['pass']:.3f} / {v['pass_plain']:.3f} (n {v['n']})" for k, v in q["by_region"].items()))
    sz = rep.get("sizing")
    if sz:
        u = sz["ungated"]
        lines.append(f"sizing (id at fixed gm/ID, {SIZING['rtol']:.0%}): gated {sz['n_gated']}, pass {sz['pass']:.3f}, "
                     f"no solution {sz['no_solution_gated']}, p95 {sz['p95_rel_gated']}  "
                     f"{'ACCEPT' if sz['accepted'] else 'REJECT'}; not gated {u['n']} (triode {u['triode']}, "
                     f"id_ref <= {SIZING['id_floor']:g} A {u['below_id_floor']}, "
                     f"above {SIZING['peak_fraction']} of peak {u['above_peak_fraction']}, no peak {u['no_peak']}), "
                     f"pass of solved {u['pass_of_solved']}")
    bad_og = [k for k, v in rep["on_grid"].items() if not v.get("pass", True)]
    if bad_og:
        lines.append("on-grid gate failed: " + ", ".join(bad_og))
    lines.append(f"overall: {'ACCEPT' if rep['accepted'] else 'REJECT'} (tolerances are proposals; "
                 f"protocol {str(rep.get('protocol_sha256'))[:12]})")
    return "\n".join(lines)


def validate(cfg: NgspiceConfig, table: LookupTable, workdir: str | Path, n: int = 400, seed: int = 4,
             chunk_size: int = 40, skip_run: bool = False, table_sha256: str | None = None, **kw) -> dict:
    pts = sample_points(table.axes, n, seed)
    ref = simulate(cfg, workdir, pts, chunk_size, skip_run)
    rep = compare(table, pts, ref, **kw)
    rep["seed"] = seed
    rep["runs"] = ref.pop("_runs")
    rep["table"] = {"device": table.meta["device"], "created": table.meta.get("created"),
                    "corner": table.meta["corner"], "sha256": table_sha256}
    np.savez_compressed(Path(workdir) / "holdout_points.npz", **{k: np.asarray(v) for k, v in pts.items()},
                        **{f"ref_{k}": np.asarray(v) for k, v in ref.items()})
    (Path(workdir) / "holdout_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


# ----------------------------------------------------------- derivative check
def derivative_check(cfg: NgspiceConfig, workdir: str | Path, n: int = 24, seed: int = 1, h: float = 1e-3,
                     skip_run: bool = False) -> dict:
    """Compare gm, gds and gmb with central differences of the pin current id (step h in V).

    Independent of the table: it checks the n-equivalent sign convention and the claim that
    the model's gm, gds and gmb are derivatives of the stored id, for either polarity. Points
    are a Latin hypercube over vgs 0.1..1.15, vds 0.05..1.15, vsb 0.05..0.75 and the
    configured lengths, so weak inversion is included.
    """
    rng = np.random.default_rng(seed)
    lhs = lambda lo, hi: lo + (rng.permutation(n) + rng.random(n)) / n * (hi - lo)
    base = {"vgs": lhs(0.1, 1.15), "vds": lhs(0.05, 1.15), "vsb": lhs(0.05, 0.75),
            "l": np.asarray(cfg.l, float)[rng.integers(0, len(cfg.l), n)]}
    shifts = [("", 0.0), ("vgs", h), ("vgs", -h), ("vds", h), ("vds", -h), ("vsb", h), ("vsb", -h)]
    pts = {a: np.concatenate([base[a] + (d if a == ax else 0.0) for ax, d in shifts]) for a in schema.AXES}
    ref = simulate(cfg, workdir, pts, chunk_size=7 * 8, skip_run=skip_run, noise=False, prefix="deriv")
    idv = ref["id"].reshape(len(shifts), n)
    fd = {"gm": (idv[1] - idv[2]) / (2 * h), "gds": (idv[3] - idv[4]) / (2 * h),
          "gmb": -(idv[5] - idv[6]) / (2 * h)}
    out = {"n": n, "h_v": h, "options": dict(cfg.options), "polarity": cfg.polarity, "quantities": {}}
    for q, f in fd.items():
        model = ref[q][:n]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(f - model) / np.abs(model)
        out["quantities"][q] = {
            "median_rel": _pct(rel, 50), "max_rel": _pct(rel, 100),
            "sign_agree": int(np.sum(np.sign(f) == np.sign(model))),
            "points": [{"l": float(base["l"][k]), "vgs": float(base["vgs"][k]), "vds": float(base["vds"][k]),
                        "vsb": float(base["vsb"][k]), "id": float(idv[0][k]), "model": float(model[k]),
                        "fd": float(f[k]), "rel": float(rel[k])} for k in range(n)],
        }
    (Path(workdir) / "derivative_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
