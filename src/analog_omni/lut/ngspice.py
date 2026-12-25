"""Build a lookup table with ngspice (OSDI models such as PSP103 compiled by OpenVAF).

One netlist per channel length. Inside it, for each vsb a nested DC sweep (vgs inner,
vds outer) saves the device's operating-point quantities to a binary raw file, and a
control-language loop runs one noise analysis per (vds, vgs) point, appending the drain
short-circuit noise spectrum to a text file with a point tag. Python then converts the
results to the schema: n-equivalent signs, the terminal capacitance matrix, the noise fit.

The simulator may run elsewhere (for example in WSL): ``command`` is a template whose
{workdir}, {netlist} and {log} fields receive simulator-side paths, mapped from local paths
through ``path_map``.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as _dt
import hashlib
import shlex
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import __version__
from . import schema
from .noisefit import fit_noise, noise_quality
from .rawfile import read_raw
from .table import LookupTable

BOLTZMANN = 1.380649e-23

# Operating-point quantities read from the model, per model family.
OPVARS = {
    "psp103": [
        "ids", "ide", "ige", "gm", "gds", "gmb",
        "cdd", "cdg", "cds", "cgd", "cgg", "cgs", "csd", "csg", "css",
        "cgsol", "cgdol", "lp_cgbov", "cjd", "cjs",
        "rg", "lp_rse", "lp_rde", "vth", "vdss", "sid", "sfl", "fknee",
    ],
}

# Pin-view terminal capacitances (internal gate, schema convention) from PSP103 op quantities.
# Confirmed against AC analysis in ngspice 47 (all 9 entries within 9e-9 of C_gg once the
# first-order gate-resistance term is accounted for).
PSP103_CAPS = {
    "cgg": ("cgg", "cgsol", "cgdol", "lp_cgbov"),
    "cgd": ("cgd", "cgdol"),
    "cgs": ("cgs", "cgsol"),
    "cdg": ("cdg", "cgdol"),
    "cdd": ("cdd", "cgdol", "cjd"),
    "cds": ("cds",),
    "csg": ("csg", "cgsol"),
    "csd": ("csd",),
    "css": ("css", "cgsol", "cjs"),
}


def sweep(spec) -> np.ndarray:
    """Values of a [start, stop, step] sweep, or an explicit list."""
    if isinstance(spec, dict):
        start, stop, step = spec["start"], spec["stop"], spec["step"]
    elif len(spec) == 3 and not isinstance(spec[0], (list, tuple)):
        start, stop, step = spec
    else:
        raise ValueError(f"bad sweep {spec!r}")
    n = int(round((stop - start) / step)) + 1
    vals = start + step * np.arange(n)
    if abs(vals[-1] - stop) > 1e-9 * max(1.0, abs(stop)):
        raise ValueError(f"sweep {spec!r} does not land on its stop value")
    return np.round(vals, 12)


@dataclass
class NgspiceConfig:
    device: str
    polarity: str
    pdk: str
    corner: str
    lib_file: str
    lib_section: str
    l: list[float]
    vsb: list[float]
    vds: list[float]
    vgs: list[float]
    command: list[str]
    temperature_c: float = 27.0
    w: float = 1e-6
    instance: dict = field(default_factory=dict)
    opvar_prefix: str = "@n.{inst}.n{device}"
    model_family: str = "psp103"
    spiceinit: list[str] = field(default_factory=list)
    path_map: list[list[str]] = field(default_factory=list)
    # abstol 1e-12 (the SPICE default): with 1e-15, IHP sg13_lv_pmos at L = 10 um failed to converge at
    # scattered biases and hung in ngspice's transient-op fallback (2026-12-25); gmin stays 1e-15 so that
    # it does not leak into sub-pA drain currents.
    options: dict = field(default_factory=lambda: {"gmin": 1e-15, "reltol": 1e-6, "abstol": 1e-12, "vntol": 1e-9})
    noise: dict = field(default_factory=lambda: {"fstart": 1.0, "fstop": 1e9, "points_per_decade": 1})
    noise_max_residual: float = 1e-3
    noise_min_white: float = 0.5
    jobs: int = 4
    timeout_s: float = 3600.0
    pdk_revision: str = ""
    pdk_licence: str = ""
    confidential: bool = False
    simulator: dict = field(default_factory=lambda: {"name": "ngspice"})
    model: dict = field(default_factory=dict)

    @classmethod
    def from_toml(cls, path: str | Path, **overrides) -> "NgspiceConfig":
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        grid = raw.pop("grid")
        cfg = dict(raw)
        cfg["l"] = [float(x) for x in grid["l"]]
        for axis in ("vsb", "vds", "vgs"):
            cfg[axis] = [float(x) for x in sweep(grid[axis])]
        cfg.update(overrides)
        return cls(**cfg)

    @property
    def sign(self) -> int:
        if self.polarity not in ("n", "p"):
            raise ValueError("polarity must be 'n' or 'p'")
        return 1 if self.polarity == "n" else -1

    def sim_path(self, local: Path) -> str:
        text = str(Path(local).resolve()).replace("\\", "/")
        for src, dst in self.path_map:
            src_n = src.replace("\\", "/")
            if text.lower().startswith(src_n.lower()):
                return dst + text[len(src_n):]
        return text


# ---------------------------------------------------------------------- netlist
def _uniform(values: list[float], name: str) -> tuple[float, float, float]:
    v = np.asarray(values)
    if v.size < 2:
        raise ValueError(f"{name} needs at least 2 points for a DC sweep")
    steps = np.diff(v)
    if not np.allclose(steps, steps[0], rtol=0, atol=1e-9):
        raise ValueError(f"{name} must be uniform for the ngspice DC sweep")
    return float(v[0]), float(v[-1]), float(steps[0])


def netlist(cfg: NgspiceConfig, il: int) -> str:
    s = cfg.sign
    dev = cfg.device
    pre = opvar_prefix(cfg)
    g0, g1, gs = _uniform(cfg.vgs, "vgs")
    d0, d1, ds = _uniform(cfg.vds, "vds")
    nvgs, nvds = len(cfg.vgs), len(cfg.vds)
    inst = {"w": cfg.w, "l": cfg.l[il], **cfg.instance}
    inst_txt = " ".join(f"{k}={v:.12g}" if isinstance(v, float) else f"{k}={v}" for k, v in inst.items())
    opts = " ".join(f"{k}={v:g}" for k, v in cfg.options.items())
    vecs = ["v(g)", "v(d)", "v(s)", "v(b)", "i(vd)", "i(vg)", "i(vs)", "i(vb)"]
    vecs += [f"{pre}[{q}]" for q in OPVARS[cfg.model_family]]
    nz = cfg.noise
    lines = [
        f"* Omni lookup table: {dev} ({cfg.polarity}), corner {cfg.corner}, L index {il}, l = {cfg.l[il]:.6g} m",
        f".lib {cfg.lib_file} {cfg.lib_section}",
        f".options {opts}",
        f".temp {cfg.temperature_c:g}",
        "Vg g 0 dc 0 ac 1",
        "Vd d 0 dc 0",
        "Vs s 0 dc 0",
        "Vb b 0 dc 0",
        f"XM1 d g s b {dev} {inst_txt}",
        "H1 nid 0 Vd 1",
        ".control",
        "set filetype=binary",
        "set numdgt=15",
        "set appendwrite",
        "set wr_singlescale",
    ]
    # Noise loops come first: a `save` list would also restrict the noise analysis's vectors.
    dc_lines = ["save " + " ".join(vecs)]
    for k, vsb in enumerate(cfg.vsb):
        dc_lines += [
            f"alter Vb dc = {-s * vsb:.12g}",
            f"dc Vg {s * g0:.12g} {s * g1:.12g} {s * gs:.12g} Vd {s * d0:.12g} {s * d1:.12g} {s * ds:.12g}",
            f"write dc_L{il}_V{k}.raw " + " ".join(vecs),
            "destroy all",
        ]
    for k, vsb in enumerate(cfg.vsb):
        base = k * nvds * nvgs
        lines += [
            f"alter Vb dc = {-s * vsb:.12g}",
            "let jd = 0",
            f"while jd < {nvds}",
            f"  let vd = {s}*({d0:.12g} + {ds:.12g}*jd)",
            "  alter Vd dc = $&vd",
            "  let jg = 0",
            f"  while jg < {nvgs}",
            f"    let vg = {s}*({g0:.12g} + {gs:.12g}*jg)",
            "    alter Vg dc = $&vg",
            f"    let tagv = {base} + jd*{nvgs} + jg",
            f"    noise v(nid) Vg dec {nz['points_per_decade']} {nz['fstart']:g} {nz['fstop']:g}",
            "    setplot noise1",
            "    let tag = frequency*0 + const.tagv",
            f"    wrdata noise_L{il}.txt onoise_spectrum tag",
            "    destroy all",
            "    setplot const",
            "    let jg = jg + 1",
            "  end",
            "  let jd = jd + 1",
            "end",
        ]
    lines += dc_lines
    lines += ["quit", ".endc", ".end", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------- run
def _run_one(cfg: NgspiceConfig, workdir: Path, il: int) -> dict:
    name = f"lut_L{il}.cir"
    (workdir / name).write_text(netlist(cfg, il), encoding="utf-8", newline="\n")
    for old in list(workdir.glob(f"dc_L{il}_V*.raw")) + list(workdir.glob(f"noise_L{il}.txt")):
        old.unlink()
    log = f"lut_L{il}.log"
    sub = {"workdir": shlex.quote(cfg.sim_path(workdir)), "netlist": shlex.quote(name), "log": shlex.quote(log)}
    cmd = [part.format(**sub) for part in cfg.command]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.timeout_s)
    return {"l_index": il, "returncode": proc.returncode, "seconds": round(time.perf_counter() - t0, 2),
            "stderr": proc.stderr[-2000:]}


def spiceinit_text(cfg: NgspiceConfig) -> str:
    """The .spiceinit for a run: the configured lines plus one OpenMP thread per process.

    The generator runs one process per length in parallel. With ngspice's default of two
    OpenMP threads per process, parallel processes under WSL 1 ran about 60 times slower in
    total than one process alone (2026-12-25); with one thread each, 8 processes take 3.7
    times as long as one, for 8 times the work.
    """
    lines = list(cfg.spiceinit)
    if not any(ln.strip().startswith("set num_threads") for ln in lines):
        lines.append("set num_threads=1")
    return "\n".join(lines) + "\n"


def run(cfg: NgspiceConfig, workdir: str | Path) -> list[dict]:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / ".spiceinit").write_text(spiceinit_text(cfg), encoding="utf-8", newline="\n")
    with cf.ThreadPoolExecutor(max_workers=max(1, cfg.jobs)) as pool:
        futures = [pool.submit(_run_one, cfg, workdir, il) for il in range(len(cfg.l))]
        return sorted((f.result() for f in futures), key=lambda r: r["l_index"])


# -------------------------------------------------------------------- assemble
def _unwrap(name: str) -> str:
    """ngspice writes saved instance quantities as i(@dev[q]); return @dev[q], lower case."""
    name = name.lower()
    if len(name) > 3 and name[1] == "(" and name.endswith(")") and name[2] == "@":
        return name[2:-1]
    return name


def _get(vectors: dict, key: str) -> np.ndarray:
    return vectors[key.lower()]


DC_FIELDS = ("id", "ig", "gm", "gds", "gmb", *schema.CAPACITANCES, "rs", "rd", "rg", "vth", "vdsat")


def derive_dc(cfg: NgspiceConfig, ops: dict, i_vd: np.ndarray, i_vg: np.ndarray) -> dict:
    """Schema quantities from model op quantities and source currents (any array shape).

    Source currents flow from + to - through the source, so the current into the drain
    pin is -i(Vd); n-equivalent values multiply by the polarity sign. PSP103 reports
    ids, gm, gds and gmb already n-equivalent (positive for both polarities).
    """
    s = cfg.sign
    data: dict[str, np.ndarray] = {"id": -s * np.asarray(i_vd, float), "ig": -s * np.asarray(i_vg, float)}
    for q in ("gm", "gds", "gmb"):
        data[q] = np.array(ops[q], float)
    for cap, parts in PSP103_CAPS.items():
        data[cap] = sum(np.asarray(ops[p], float) for p in parts)
    data["rs"], data["rd"], data["rg"] = (np.array(ops[q], float) for q in ("lp_rse", "lp_rde", "rg"))
    data["vth"], data["vdsat"] = np.array(ops["vth"], float), np.array(ops["vdss"], float)
    return data


def white_without_rg(cfg: NgspiceConfig, sth_with_rg, rg, gm):
    """Remove the gate-resistance thermal noise referred to the drain, 4kT*rg*gm^2."""
    return sth_with_rg - 4.0 * BOLTZMANN * (cfg.temperature_c + 273.15) * rg * gm ** 2


def opvar_prefix(cfg: NgspiceConfig, inst: str = "xm1") -> str:
    return cfg.opvar_prefix.format(device=cfg.device, inst=inst).lower()


def assemble(cfg: NgspiceConfig, workdir: str | Path, runs: list[dict] | None = None) -> LookupTable:
    workdir = Path(workdir)
    s = cfg.sign
    pre = opvar_prefix(cfg)
    nl, nb, nd, ng = len(cfg.l), len(cfg.vsb), len(cfg.vds), len(cfg.vgs)
    shape = (nl, nb, nd, ng)
    ops = {q: np.full(shape, np.nan) for q in OPVARS[cfg.model_family]}
    pins = {k: np.full(shape, np.nan) for k in ("i(vd)", "i(vg)")}
    grid_err = 0.0
    problems: list[str] = []
    for il in range(nl):
        for k in range(nb):
            path = workdir / f"dc_L{il}_V{k}.raw"
            if not path.exists():
                problems.append(f"missing {path.name}")
                continue
            plot = read_raw(path)[0]
            vec = {_unwrap(n): v for n, v in plot["data"].items()}
            if len(vec["v(g)"]) != nd * ng:
                problems.append(f"{path.name}: {len(vec['v(g)'])} points, expected {nd * ng}")
                continue
            vg = (s * (_get(vec, "v(g)") - _get(vec, "v(s)"))).reshape(nd, ng)
            vdv = (s * (_get(vec, "v(d)") - _get(vec, "v(s)"))).reshape(nd, ng)
            vb = (s * (_get(vec, "v(s)") - _get(vec, "v(b)"))).reshape(nd, ng)
            grid_err = max(grid_err, float(np.max(np.abs(vg - np.asarray(cfg.vgs)[None, :]))),
                           float(np.max(np.abs(vdv - np.asarray(cfg.vds)[:, None]))),
                           float(np.max(np.abs(vb - cfg.vsb[k]))))
            for q in ops:
                ops[q][il, k] = _get(vec, f"{pre}[{q}]").reshape(nd, ng)
            for p in pins:
                pins[p][il, k] = _get(vec, p).reshape(nd, ng)
    if grid_err > 1e-9:
        problems.append(f"bias grid differs from the configured axes by up to {grid_err:.3g} V")
    for r in runs or []:
        if r.get("returncode"):
            problems.append(f"simulator run for L index {r['l_index']} exited with {r['returncode']}")
    for il in range(nl):
        log = workdir / f"lut_L{il}.log"
        if log.exists():
            text = log.read_text(encoding="latin-1")
            errors = [ln for ln in text.splitlines() if "error" in ln.lower()]
            if errors:
                problems.append(f"{log.name}: {len(errors)} error lines, first: {errors[0].strip()[:160]}")
            fallbacks = {k: text.count(k) for k in ("gmin stepping failed", "source stepping failed",
                                                     "Transient op started")}
            if any(fallbacks.values()):
                problems.append(f"{log.name}: convergence fallbacks {fallbacks}")

    data = derive_dc(cfg, ops, pins["i(vd)"], pins["i(vg)"])
    ok = np.ones(shape, dtype=bool)
    for name in DC_FIELDS:
        if schema.QUANTITIES.get(name, ("", True))[1]:  # optional quantities (ig, vth, vdsat) never void ok
            ok &= np.isfinite(data[name])

    # Noise: spectra tagged by point index within each length.
    freqs = None
    spectra = np.full((nl, nb * nd * ng, 0), np.nan)
    tagged = []
    for il in range(nl):
        path = workdir / f"noise_L{il}.txt"
        if not path.exists():
            problems.append(f"missing {path.name}")
            tagged.append(None)
            continue
        tagged.append(np.loadtxt(path, ndmin=2))
    freqs = expected_frequencies(cfg)
    nf = freqs.size
    spectra = np.full((nl, nb * nd * ng, nf), np.nan)
    for il, rows in enumerate(tagged):
        if rows is None or not nf:
            continue
        if rows.size == 0:
            problems.append(f"noise_L{il}.txt is empty")
            continue
        tags = np.rint(rows[:, 2]).astype(int)
        for t in np.unique(tags):
            sel = rows[tags == t]
            if sel.shape[0] == nf and np.allclose(sel[:, 0], freqs, rtol=1e-6) and 0 <= t < nb * nd * ng:
                spectra[il, t] = sel[:, 1] ** 2
            elif not (0 <= t < nb * nd * ng):
                problems.append(f"noise_L{il}.txt: tag {t} outside the grid")
            else:
                problems.append(f"noise_L{il}.txt: tag {t} has {sel.shape[0]} rows or other frequencies")
        missing = int(np.sum(np.any(np.isnan(spectra[il]), axis=1)))
        if missing:
            problems.append(f"noise_L{il}.txt: {missing} points without a full spectrum")
    if nf >= 4:
        fit = fit_noise(freqs, spectra.reshape(-1, nf), max_residual=cfg.noise_max_residual, return_fmax=True)
        sfl, sth_rg, af, resid, s2, fmax = (a.reshape(shape) for a in fit)
        af = np.where(sfl == 0, 1.0, af)  # no flicker term: the exponent is irrelevant; 1 by convention
    else:
        sfl = sth_rg = af = resid = s2 = fmax = np.full(shape, np.nan)
        problems.append("fewer than 4 noise frequencies")
    data["sth"] = white_without_rg(cfg, sth_rg, data["rg"], data["gm"])
    data["sfl"] = sfl
    data["af"] = af
    # White dominance inside the fitted band and the band reaching 10x the fitted corner:
    # where either fails, sth is poorly determined (or extrapolated) and is masked out.
    white_dom, fknee_fit, band_ok = (a.reshape(shape) for a in noise_quality(
        freqs, spectra.reshape(-1, nf), sfl, sth_rg, af, fmax)) if nf else (np.full(shape, np.nan),) * 2 + (np.zeros(shape, bool),)
    ok_noise = (ok & np.isfinite(resid) & (resid <= cfg.noise_max_residual)
                & (white_dom >= cfg.noise_min_white) & band_ok & (data["sth"] > 0))
    for name in schema.NOISE_QUANTITIES:
        ok_noise &= np.isfinite(data[name])

    for name in list(data):
        mask = ok_noise if name in schema.NOISE_QUANTITIES else ok
        data[name] = np.where(mask, data[name], np.nan)
    data["ok"], data["ok_noise"] = ok, ok_noise

    native = {
        "ids": ops["ids"], "ide": ops["ide"], "ige": ops["ige"], "cjd": ops["cjd"], "cjs": ops["cjs"],
        "cgsol": ops["cgsol"], "cgdol": ops["cgdol"], "sid": ops["sid"], "sfl_model": ops["sfl"],
        "fknee": ops["fknee"], "sth_with_rg": sth_rg, "noise_s2": s2, "noise_residual": resid, "noise_fmax": fmax,
        "white_dominance": white_dom, "fknee_fit": fknee_fit,
    }

    checks = _checks(cfg, data, native)
    quantities = {}
    for name in data:
        if name in schema.MASKS:
            continue
        view = "internal-gate" if (name in schema.CAPACITANCES or name == "sth") else "pin"
        source = {"id": "-sign*i(Vd)", "ig": "-sign*i(Vg)", "rs": "lp_rse", "rd": "lp_rde", "vdsat": "vdss",
                  "sth": "noise fit white part - 4kT*rg*gm^2", "sfl": "noise fit", "af": "noise fit"}.get(name)
        if name in PSP103_CAPS:
            source = " + ".join(PSP103_CAPS[name])
        quantities[name] = {"unit": schema.QUANTITIES[name][0], "view": view, "source": source or name}
    meta = {
        "schema_version": schema.SCHEMA_VERSION,
        "device": cfg.device, "polarity": cfg.polarity,
        "pdk": cfg.pdk, "pdk_revision": cfg.pdk_revision, "pdk_licence": cfg.pdk_licence,
        "confidential": bool(cfg.confidential),
        "corner": cfg.corner, "library": {"file": cfg.lib_file, "section": cfg.lib_section},
        "temperature_c": cfg.temperature_c, "w": cfg.w,
        "instance": {"w": cfg.w, **cfg.instance},
        "axis_units": dict(schema.AXIS_UNITS),
        "quantities": quantities,
        "native": {n: "raw model quantity or intermediate (ngspice/PSP103 name)" for n in native},
        "simulator": {**cfg.simulator, "options": dict(cfg.options), "temp": cfg.temperature_c,
                      "spiceinit": spiceinit_text(cfg).splitlines()},
        "model": dict(cfg.model),
        "capacitance_formula": {k: list(v) for k, v in PSP103_CAPS.items()},
        "series_elements": {"rg": "gate pin to internal gate; required in any circuit model built from this "
                                  "table: the capacitances and sth are those of the internal gate and exclude it. "
                                  "Do not scale rg as 1/W."},
        "tnom_c": float(cfg.options.get("tnom", 27.0)),
        "noise": {"fstart_hz": cfg.noise["fstart"], "fstop_hz": cfg.noise["fstop"],
                  "points_per_decade": cfg.noise["points_per_decade"],
                  "frequencies_hz": [] if freqs is None else [float(f) for f in freqs],
                  "fit": "S(f) = sfl/f**af + sth_with_rg + s2*f**2 (non-negative weighted least squares) over 1 Hz .. noise_fmax, the band shrunk from the top until the residual meets max_residual (at least 6 frequencies); sth = sth_with_rg - 4kT*rg*gm^2; af = 1 where sfl = 0",
                  "max_residual": cfg.noise_max_residual, "min_white_dominance": cfg.noise_min_white,
                  "ok_noise": "ok, fit residual <= max_residual, white dominance inside the band >= min, "
                              "noise_fmax >= 10 * fknee_fit where the band was truncated, sth > 0",
                  "valid_below": "noise_fmax per point: the fitted model describes the spectrum only up to it",
                  "band_truncated_points": int(np.sum(fmax < freqs[-1])) if nf else 0,
                  "fmax_counts": ({f"{f:.0e}": int(np.sum(fmax == f)) for f in freqs} if nf else {})},
        "generator": {"name": "analog_omni.lut.ngspice", "version": __version__,
                      "numpy": np.__version__, "runs": runs or [],
                      "netlist_sha256": {f"lut_L{i}.cir": _sha256(workdir / f"lut_L{i}.cir") for i in range(nl)}},
        "counts": {"points": int(np.prod(shape)), "ok": int(ok.sum()), "ok_noise": int(ok_noise.sum())},
        "checks": checks,
        "problems": problems,
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    axes = {"l": np.asarray(cfg.l, float), "vsb": np.asarray(cfg.vsb, float),
            "vds": np.asarray(cfg.vds, float), "vgs": np.asarray(cfg.vgs, float)}
    return LookupTable(axes=axes, data=data, meta=meta, native=native)


def expected_frequencies(cfg: NgspiceConfig) -> np.ndarray:
    """Frequencies of a `noise ... dec N fstart fstop` analysis."""
    nz = cfg.noise
    decades = np.log10(nz["fstop"] / nz["fstart"])
    n = int(round(decades * nz["points_per_decade"])) + 1
    return np.logspace(np.log10(nz["fstart"]), np.log10(nz["fstop"]), n)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _checks(cfg: NgspiceConfig, data: dict, native: dict) -> dict:
    """Consistency checks stored in the metadata.

    The central differences use the grid steps and are informational only (coarse in weak
    inversion); the fine-step check is validate.derivative_check.
    """
    out = {}
    idv = data["id"]
    vgs, vds, vsb = (np.asarray(getattr(cfg, a)) for a in ("vgs", "vds", "vsb"))

    def compare(fd, ref, label):
        with np.errstate(invalid="ignore", divide="ignore"):
            big = np.abs(ref) > 1e-3 * np.nanmax(np.abs(ref))
            rel = np.abs(fd - ref) / np.abs(ref)
        rel = rel[big & np.isfinite(rel)]
        if rel.size:
            out[label] = {"median_rel": float(np.median(rel)), "p95_rel": float(np.percentile(rel, 95)),
                          "n": int(rel.size)}

    if vgs.size >= 3:
        fd = (idv[..., 2:] - idv[..., :-2]) / (vgs[2:] - vgs[:-2])
        compare(fd, data["gm"][..., 1:-1], "gm_vs_central_difference_of_id")
    if vds.size >= 3:
        fd = (idv[:, :, 2:, :] - idv[:, :, :-2, :]) / (vds[2:] - vds[:-2])[None, None, :, None]
        compare(fd, data["gds"][:, :, 1:-1, :], "gds_vs_central_difference_of_id")
    if vsb.size >= 3:
        fd = -(idv[:, 2:] - idv[:, :-2]) / (vsb[2:] - vsb[:-2])[None, :, None, None]
        compare(fd, data["gmb"][:, 1:-1], "gmb_vs_central_difference_of_id")
    q_over_kt = 1.602176634e-19 / (BOLTZMANN * (cfg.temperature_c + 273.15))
    with np.errstate(invalid="ignore", divide="ignore"):
        gmid = data["gm"] / data["id"]
    finite = np.isfinite(gmid)
    out["gm_over_id_above_q_over_kT"] = {
        "limit_per_v": q_over_kt, "count": int(np.sum(finite & (gmid > q_over_kt))),
        "negative_or_zero_id": int(np.sum(np.isfinite(data["id"]) & (data["id"] <= 0))),
        "negative_gm": int(np.sum(data["gm"] < 0)), "n": int(finite.sum()),
        "note": "id is the pin current (includes leakage and gmin); gm is the channel derivative"}
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(data["sth"] / native["sid"] - 1.0)
    rel = rel[np.isfinite(rel)]
    if rel.size:
        out["sth_vs_model_sid"] = {"median_rel": float(np.median(rel)), "p95_rel": float(np.percentile(rel, 95)),
                                   "max_rel": float(np.max(rel)), "n": int(rel.size)}
    return out


def build(cfg: NgspiceConfig, workdir: str | Path, out: str | Path | None = None,
          skip_run: bool = False) -> LookupTable:
    runs = None if skip_run else run(cfg, workdir)
    table = assemble(cfg, workdir, runs)
    if out is not None:
        table.save(out)
    return table
