"""Lookup tables from Spectre, in three stages: write netlists here, run them by hand on the
machine that has Spectre (no Python needed there), read the PSF ASCII results here.

Status: NOT RUN against Spectre. Written from the phase-0 single-point run's file formats;
the first trial on the simulator machine must confirm the items marked "to verify":
  * saving instance operating-point parameters (``save M1:gm ...``) during a dc sweep;
  * a noise analysis that sweeps the gate source at a fixed ``freq``;
  * the PSF file name of each analysis being ``<analysis name>.<dc|noise>``;
  * the junction capacitances cjd/cjs sitting at the internal drain/source nodes.

Per channel length, one netlist runs, for every (vsb, vds), a dc sweep over vgs and one
noise sweep over vgs per frequency, each with a fixed analysis name (``alter`` statements
set vsb and vds in netlist order), so the result files have predictable names.

Conversion to the schema (pin view, n-equivalent):
  * id = -sign * I(Vd:p), ig = -sign * I(Vg:p) (pin currents);
  * BSIM4 with rdsmod reports gm, gds and gmbs of the intrinsic device behind rseff/rdeff;
    the pin values are g/D with D = 1 + (gm + gmb + gds) Rs + gds Rd;
  * capacitances: with G the intrinsic conductance matrix and R = diag(0, Rd, Rs) over
    (g, d, s), the pin admittance is (1 + Y R)^-1 Y, whose first-order term in jw is
    C_pin = (1 + G R)^-1 C (1 + R G)^-1 (exact at low frequency); C is Spectre's
    dQx/dVy matrix with the junction capacitances added to the drain and source diagonal;
    the schema negates the off-diagonal terms (C_xy = -dQx/dVy);
  * the gate resistance stays a series element, as for ngspice: sth excludes 4kT rg gm^2;
  * PMOS: how Spectre signs gm, gds, gmb, vth and vdsat for p-type devices is not known
    here, so ``pmos_signs`` must be given (verify with a derivative check) or assembly stops.
"""
from __future__ import annotations

import datetime as _dt
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import __version__
from . import schema
from .ngspice import BOLTZMANN, expected_frequencies, sweep
from .noisefit import fit_noise, noise_quality
from .psf import read_psf
from .table import LookupTable

# Schema-side name -> Spectre BSIM4 operating-point parameter (generic BSIM4 names).
DEFAULT_OPVARS = {
    "gm": "gm", "gds": "gds", "gmb": "gmbs",
    "cgg": "cgg", "cgd": "cgd", "cgs": "cgs", "cdg": "cdg", "cdd": "cdd", "cds": "cds",
    "csg": "csg", "csd": "csd", "css": "css", "cjd": "cjd", "cjs": "cjs",
    "rs": "rseff", "rd": "rdeff", "rg": "rgate", "vth": "vth", "vdsat": "vdsat", "ids": "ids",
}
PMOS_SIGN_KEYS = ("gm", "gds", "gmb", "vth", "vdsat")


@dataclass
class SpectreConfig:
    device: str
    polarity: str
    pdk: str
    corner: str
    include: str            # include statement for the model, as written in the netlist
    l: list[float]
    vsb: list[float]
    vds: list[float]
    vgs: list[float]
    temperature_c: float = 27.0
    w: float = 1e-6
    instance: dict = field(default_factory=dict)
    instance_path: str = "M1"      # operating-point owner, e.g. "M1" or "M1.main" for a subcircuit
    opvars: dict = field(default_factory=lambda: dict(DEFAULT_OPVARS))
    pmos_signs: dict = field(default_factory=dict)
    has_rgate: bool = True
    options: dict = field(default_factory=lambda: {"reltol": 1e-9, "vabstol": 1e-15, "iabstol": 1e-18,
                                                   "gmin": 1e-15})
    noise: dict = field(default_factory=lambda: {"fstart": 1.0, "fstop": 1e9, "points_per_decade": 1})
    noise_max_residual: float = 1e-3
    noise_min_white: float = 0.5
    spectre: str = "spectre"
    confidential: bool = True
    pdk_revision: str = ""
    model: dict = field(default_factory=dict)

    @classmethod
    def from_toml(cls, path: str | Path, **overrides) -> "SpectreConfig":
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        grid = raw.pop("grid")
        cfg = dict(raw)
        cfg["l"] = [float(x) for x in grid["l"]]
        for axis in ("vsb", "vds", "vgs"):
            cfg[axis] = [float(x) for x in sweep(grid[axis])]
        if "opvars" in cfg:
            cfg["opvars"] = {**DEFAULT_OPVARS, **cfg["opvars"]}
        cfg.update(overrides)
        return cls(**cfg)

    @property
    def sign(self) -> int:
        if self.polarity not in ("n", "p"):
            raise ValueError("polarity must be 'n' or 'p'")
        return 1 if self.polarity == "n" else -1

    @property
    def frequencies(self) -> np.ndarray:
        return expected_frequencies(self)  # same decade rule as the ngspice back end


def _num(x: float) -> str:
    return f"{x + 0.0 if x != 0 else 0.0:.12g}"  # never "-0"


def dc_name(k: int, jd: int) -> str:
    return f"dc_b{k}_d{jd}"


def noise_name(k: int, jd: int, m: int) -> str:
    return f"nz_b{k}_d{jd}_f{m}"


# -------------------------------------------------------------------- stage 1
def netlist(cfg: SpectreConfig, il: int) -> str:
    s = cfg.sign
    vg_list = "[" + " ".join(_num(s * v) for v in cfg.vgs) + "]"
    inst = {"w": cfg.w, "l": cfg.l[il], **cfg.instance}
    inst_txt = " ".join(f"{k}={_num(v) if isinstance(v, float) else v}" for k, v in inst.items())
    opts = " ".join(f"{k}={v:g}" for k, v in cfg.options.items())
    saves = " ".join(f"{cfg.instance_path}:{p}" for p in dict.fromkeys(cfg.opvars.values()))
    lines = [
        f"// Omni lookup table (Spectre): {cfg.device} ({cfg.polarity}), corner {cfg.corner}, "
        f"L index {il}, l = {cfg.l[il]:.6g} m. Generated by analog_omni.lut.spectre {__version__}.",
        "simulator lang=spectre",
        "global 0",
        cfg.include,
        "Vg (g 0) vsource dc=0 mag=1",
        "Vd (d 0) vsource dc=0",
        "Vs (s 0) vsource dc=0",
        "Vb (b 0) vsource dc=0",
        f"M1 (d g s b) {cfg.device} {inst_txt}",
        "H1 (nid 0) ccvs probe=Vd rm=1",
        f"simOpts options {opts} temp={cfg.temperature_c:g} tnom={cfg.options.get('tnom', 27):g} rawfmt=psfascii",
        "save g d s b Vg:p Vd:p",
        f"save {saves}",
    ]
    for k, vsb in enumerate(cfg.vsb):
        lines.append(f"ab{k} alter dev=Vb param=dc value={_num(-s * vsb)}")
        for jd, vds in enumerate(cfg.vds):
            lines.append(f"ad{k}_{jd} alter dev=Vd param=dc value={_num(s * vds)}")
            lines.append(f"{dc_name(k, jd)} dc dev=Vg param=dc values={vg_list}")
            for m, f in enumerate(cfg.frequencies):
                lines.append(f"{noise_name(k, jd, m)} (nid 0) noise dev=Vg param=dc values={vg_list} freq={f:.6g}")
    return "\n".join(lines) + "\n"


RUNNER = """#!/bin/bash
# Omni lookup-table runner for Spectre. Run on the simulator machine from this folder:
#     bash run_lut.sh            (all lengths)    bash run_lut.sh 3    (one length index)
# Needs only bash and Spectre. Writes lut_L<i>.raw/ (PSF ASCII), lut_L<i>.log, versions.txt.
set -u
SPECTRE="${{SPECTRE:-{spectre}}}"
cd "$(dirname "$0")"
{{
  echo "Omni lookup-table run, $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "host: $(uname -srm)"
  echo "spectre: $SPECTRE"
  echo "spectre -W: $("$SPECTRE" -W 2>&1 | head -3 | tr '\\n' ' ')"
  sha256sum lut_L*.scs
}} > versions.txt
for f in lut_L*.scs; do
  i=${{f#lut_L}}; i=${{i%.scs}}
  if [ $# -gt 0 ] && [ "$1" != "$i" ]; then continue; fi
  start=$(date +%s)
  "$SPECTRE" -format psfascii -raw "lut_L$i.raw" +log "lut_L$i.log" "$f" > "lut_L$i.out" 2>&1
  code=$?
  echo "$f: exit $code, $(( $(date +%s) - start )) s, $(ls "lut_L$i.raw" 2>/dev/null | wc -l) files, $(du -sh "lut_L$i.raw" 2>/dev/null | cut -f1)" | tee -a versions.txt
done
if [ -f ac_check.scs ] && [ $# -eq 0 ]; then
  "$SPECTRE" -format psfascii -raw ac_check.raw +log ac_check.log ac_check.scs > ac_check.out 2>&1
  echo "ac_check.scs: exit $?, $(ls ac_check.raw 2>/dev/null | wc -l) files" | tee -a versions.txt
fi
"""


def write_run_folder(cfg: SpectreConfig, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for il in range(len(cfg.l)):
        (folder / f"lut_L{il}.scs").write_text(netlist(cfg, il), encoding="utf-8", newline="\n")
    (folder / "run_lut.sh").write_text(RUNNER.format(spectre=cfg.spectre), encoding="utf-8", newline="\n")
    return folder


# -------------------------------------------------------------------- stage 3
def pin_capacitances(c_q: np.ndarray, g: np.ndarray, rd, rs, rg=0.0) -> np.ndarray:
    """C_pin = (1 + G R)^-1 C (1 + R G)^-1 over (g, d, s), batched on leading axes.

    c_q and g are (..., 3, 3) in the dQx/dVy and dIx/dVy conventions; R = diag(rg, rd, rs).
    Tables use rg = 0 (rg stays a series element); the AC check passes the model's rg.
    """
    r = np.zeros(np.shape(c_q))
    r[..., 0, 0] = rg
    r[..., 1, 1] = rd
    r[..., 2, 2] = rs
    eye = np.broadcast_to(np.eye(3), np.shape(c_q))
    left = np.linalg.inv(eye + g @ r)
    right = np.linalg.inv(eye + r @ g)
    return left @ c_q @ right


def _psf_trace(psf: dict, name: str, path: Path, order: np.ndarray | None = None) -> np.ndarray:
    if name not in psf["values"]:
        raise KeyError(f"{path.name}: no trace {name!r}; traces: {', '.join(list(psf['values'])[:20])}")
    vals = psf["values"][name]
    arr = np.asarray(vals, dtype=complex if any(isinstance(v, complex) for v in vals) else float)
    return arr if order is None else arr[order]


def _sweep_order(psf: dict, sign: int, axis: np.ndarray, path: Path) -> tuple[np.ndarray, float]:
    """Indices putting the file's sweep in axis order (Spectre sorts a values list), and the misfit."""
    sw = sign * np.asarray(psf["values"][psf["sweep"]], float)
    if sw.size != axis.size:
        raise ValueError(f"{path.name}: {sw.size} sweep points, expected {axis.size}")
    order = np.argsort(sw, kind="stable")
    return order, float(np.max(np.abs(sw[order] - axis)))


def assemble(cfg: SpectreConfig, results: str | Path) -> LookupTable:
    results = Path(results)
    s = cfg.sign
    if cfg.polarity == "p":
        missing = [k for k in PMOS_SIGN_KEYS if k not in cfg.pmos_signs]
        if missing:
            raise ValueError(f"pmos_signs lacks {missing}: verify Spectre's p-type signs first")
        signs = {k: float(cfg.pmos_signs[k]) for k in PMOS_SIGN_KEYS}
    else:
        signs = {k: 1.0 for k in PMOS_SIGN_KEYS}
    nl, nb, nd, ng = len(cfg.l), len(cfg.vsb), len(cfg.vds), len(cfg.vgs)
    shape = (nl, nb, nd, ng)
    freqs = cfg.frequencies
    nf = freqs.size
    raw = {k: np.full(shape, np.nan) for k in cfg.opvars}
    i_vd, i_vg = np.full(shape, np.nan), np.full(shape, np.nan)
    spectra = np.full(shape + (nf,), np.nan)
    problems: list[str] = []
    grid_err = 0.0
    vgs_axis = np.asarray(cfg.vgs)
    for il in range(nl):
        folder = results / f"lut_L{il}.raw"
        if not folder.is_dir():
            problems.append(f"missing {folder.name}")
            continue
        for k in range(nb):
            for jd in range(nd):
                path = folder / f"{dc_name(k, jd)}.dc"
                if not path.exists():
                    problems.append(f"missing {folder.name}/{path.name}")
                    continue
                psf = read_psf(path)
                order, misfit = _sweep_order(psf, s, vgs_axis, path)
                v = {n: _psf_trace(psf, n, path, order) for n in ("g", "d", "s", "b")}
                grid_err = max(grid_err, misfit,
                               float(np.max(np.abs(s * (v["g"] - v["s"]) - vgs_axis))),
                               float(np.max(np.abs(s * (v["d"] - v["s"]) - cfg.vds[jd]))),
                               float(np.max(np.abs(s * (v["s"] - v["b"]) - cfg.vsb[k]))))
                i_vd[il, k, jd] = _psf_trace(psf, "Vd:p", path, order)
                i_vg[il, k, jd] = _psf_trace(psf, "Vg:p", path, order)
                for key, name in cfg.opvars.items():
                    raw[key][il, k, jd] = _psf_trace(psf, f"{cfg.instance_path}:{name}", path, order)
                for m in range(nf):
                    npath = folder / f"{noise_name(k, jd, m)}.noise"
                    if not npath.exists():
                        problems.append(f"missing {folder.name}/{npath.name}")
                        continue
                    npsf = read_psf(npath)
                    norder, nmisfit = _sweep_order(npsf, s, vgs_axis, npath)
                    grid_err = max(grid_err, nmisfit)
                    out = np.abs(_psf_trace(npsf, "out", npath, norder))
                    spectra[il, k, jd, :, m] = out ** 2
    if grid_err > 1e-9:
        problems.append(f"bias grid differs from the configured axes by up to {grid_err:.3g} V")

    gm, gds, gmb = (signs[q] * raw[q] for q in ("gm", "gds", "gmb"))
    rs, rd = raw["rs"], raw["rd"]
    if cfg.has_rgate:
        rg = raw["rg"]
        if np.isnan(rg).all():
            problems.append(f"no {cfg.opvars['rg']} values: set has_rgate = false only if the model has no gate resistor")
    else:
        rg = np.zeros(shape)
    dfac = 1.0 + (gm + gmb + gds) * rs + gds * rd
    data: dict[str, np.ndarray] = {"id": -s * i_vd, "ig": -s * i_vg,
                                   "gm": gm / dfac, "gds": gds / dfac, "gmb": gmb / dfac}
    gmat = np.zeros(shape + (3, 3))
    gmat[..., 1, :] = np.stack([gm, gds, -(gm + gds + gmb)], axis=-1)
    gmat[..., 2, :] = -gmat[..., 1, :]
    cq = np.stack([np.stack([raw["cgg"], raw["cgd"], raw["cgs"]], -1),
                   np.stack([raw["cdg"], raw["cdd"] + raw["cjd"], raw["cds"]], -1),
                   np.stack([raw["csg"], raw["csd"], raw["css"] + raw["cjs"]], -1)], -2)
    cpin = pin_capacitances(np.nan_to_num(cq), np.nan_to_num(gmat), np.nan_to_num(rd), np.nan_to_num(rs))
    cpin = np.where(np.isnan(cq).any(axis=(-1, -2))[..., None, None], np.nan, cpin)
    terms = "gds"
    for i, x in enumerate(terms):
        for j, y in enumerate(terms):
            data[f"c{x}{y}"] = cpin[..., i, j] if i == j else -cpin[..., i, j]
    data["rs"], data["rd"], data["rg"] = rs, rd, rg
    data["vth"], data["vdsat"] = signs["vth"] * raw["vth"], signs["vdsat"] * raw["vdsat"]

    ok = np.ones(shape, dtype=bool)
    for name in data:
        if schema.QUANTITIES.get(name, ("", True))[1]:  # optional quantities (ig, vth, vdsat) never void ok
            ok &= np.isfinite(data[name])
    fit = fit_noise(freqs, spectra.reshape(-1, nf), max_residual=cfg.noise_max_residual, return_fmax=True)
    sfl, sth_rg, af, resid, s2, fmax = (a.reshape(shape) for a in fit)
    af = np.where(sfl == 0, 1.0, af)
    data["sth"] = sth_rg - 4.0 * BOLTZMANN * (cfg.temperature_c + 273.15) * rg * data["gm"] ** 2
    data["sfl"], data["af"] = sfl, af
    white, fknee_fit, band_ok = (a.reshape(shape) for a in noise_quality(
        freqs, spectra.reshape(-1, nf), sfl, sth_rg, af, fmax))
    ok_noise = (ok & (resid <= cfg.noise_max_residual) & (white >= cfg.noise_min_white) & band_ok
                & (data["sth"] > 0))
    for name in schema.NOISE_QUANTITIES:
        ok_noise &= np.isfinite(data[name])
    for name in list(data):
        data[name] = np.where(ok_noise if name in schema.NOISE_QUANTITIES else ok, data[name], np.nan)
    data["ok"], data["ok_noise"] = ok, ok_noise
    native = {f"spectre_{k}": raw[k] for k in cfg.opvars}
    native.update({"sth_with_rg": sth_rg, "noise_s2": s2, "noise_residual": resid, "noise_fmax": fmax,
                   "white_dominance": white, "fknee_fit": fknee_fit,
                   "pin_factor_d": dfac})
    quantities = {}
    for name in data:
        if name in schema.MASKS:
            continue
        view = "internal-gate" if (name in schema.CAPACITANCES or name == "sth") else "pin"
        quantities[name] = {"unit": schema.QUANTITIES[name][0], "view": view,
                            "source": f"spectre {cfg.opvars.get(name, name)}"}
    meta = {
        "schema_version": schema.SCHEMA_VERSION, "device": cfg.device, "polarity": cfg.polarity,
        "pdk": cfg.pdk, "pdk_revision": cfg.pdk_revision, "confidential": bool(cfg.confidential),
        "corner": cfg.corner, "temperature_c": cfg.temperature_c, "tnom_c": float(cfg.options.get("tnom", 27)),
        "w": cfg.w, "instance": {"w": cfg.w, **cfg.instance}, "axis_units": dict(schema.AXIS_UNITS),
        "quantities": quantities,
        "native": {n: "Spectre operating-point value or intermediate" for n in native},
        "simulator": {"name": "spectre", "options": dict(cfg.options)},
        "model": dict(cfg.model), "pmos_signs": dict(cfg.pmos_signs),
        "conversion": {"dc": "g_pin = g/D, D = 1 + (gm+gmb+gds) Rs + gds Rd",
                       "capacitance": "C_pin = (1+GR)^-1 C (1+RG)^-1; C from dQ/dV with cjd, cjs on the diagonal",
                       "status": "not yet checked against Spectre AC for a full table"},
        "series_elements": {"rg": "gate pin to internal gate; required in any circuit model built from this table"},
        "noise": {"frequencies_hz": [float(f) for f in freqs], "max_residual": cfg.noise_max_residual,
                  "min_white_dominance": cfg.noise_min_white,
                  "fit": "S(f) = sfl/f**af + sth_with_rg + s2*f**2; sth = sth_with_rg - 4kT*rg*gm^2"},
        "generator": {"name": "analog_omni.lut.spectre", "version": __version__, "numpy": np.__version__},
        "counts": {"points": int(np.prod(shape)), "ok": int(ok.sum()), "ok_noise": int(ok_noise.sum())},
        "problems": problems,
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    axes = {a: np.asarray(getattr(cfg, a), float) for a in schema.AXES}
    return LookupTable(axes=axes, data=data, meta=meta, native=native)


# ------------------------------------------------------------------ AC check
AC_FREQS = (1e3, 1e6)


def ac_check_netlist(cfg: SpectreConfig, points: list[tuple[float, float, float, float]]) -> str:
    """Netlist checking the capacitance conversion against AC at (l, vsb, vds, vgs) points.

    For each point: a dc operating point, an info dump of the device's operating point
    (op_p<i>.info) and three AC analyses driving the gate, drain and source in turn
    (ac_p<i>_<g|d|s>.ac). The source is a separate node so that it can be driven.
    """
    s = cfg.sign
    opts = " ".join(f"{k}={v:g}" for k, v in cfg.options.items())
    extra = " ".join(f"{k}={_num(v) if isinstance(v, float) else v}" for k, v in cfg.instance.items())
    lines = [f"// Omni Spectre AC check of the capacitance conversion: {cfg.device} ({cfg.polarity}), "
             f"corner {cfg.corner}. Generated by analog_omni.lut.spectre {__version__}.",
             "simulator lang=spectre", "global 0", cfg.include,
             f"parameters lmos={_num(points[0][0])}",
             "Vg (g 0) vsource dc=0 mag=0", "Vd (d 0) vsource dc=0 mag=0", "Vs (s 0) vsource dc=0 mag=0",
             "Vb (b 0) vsource dc=0",
             f"M1 (d g s b) {cfg.device} w={_num(cfg.w)} l=lmos {extra}".rstrip(),
             f"simOpts options {opts} temp={cfg.temperature_c:g} tnom={cfg.options.get('tnom', 27):g} rawfmt=psfascii",
             "save Vg:p Vd:p Vs:p"]
    freqs = "[" + " ".join(f"{f:g}" for f in AC_FREQS) + "]"
    for i, (l, vsb, vds, vgs) in enumerate(points):
        lines += [f"pl{i} alter param=lmos value={_num(l)}",
                  f"pb{i} alter dev=Vb param=dc value={_num(-s * vsb)}",
                  f"pd{i} alter dev=Vd param=dc value={_num(s * vds)}",
                  f"pg{i} alter dev=Vg param=dc value={_num(s * vgs)}",
                  f"dc_p{i} dc", f"op_p{i} info what=oppoint where=rawfile"]
        for t in "gds":
            for u in "gds":
                lines.append(f"m{i}{t}{u} alter dev=V{u} param=mag value={1 if u == t else 0}")
            lines.append(f"ac_p{i}_{t} ac values={freqs}")
    return "\n".join(lines) + "\n"


def capacitance_reference(cfg: SpectreConfig, op: dict, with_rg: bool = True) -> np.ndarray:
    """Schema-convention pin capacitance matrix (g, d, s) predicted from one operating point."""
    sg = {k: 1.0 for k in PMOS_SIGN_KEYS} if cfg.polarity == "n" else {k: float(cfg.pmos_signs[k]) for k in PMOS_SIGN_KEYS}
    v = {k: float(op[name]) if name in op else (0.0 if k == "rg" else np.nan) for k, name in cfg.opvars.items()}
    gm, gds, gmb = sg["gm"] * v["gm"], sg["gds"] * v["gds"], sg["gmb"] * v["gmb"]
    g = np.array([[0, 0, 0], [gm, gds, -(gm + gds + gmb)], [-gm, -gds, gm + gds + gmb]])
    cq = np.array([[v["cgg"], v["cgd"], v["cgs"]], [v["cdg"], v["cdd"] + v["cjd"], v["cds"]],
                   [v["csg"], v["csd"], v["css"] + v["cjs"]]])
    c = pin_capacitances(cq, g, v["rd"], v["rs"], v["rg"] if with_rg else 0.0)
    return np.where(np.eye(3, dtype=bool), c, -c)


def capacitance_measured(ac: dict[str, dict], freq_index: int = 0) -> np.ndarray:
    """Schema-convention matrix from the three AC runs: ac[t] holds traces Vg:p, Vd:p, Vs:p."""
    c = np.zeros((3, 3))
    for j, t in enumerate("gds"):
        f = AC_FREQS[freq_index]
        for i, x in enumerate("gds"):
            y = -complex(ac[t][f"V{x}:p"][freq_index])   # current into terminal x per volt on t
            cq = y.imag / (2 * np.pi * f)
            c[i, j] = cq if i == j else -cq
    return c


def ac_check_report(cfg: SpectreConfig, folder: str | Path, n_points: int) -> list[dict]:
    """Compare measured and predicted matrices for each AC-check point, with and without rg."""
    folder = Path(folder)
    out = []
    for i in range(n_points):
        info = read_psf(folder / f"op_p{i}.info")["values"]
        op = info[cfg.instance_path]
        ac = {t: read_psf(folder / f"ac_p{i}_{t}.ac")["values"] for t in "gds"}
        meas = capacitance_measured(ac, 0)
        row = {"point": i, "measured": meas.tolist()}
        for label, flag in (("with_rg", True), ("without_rg", False)):
            ref = capacitance_reference(cfg, op, flag)
            row[label] = {"predicted": ref.tolist(),
                          "max_err_over_cgg": float(np.max(np.abs(meas - ref)) / abs(meas[0, 0]))}
        row["freq_independence"] = float(np.max(np.abs(capacitance_measured(ac, 1) - meas)) / abs(meas[0, 0]))
        out.append(row)
    return out
