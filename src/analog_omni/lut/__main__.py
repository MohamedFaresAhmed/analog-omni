"""Command line: build a lookup table, or summarize one.

    python -m analog_omni.lut build CONFIG.toml --out TABLE.npz [--workdir DIR] [--skip-run]
    python -m analog_omni.lut info TABLE.npz
    python -m analog_omni.lut validate CONFIG.toml TABLE.npz --workdir DIR [--n 400] [--seed 0]
    python -m analog_omni.lut derivcheck CONFIG.toml --workdir DIR
    python -m analog_omni.lut spectre-netlist CONFIG.toml --out DIR       (stage 1: netlists + run_lut.sh)
    python -m analog_omni.lut spectre-assemble CONFIG.toml RESULTS --out TABLE.npz   (stage 3)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .table import LookupTable


def _info(path: Path) -> int:
    t = LookupTable.load(path)
    m = t.meta
    print(f"{path}: {m['device']} ({m['polarity']}), corner {m['corner']}, {m['temperature_c']} C, w = {m['w']:g} m")
    print("axes:", ", ".join(f"{a} {len(v)} [{v[0]:g} .. {v[-1]:g}]" for a, v in t.axes.items()))
    print("counts:", json.dumps(m.get("counts", {})))
    print("checks:", json.dumps(m.get("checks", {}), indent=1))
    if m.get("problems"):
        print("problems:", *m["problems"], sep="\n  ")
    for name, arr in t.data.items():
        if arr.dtype == np.bool_:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size:
            print(f"  {name:6s} [{m['quantities'][name]['unit']}] min {finite.min(): .4e} max {finite.max(): .4e}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analog_omni.lut")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a table with ngspice")
    b.add_argument("config", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workdir", type=Path, default=None, help="default: <out stem>_work next to --out")
    b.add_argument("--skip-run", action="store_true", help="reuse existing simulator output in --workdir")
    b.add_argument("--jobs", type=int, default=None)
    b.add_argument("--allow-problems", action="store_true", help="exit 0 even if the build recorded problems")
    i = sub.add_parser("info", help="summarize a table")
    i.add_argument("table", type=Path)
    v = sub.add_parser("validate", help="compare a table with direct simulation at holdout points")
    v.add_argument("config", type=Path)
    v.add_argument("table", type=Path)
    v.add_argument("--workdir", type=Path, required=True)
    v.add_argument("--n", type=int, default=400)
    v.add_argument("--seed", type=int, required=True,
                   help="holdout seed; keep a ledger: seeds used while choosing methods are not evidence")
    v.add_argument("--chunk", type=int, default=40)
    v.add_argument("--reader", choices=("E", "A"), default="E",
                   help="table reader: E (default) or A (the earlier multilinear reader, for comparison)")
    v.add_argument("--method", default="auto", help="reader A only: linear, pchip, pchip-log or auto")
    v.add_argument("--skip-run", action="store_true")
    v.add_argument("--jobs", type=int, default=None)
    dchk = sub.add_parser("derivcheck", help="compare gm, gds, gmb with fine central differences of id")
    dchk.add_argument("config", type=Path)
    dchk.add_argument("--workdir", type=Path, required=True)
    dchk.add_argument("--n", type=int, default=24)
    dchk.add_argument("--h", type=float, default=1e-3)
    dchk.add_argument("--seed", type=int, default=1)
    sn = sub.add_parser("spectre-netlist", help="write Spectre netlists and run_lut.sh for the simulator machine")
    sn.add_argument("config", type=Path)
    sn.add_argument("--out", type=Path, required=True)
    sa = sub.add_parser("spectre-assemble", help="build a table from Spectre PSF ASCII results")
    sa.add_argument("config", type=Path)
    sa.add_argument("results", type=Path, help="folder holding lut_L<i>.raw/")
    sa.add_argument("--out", type=Path, required=True)
    sa.add_argument("--allow-problems", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd in ("spectre-netlist", "spectre-assemble"):
        from .spectre import SpectreConfig, assemble as sp_assemble, write_run_folder

        scfg = SpectreConfig.from_toml(args.config)
        if args.cmd == "spectre-netlist":
            folder = write_run_folder(scfg, args.out)
            print(f"wrote {len(scfg.l)} netlists and run_lut.sh to {folder}")
            return 0
        table = sp_assemble(scfg, args.results)
        table.save(args.out)
        c = table.meta["counts"]
        print(f"wrote {args.out}: {c['points']} points, ok {c['ok']}, ok_noise {c['ok_noise']}")
        for p in table.meta["problems"][:20]:
            print("problem:", p)
        return 2 if table.meta["problems"] and not args.allow_problems else 0
    if args.cmd == "derivcheck":
        from .ngspice import NgspiceConfig
        from .validate import derivative_check

        out = derivative_check(NgspiceConfig.from_toml(args.config), args.workdir, n=args.n, h=args.h,
                               seed=args.seed)
        for q, r in out["quantities"].items():
            print(f"{q}: median rel {r['median_rel']:.2e}, max rel {r['max_rel']:.2e}, "
                  f"sign agrees {r['sign_agree']}/{out['n']}")
        return 0
    if args.cmd == "info":
        return _info(args.table)
    if args.cmd == "validate":
        from .ngspice import NgspiceConfig
        from .validate import format_report, validate

        cfg = NgspiceConfig.from_toml(args.config, **({"jobs": args.jobs} if args.jobs else {}))
        import hashlib

        table = LookupTable.load(args.table)
        sha = hashlib.sha256(Path(args.table).read_bytes()).hexdigest()
        rep = validate(cfg, table, args.workdir, n=args.n, seed=args.seed, chunk_size=args.chunk,
                       skip_run=args.skip_run, method=args.method, reader=args.reader, table_sha256=sha)
        print(format_report(rep))
        return 0 if rep["accepted"] else 1
    from .ngspice import NgspiceConfig, build

    overrides = {"jobs": args.jobs} if args.jobs else {}
    cfg = NgspiceConfig.from_toml(args.config, **overrides)
    workdir = args.workdir or args.out.with_name(args.out.stem + "_work")
    table = build(cfg, workdir, out=args.out, skip_run=args.skip_run)
    c = table.meta["counts"]
    print(f"wrote {args.out}: {c['points']} points, ok {c['ok']}, ok_noise {c['ok_noise']}")
    for p in table.meta["problems"]:
        print("problem:", p)
    if table.meta["problems"] and not args.allow_problems:
        print(f"{len(table.meta['problems'])} problems recorded: exit 2 (use --allow-problems to accept)")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
