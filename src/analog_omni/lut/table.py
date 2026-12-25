"""Lookup-table container: save, load, validate and interpolate (schema version 1)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import schema
from .interp import (DEFAULT_READER, RATIO_QUANTITIES, READERS, _bracket, interpolate, method_for,
                     read_e)


class TableError(ValueError):
    """A table that does not meet the schema; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class LookupTable:
    axes: dict[str, np.ndarray]
    data: dict[str, np.ndarray]
    meta: dict
    native: dict[str, np.ndarray] = field(default_factory=dict)

    # ------------------------------------------------------------------ shape
    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(self.axes[a]) for a in schema.AXES)

    # --------------------------------------------------------------- validate
    def problems(self) -> list[str]:
        out: list[str] = []
        meta = self.meta
        version = str(meta.get("schema_version", ""))
        try:
            major = int(version.split(".")[0])
        except ValueError:
            major = None
        if major != schema.SCHEMA_MAJOR:
            out.append(f"schema_version {version!r} is not major version {schema.SCHEMA_MAJOR}")
        for key in schema.REQUIRED_META:
            if key not in meta:
                out.append(f"meta lacks {key!r}")
        if meta.get("polarity") not in ("n", "p"):
            out.append("meta polarity must be 'n' or 'p'")
        for a in schema.AXES:
            if a not in self.axes:
                out.append(f"axis {a!r} missing")
                continue
            v = np.asarray(self.axes[a])
            if v.ndim != 1 or v.size < 1:
                out.append(f"axis {a!r} must be a non-empty 1-D array")
            elif not np.all(np.isfinite(v)):
                out.append(f"axis {a!r} has non-finite values")
            elif v.size > 1 and not np.all(np.diff(v) > 0):
                out.append(f"axis {a!r} is not strictly increasing")
        if out:
            return out
        shape = self.shape
        quants = meta.get("quantities", {})
        for name in schema.required_quantities():
            if name not in self.data:
                out.append(f"required quantity {name!r} missing")
        for mask in schema.MASKS:
            if mask not in self.data:
                out.append(f"mask {mask!r} missing")
        for name, arr in self.data.items():
            arr = np.asarray(arr)
            if arr.shape != shape:
                out.append(f"{name!r} has shape {arr.shape}, expected {shape}")
                continue
            if name in schema.MASKS:
                if arr.dtype != np.bool_:
                    out.append(f"mask {name!r} must be bool")
                continue
            if name not in schema.QUANTITIES:
                out.append(f"unknown quantity {name!r} (raw values belong under native/)")
                continue
            unit = schema.QUANTITIES[name][0]
            info = quants.get(name)
            if not isinstance(info, dict):
                out.append(f"meta quantities lacks an entry for {name!r}")
            else:
                if info.get("unit") != unit:
                    out.append(f"{name!r} unit {info.get('unit')!r} differs from schema unit {unit!r}")
                if info.get("view") not in schema.VIEWS:
                    out.append(f"{name!r} view {info.get('view')!r} is not one of {schema.VIEWS}")
        if out:
            return out
        ok = self.data["ok"]
        ok_noise = self.data["ok_noise"]
        if np.any(ok_noise & ~ok):
            out.append("ok_noise is true where ok is false")
        for name, arr in self.data.items():
            if name in schema.MASKS:
                continue
            mask = ok_noise if name in schema.NOISE_QUANTITIES else ok
            if np.any(np.isfinite(arr[~mask])):
                out.append(f"{name!r} holds finite values where its mask is false (must be NaN)")
            if np.any(~np.isfinite(arr[mask])):
                out.append(f"{name!r} is not finite at some points where its mask is true")
        for name, arr in self.native.items():
            if np.asarray(arr).shape != shape:
                out.append(f"native {name!r} has shape {np.asarray(arr).shape}, expected {shape}")
        return out

    def validate(self) -> "LookupTable":
        found = self.problems()
        if found:
            raise TableError(found)
        return self

    # ------------------------------------------------------------- save/load
    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        arrays: dict[str, np.ndarray] = {"meta": np.array(json.dumps(self.meta, sort_keys=True))}
        for a in schema.AXES:
            arrays[f"axis/{a}"] = np.asarray(self.axes[a], dtype=np.float64)
        for name, arr in self.data.items():
            dtype = np.bool_ if name in schema.MASKS else np.float64
            arrays[f"data/{name}"] = np.asarray(arr, dtype=dtype)
        for name, arr in self.native.items():
            arrays[f"native/{name}"] = np.asarray(arr)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path, validate: bool = True) -> "LookupTable":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            axes = {k[5:]: z[k] for k in z.files if k.startswith("axis/")}
            data = {k[5:]: z[k] for k in z.files if k.startswith("data/")}
            native = {k[7:]: z[k] for k in z.files if k.startswith("native/")}
        table = cls(axes=axes, data=data, meta=meta, native=native)
        return table.validate() if validate else table

    # ----------------------------------------------------------- interpolate
    def lookup(self, name: str, l, vsb, vds, vgs, method: str = "auto", l_scale: str = "auto",
               reader: str = DEFAULT_READER):
        """Interpolate ``name`` at the given points (arrays broadcast together).

        reader "E" (default, interp.read_e): PCHIP on the local 4-node stencil of every axis,
        log decided per point on its own stencil for quantities whose "auto" method is
        "pchip-log", and the vds ratio for id and gm; ``method`` must stay "auto".
        reader "A": multilinear in l (log(l) by default), vsb and vds; along vgs ``method`` is
        "linear", "pchip" or "pchip-log" (see interp). "auto" (method and l_scale) takes the
        per-quantity choice in interp.AUTO. Points outside the grid, or whose stencil holds a
        point whose mask is false, return NaN; ``status`` says which.
        """
        if reader not in READERS:
            raise ValueError(f"reader must be one of {READERS}")
        if name in schema.MASKS:
            raise KeyError(f"{name!r} is a mask, not a quantity")
        if name in self.data:
            values = self.data[name]
        elif name in self.native:
            values = self.native[name]
        else:
            raise KeyError(name)
        if reader == "E":
            if method != "auto":
                raise ValueError("method applies to reader 'A' only; reader 'E' fixes it per quantity")
            m, ls = method_for(name, "auto", l_scale)
            data = self.data if name in self.data else {name: values}
            return read_e(self.axes, data, name, l, vsb, vds, vgs, allow_log=(m == "pchip-log"), l_scale=ls)
        m, ls = method_for(name, method, l_scale)
        return interpolate(self.axes, values, l, vsb, vds, vgs, method=m, l_scale=ls)

    def status(self, l, vsb, vds, vgs, mask: str = "ok", name: str | None = None,
               reader: str = DEFAULT_READER) -> np.ndarray:
        """Per point: 0 usable, 1 outside the grid, 2 the reader's stencil holds a masked point.

        With ``name``, the mask is that quantity's own (ok_noise for noise quantities, else ok)
        and the stencil is the one lookup(name) uses, the vds ratio included, so the result is
        non-zero exactly where lookup(name) returns NaN. Without it, ``mask`` is used with the
        stencil of a quantity read without the ratio.
        """
        if reader not in READERS:
            raise ValueError(f"reader must be one of {READERS}")
        if name is not None:
            mask = "ok_noise" if name in schema.NOISE_QUANTITIES else "ok"
        probe = np.where(np.asarray(self.data[mask], bool), 1.0, np.nan)
        pts = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (l, vsb, vds, vgs)))
        inside = np.ones(pts[0].shape, dtype=bool)
        for a, p in zip(schema.AXES, pts):
            x = np.asarray(self.axes[a], dtype=np.float64)
            pp = np.log(p) if (a == "l" and np.all(x > 0)) else p
            xx = np.log(x) if (a == "l" and np.all(x > 0)) else x
            with np.errstate(divide="ignore", invalid="ignore"):
                inside &= _bracket(xx, pp.ravel())[2].reshape(p.shape)
        if reader == "E":
            if name in RATIO_QUANTITIES:
                got = read_e(self.axes, {name: probe, "gds": probe}, name, *pts, allow_log=False,
                             l_scale=method_for(name, "auto")[1])
            else:
                ls = method_for(name, "auto")[1] if name is not None else "log"
                got = read_e(self.axes, {"q": probe}, "q", *pts, allow_log=False, l_scale=ls)
        else:
            got = interpolate(self.axes, probe, *pts, method="linear")
        out = np.zeros(pts[0].shape, dtype=np.int8)
        out[~inside] = 1
        out[inside & np.isnan(got)] = 2
        return out
