"""Reader for SPICE raw files as ngspice writes them (binary or ASCII, real or complex)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_raw(path: str | Path) -> list[dict]:
    """Return one dict per plot: {"title", "plotname", "flags", "names", "data": {name: array}}."""
    blob = Path(path).read_bytes()
    plots, pos = [], 0
    while pos < len(blob):
        header, names = {}, []
        while True:
            end = blob.index(b"\n", pos)
            line = blob[pos:end].decode("latin-1").rstrip("\r")
            pos = end + 1
            if not line.strip():
                continue
            key, _, value = line.partition(":")
            key = key.strip().lower()
            if key == "variables":
                nvars = int(header["no. variables"])
                for _ in range(nvars):
                    end = blob.index(b"\n", pos)
                    parts = blob[pos:end].decode("latin-1").split()
                    pos = end + 1
                    names.append(parts[1])
                continue
            if key in ("binary", "values"):
                kind = key
                break
            header[key] = value.strip()
        nvars, npts = int(header["no. variables"]), int(header["no. points"])
        flags = header.get("flags", "real").lower()
        is_complex = "complex" in flags
        if kind == "binary":
            width = 2 if is_complex else 1
            count = nvars * npts * width
            arr = np.frombuffer(blob, dtype="<f8", count=count, offset=pos)
            pos += count * 8
            arr = arr.reshape(npts, nvars * width)
            if is_complex:
                arr = arr[:, 0::2] + 1j * arr[:, 1::2]
        else:
            values = []
            text = blob[pos:].decode("latin-1").split()
            k = 0
            for _ in range(npts):
                k += 1  # point index
                row = []
                for _ in range(nvars):
                    tok = text[k]
                    k += 1
                    if is_complex:
                        re_, im_ = tok.split(",")
                        row.append(complex(float(re_), float(im_)))
                    else:
                        row.append(float(tok))
                values.append(row)
            arr = np.array(values)
            pos = len(blob)
        plots.append({
            "title": header.get("title", ""), "plotname": header.get("plotname", ""), "flags": flags,
            "names": names, "data": {n: arr[:, i].copy() for i, n in enumerate(names)},
        })
        while pos < len(blob) and blob[pos:pos + 1] in (b"\n", b"\r"):
            pos += 1
    return plots
