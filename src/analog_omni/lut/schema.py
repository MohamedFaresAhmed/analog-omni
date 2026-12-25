"""Lookup-table schema, version 1.

One table holds one device at one corner, one temperature and one width, on a 4-D grid
shaped (l, vsb, vds, vgs). Voltages are n-equivalent: for a PMOS, vgs = V(S) - V(G),
vds = V(S) - V(D) and vsb = V(B) - V(S), so a device in normal operation has positive
axes in both polarities. Every quantity is in SI units and in the pin view, except that
the gate resistance ``rg`` is a series element the circuit model adds: the capacitance
matrix and ``sth`` are referred to the internal gate node behind ``rg``.

Capacitances follow C_xy = -dQx/dVy for x != y and C_xx = +dQx/dVx, with the bulk as the
reference terminal. Off-diagonal entries are usually positive but need not be.
"""
from __future__ import annotations

SCHEMA_VERSION = "1.0"
SCHEMA_MAJOR = 1

AXES = ("l", "vsb", "vds", "vgs")
AXIS_UNITS = {"l": "m", "vsb": "V", "vds": "V", "vgs": "V"}

# name: (unit, required, meaning)
QUANTITIES: dict[str, tuple[str, bool, str]] = {
    "id": ("A", True, "drain pin current, n-equivalent (into the drain for NMOS, out of it for PMOS)"),
    "ig": ("A", False, "gate pin current, n-equivalent"),
    "gm": ("S", True, "d id / d vgs at the pins"),
    "gds": ("S", True, "d id / d vds at the pins"),
    "gmb": ("S", True, "d id / d vbs at the pins (= -d id / d vsb)"),
    "cdd": ("F", True, "terminal capacitance matrix, drain row"),
    "cdg": ("F", True, "terminal capacitance matrix, drain row"),
    "cds": ("F", True, "terminal capacitance matrix, drain row"),
    "cgd": ("F", True, "terminal capacitance matrix, gate row"),
    "cgg": ("F", True, "terminal capacitance matrix, gate row"),
    "cgs": ("F", True, "terminal capacitance matrix, gate row"),
    "csd": ("F", True, "terminal capacitance matrix, source row"),
    "csg": ("F", True, "terminal capacitance matrix, source row"),
    "css": ("F", True, "terminal capacitance matrix, source row"),
    "sth": ("A^2/Hz", True, "white drain short-circuit current noise, gate-resistance noise excluded"),
    "sfl": ("A^2/Hz", True, "flicker drain short-circuit current noise at 1 Hz"),
    "af": ("1", False, "flicker exponent: S(f) = sfl / f**af + sth"),
    "rs": ("Ohm", True, "source series resistance already inside the stored values (recovery only)"),
    "rd": ("Ohm", True, "drain series resistance already inside the stored values (recovery only)"),
    "rg": ("Ohm", True, "gate resistance: a series element the circuit model must add"),
    "vth": ("V", False, "the model's own threshold voltage (informational)"),
    "vdsat": ("V", False, "the model's own saturation voltage (informational)"),
}

CAPACITANCES = ("cdd", "cdg", "cds", "cgd", "cgg", "cgs", "csd", "csg", "css")
MASKS = ("ok", "ok_noise")  # bool arrays: operating point converged; noise run and fit good
NOISE_QUANTITIES = ("sth", "sfl", "af")
VIEWS = ("pin", "intrinsic", "internal-gate")

REQUIRED_META = (
    "schema_version", "device", "polarity", "pdk", "corner", "temperature_c",
    "w", "instance", "quantities", "simulator", "generator", "created", "confidential",
)


def required_quantities() -> list[str]:
    return [name for name, (_, req, _) in QUANTITIES.items() if req]
