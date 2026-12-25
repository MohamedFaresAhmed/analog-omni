"""Spectre adapter on synthetic PSF ASCII files (no simulator; the file layout is assumed)."""
import numpy as np
import pytest

from analog_omni.lut.psf import read_psf
from analog_omni.lut.spectre import (SpectreConfig, assemble, dc_name, netlist, noise_name,
                                     pin_capacitances, write_run_folder)


def psf_swept(path, sweep_name, sweep_vals, traces):
    lines = ['HEADER', '"PSFversion" "1.00"', '"simulator" "spectre"', 'TYPE',
             '"sweep" FLOAT DOUBLE PROP(', '"key" "sweep"', ')',
             '"V" FLOAT DOUBLE PROP(', '"units" "V"', '"key" "node"', ')',
             '"I" FLOAT DOUBLE PROP(', '"units" "A"', '"key" "branch"', ')',
             'SWEEP', f'"{sweep_name}" "sweep" PROP(', '"units" "V"', ')', 'TRACE']
    lines += [f'"{n}" "V"' for n in traces]
    lines.append('VALUE')
    for p, x in enumerate(sweep_vals):
        lines.append(f'"{sweep_name}" {x:.16e}')
        for n, arr in traces.items():
            v = arr[p]
            lines.append(f'"{n}" ({v.real:.16e} {v.imag:.16e})' if isinstance(v, complex) else f'"{n}" {v:.16e}')
    lines.append('END')
    path.write_text("\n".join(lines) + "\n")


def test_read_psf_swept_real_and_complex(tmp_path):
    psf_swept(tmp_path / "a.dc", "dc", [0.0, 0.5], {"Vd:p": np.array([1e-3, -2e-3]),
                                                     "M1:gm": np.array([3.0, 4.0])})
    psf = read_psf(tmp_path / "a.dc")
    assert psf["sweep"] == "dc" and psf["values"]["M1:gm"] == [3.0, 4.0]
    psf_swept(tmp_path / "b.ac", "freq", [1.0], {"out": [complex(1e-9, -2e-9)]})
    assert read_psf(tmp_path / "b.ac")["values"]["out"] == [complex(1e-9, -2e-9)]


def test_pin_capacitances_match_low_frequency_admittance():
    rng = np.random.default_rng(3)
    gm, gds, gmb = 7e-4, 3e-5, 1e-4
    g = np.array([[0, 0, 0], [gm, gds, -(gm + gds + gmb)], [-gm, -gds, gm + gds + gmb]])
    c = np.array([[1.7e-15, -2e-16, -1.5e-15], [-2.1e-16, 6.9e-16, 1.3e-18], [-1.25e-15, -6.9e-18, 2.06e-15]])
    c = c * (1 + 0.1 * rng.standard_normal((3, 3)))
    rd, rs = 45.0, 52.0
    w = 2 * np.pi * 1e3
    r = np.diag([0.0, rd, rs])
    y = g + 1j * w * c
    y_pin = np.linalg.solve(np.eye(3) + y @ r, y)
    np.testing.assert_allclose(pin_capacitances(c, g, rd, rs), y_pin.imag / w, rtol=1e-8, atol=1e-24)
    np.testing.assert_allclose(y_pin.real, np.linalg.solve(np.eye(3) + g @ r, g), rtol=1e-9, atol=1e-18)
    d = 1 + (gm + gmb + gds) * rs + gds * rd
    assert y_pin.real[1, 0] == pytest.approx(gm / d, rel=1e-9)


def make_cfg(polarity, **kw):
    base = dict(device="dev", polarity=polarity, pdk="synthetic", corner="tt", include='include "m.scs" section=tt',
                l=[1e-6, 2e-6], vsb=[0.0, 0.2], vds=[0.1, 0.6], vgs=[0.0, 0.4, 0.8],
                noise={"fstart": 1.0, "fstop": 1e4, "points_per_decade": 1})
    base.update(kw)
    return SpectreConfig(**base)


def test_netlist_pmos():
    text = netlist(make_cfg("p"), 1)
    assert "ab1 alter dev=Vb param=dc value=0.2" in text
    assert "ad0_1 alter dev=Vd param=dc value=-0.6" in text
    assert "dc_b0_d0 dc dev=Vg param=dc values=[0 -0.4 -0.8]" in text and "-0 " not in text and "=-0\n" not in text
    assert text.count(" noise dev=Vg") == 2 * 2 * 5
    assert "nz_b1_d1_f4 (nid 0) noise dev=Vg param=dc values=" in text and "freq=10000" in text
    assert "M1 (d g s b) dev w=1e-06 l=2e-06" in text
    assert "save M1:gm M1:gds M1:gmbs" in text


def test_run_folder(tmp_path):
    folder = write_run_folder(make_cfg("n"), tmp_path / "run")
    assert sorted(p.name for p in folder.iterdir()) == ["lut_L0.scs", "lut_L1.scs", "run_lut.sh"]
    sh = (folder / "run_lut.sh").read_text()
    assert sh.startswith("#!/bin/bash") and "-format psfascii" in sh
    assert 'SPECTRE="${SPECTRE:-spectre}"' in sh and "{spectre}" not in sh and "${i%.scs}" in sh


def pattern(il, k, jd, jg):
    return 1e-6 * ((il + 1) * 1000 + (k + 1) * 100 + (jd + 1) * 10 + (jg + 1))


def fake_results(tmp_path, cfg, rs=0.0, rd=0.0):
    s = cfg.sign
    freqs = cfg.frequencies
    for il in range(len(cfg.l)):
        folder = tmp_path / f"lut_L{il}.raw"
        folder.mkdir(parents=True)
        for k, vsb in enumerate(cfg.vsb):
            for jd, vds in enumerate(cfg.vds):
                jg = np.arange(len(cfg.vgs))
                sweep = s * np.asarray(cfg.vgs)
                order = np.argsort(sweep)  # Spectre writes the values sorted
                idt = pattern(il, k, jd, jg)
                tr = {"g": sweep, "d": np.full(jg.size, s * vds), "s": np.zeros(jg.size),
                      "b": np.full(jg.size, -s * vsb), "Vd:p": -s * idt, "Vg:p": -s * 1e-6 * idt}
                op = {"gm": 2 * idt, "gds": 0.1 * idt, "gmbs": 0.3 * idt, "ids": idt,
                      "cgg": 1e-15 * (1 + jg), "cgd": np.full(jg.size, -2e-16), "cgs": np.full(jg.size, -5e-16),
                      "cdg": np.full(jg.size, -3e-16), "cdd": np.full(jg.size, 4e-16), "cds": np.full(jg.size, 1e-18),
                      "csg": np.full(jg.size, -6e-16), "csd": np.full(jg.size, -1e-18), "css": np.full(jg.size, 9e-16),
                      "cjd": np.full(jg.size, 1e-16), "cjs": np.full(jg.size, 2e-16),
                      "rseff": np.full(jg.size, rs), "rdeff": np.full(jg.size, rd), "rgate": np.full(jg.size, 0.04),
                      "vth": np.full(jg.size, s * 0.4), "vdsat": np.full(jg.size, s * 0.1)}
                tr.update({f"M1:{n}": v for n, v in op.items()})
                psf_swept(folder / f"{dc_name(k, jd)}.dc", "dc", sweep[order], {n: v[order] for n, v in tr.items()})
                for m, f in enumerate(freqs):
                    spec = 1e-22 / f + 1e-24 * (1 + jg)
                    psf_swept(folder / f"{noise_name(k, jd, m)}.noise", "dc", sweep[order],
                              {"out": np.sqrt(spec)[order]})
    return tmp_path


@pytest.mark.parametrize("polarity", ["n", "p"])
def test_assemble_signs_order_and_caps(tmp_path, polarity):
    signs = {"gm": 1, "gds": 1, "gmb": 1, "vth": -1, "vdsat": -1}
    cfg = make_cfg(polarity, pmos_signs=signs if polarity == "p" else {})
    t = assemble(cfg, fake_results(tmp_path, cfg))
    t.validate()
    assert t.meta["problems"] == []
    il, k, jd, jg = np.meshgrid(*(np.arange(n) for n in t.shape), indexing="ij")
    ref = pattern(il, k, jd, jg)
    np.testing.assert_allclose(t.data["id"], ref, rtol=1e-12)
    np.testing.assert_allclose(t.data["gm"], 2 * ref, rtol=1e-12)
    np.testing.assert_allclose(t.data["cgg"], 1e-15 * (1 + jg), rtol=1e-12)
    np.testing.assert_allclose(t.data["cgs"], 5e-16, rtol=1e-12)    # off-diagonal negated
    np.testing.assert_allclose(t.data["cds"], -1e-18, rtol=1e-12)   # may be negative; no sign games
    np.testing.assert_allclose(t.data["cdd"], 5e-16, rtol=1e-12)    # + cjd
    np.testing.assert_allclose(t.data["css"], 11e-16, rtol=1e-12)   # + cjs
    np.testing.assert_allclose(t.data["vth"], 0.4, rtol=1e-12)
    np.testing.assert_allclose(t.data["sfl"], 1e-22, rtol=1e-5)
    kt4 = 4 * 1.380649e-23 * 300.15
    np.testing.assert_allclose(t.data["sth"], 1e-24 * (1 + jg) - kt4 * 0.04 * (2 * ref) ** 2, rtol=1e-5)


def test_assemble_pin_view_with_series_resistors(tmp_path):
    cfg = make_cfg("n")
    t = assemble(cfg, fake_results(tmp_path, cfg, rs=50.0, rd=30.0))
    il, k, jd, jg = np.meshgrid(*(np.arange(n) for n in t.shape), indexing="ij")
    ref = pattern(il, k, jd, jg)
    d = 1 + (2 + 0.3 + 0.1) * ref * 50.0 + 0.1 * ref * 30.0
    np.testing.assert_allclose(t.data["gm"], 2 * ref / d, rtol=1e-12)
    np.testing.assert_allclose(t.native["pin_factor_d"], d, rtol=1e-12)
    assert np.all(np.abs(t.data["cgs"] - 5e-16) > 0)  # resistors move the matrix


def test_assemble_refuses_unverified_pmos_signs(tmp_path):
    with pytest.raises(ValueError, match="pmos_signs"):
        assemble(make_cfg("p"), tmp_path)


def test_pin_capacitances_with_gate_resistance():
    gm, gds, gmb = 2e-4, 1e-5, 3e-5
    g = np.array([[0, 0, 0], [gm, gds, -(gm + gds + gmb)], [-gm, -gds, gm + gds + gmb]])
    c = np.array([[1.3e-15, -3e-16, -9e-16], [-3.1e-16, 5e-16, -2e-17], [-9.5e-16, -1e-17, 1.4e-15]])
    rg, rd, rs = 100.0, 0.0, 0.0
    w = 2 * np.pi * 1e3
    r = np.diag([rg, rd, rs])
    y = g + 1j * w * c
    y_pin = np.linalg.solve(np.eye(3) + y @ r, y)
    np.testing.assert_allclose(pin_capacitances(c, g, rd, rs, rg), y_pin.imag / w, rtol=1e-8, atol=1e-25)
    # gate row unchanged; drain row moves by gm*rg*C_g* (the ngspice probe's first-order term)
    cp = pin_capacitances(c, g, rd, rs, rg)
    np.testing.assert_allclose(cp[0], c[0], rtol=1e-12)
    np.testing.assert_allclose(cp[1], c[1] - gm * rg * c[0], rtol=1e-9)


def test_ac_check_netlist_and_measured_matrix():
    from analog_omni.lut.spectre import AC_FREQS, ac_check_netlist, capacitance_measured

    text = ac_check_netlist(make_cfg("n"), [(1e-6, 0.0, 0.6, 0.6), (2e-6, 0.2, 0.1, 0.9)])
    assert text.count(" ac values=") == 6 and "op_p1 info what=oppoint where=rawfile" in text
    assert "m1ss alter dev=Vs param=mag value=1" in text and "m1sd alter dev=Vd param=mag value=0" in text and "pl1 alter param=lmos value=2e-06" in text
    cq = np.array([[1.0, -0.2, -0.5], [-0.3, 0.6, -0.01], [-0.6, -0.02, 0.9]]) * 1e-15
    ac = {}
    for j, t in enumerate("gds"):
        ac[t] = {f"V{x}:p": [-1j * 2 * np.pi * f * cq[i, j] for f in AC_FREQS] for i, x in enumerate("gds")}
    m = capacitance_measured(ac)
    np.testing.assert_allclose(m, np.where(np.eye(3, dtype=bool), cq, -cq), rtol=1e-12)
