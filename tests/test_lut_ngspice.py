"""ngspice back end on synthetic files: raw reader, netlist text, table assembly (no simulator needed)."""
import numpy as np
import pytest

from analog_omni.lut import LookupTable, schema
from analog_omni.lut.ngspice import BOLTZMANN, OPVARS, NgspiceConfig, assemble, netlist
from analog_omni.lut.rawfile import read_raw

DEV = "dev"


def write_raw(path, names, columns, binary=True, complex_=False, plotname="DC transfer characteristic"):
    npts = len(columns[0])
    head = [f"Title: synthetic", "Date: none", f"Plotname: {plotname}",
            f"Flags: {'complex' if complex_ else 'real'}", f"No. Variables: {len(names)}",
            f"No. Points: {npts}", "Variables:"]
    head += [f"\t{i}\t{n}\tvoltage" for i, n in enumerate(names)]
    if binary:
        head.append("Binary:")
        arr = np.array(columns, dtype=complex if complex_ else float).T
        if complex_:
            arr = np.stack([arr.real, arr.imag], axis=2).reshape(npts, -1)
        body = arr.astype("<f8").tobytes()
        path.write_bytes(("\n".join(head) + "\n").encode() + body)
    else:
        head.append("Values:")
        rows = []
        for p in range(npts):
            vals = [f"{float(c[p].real)!r},{float(c[p].imag)!r}" if complex_ else repr(float(c[p])) for c in columns]
            rows.append(f" {p}\t" + "\n\t".join(vals))
        path.write_text("\n".join(head) + "\n" + "\n".join(rows) + "\n")


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("complex_", [False, True])
def test_read_raw(tmp_path, binary, complex_):
    names = ["frequency", "v(out)", "i(@n.xm1.ndev[ids])"]
    cols = [np.array([1.0, 2.0, 3.0]), np.array([0.5, -0.25, 1e-30]), np.array([7.0, 8.0, 9.0])]
    if complex_:
        cols = [c + 1j * np.arange(3) for c in cols]
    write_raw(tmp_path / "x.raw", names, cols, binary=binary, complex_=complex_)
    plot = read_raw(tmp_path / "x.raw")[0]
    assert plot["names"] == names
    for n, c in zip(names, cols):
        np.testing.assert_array_equal(plot["data"][n], c)


def test_read_raw_two_plots(tmp_path):
    p1, p2 = tmp_path / "a.raw", tmp_path / "b.raw"
    write_raw(p1, ["v(a)"], [np.array([1.0, 2.0])])
    write_raw(p2, ["v(b)", "v(c)"], [np.array([3.0]), np.array([4.0])])
    (tmp_path / "ab.raw").write_bytes(p1.read_bytes() + p2.read_bytes())
    plots = read_raw(tmp_path / "ab.raw")
    assert [p["names"] for p in plots] == [["v(a)"], ["v(b)", "v(c)"]]
    np.testing.assert_array_equal(plots[1]["data"]["v(c)"], [4.0])


def make_cfg(polarity):
    return NgspiceConfig(device=DEV, polarity=polarity, pdk="synthetic", corner="tt", lib_file="x.lib",
                         lib_section="tt", l=[1e-6, 2e-6], vsb=[0.0, 0.2], vds=[0.0, 0.5, 1.0],
                         vgs=[0.0, 0.3, 0.6, 0.9], command=["true"],
                         noise={"fstart": 1.0, "fstop": 1e4, "points_per_decade": 1})


def test_netlist_pmos_signs_and_tags():
    text = netlist(make_cfg("p"), 0)
    assert "alter Vb dc = 0.2" in text and "alter Vb dc = 0\n" in text.replace("-0\n", "0\n")
    dc = [ln for ln in text.splitlines() if ln.startswith("dc Vg")]
    assert len(dc) == 2
    f = dc[0].split()
    assert [float(x) for x in f[2:5]] == [0.0, -0.9, -0.3] and [float(x) for x in f[6:9]] == [0.0, -1.0, -0.5]
    assert "let vd = -1*(" in text and "let vg = -1*(" in text
    assert "let tagv = 12 + jd*4 + jg" in text  # second vsb: base = 1 * 3 vds * 4 vgs
    # Noise loops run before the save list that would restrict their vectors.
    assert text.index("noise v(nid)") < text.index("save ")
    assert "XM1 d g s b dev w=1e-06 l=1e-06" in text


def test_netlist_nmos_signs():
    text = netlist(make_cfg("n"), 1)
    assert "alter Vb dc = -0.2" in text and "l=2e-06" in text
    f = [ln for ln in text.splitlines() if ln.startswith("dc Vg")][0].split()
    assert [float(x) for x in f[2:5]] == [0.0, 0.9, 0.3]


def pattern(il, k, jd, jg):
    return 1e-9 * ((il + 1) * 1000 + (k + 1) * 100 + (jd + 1) * 10 + (jg + 1))


def fake_workdir(tmp_path, cfg, drop_tag=None, shuffle=True):
    s = cfg.sign
    nl, nb, nd, ng = len(cfg.l), len(cfg.vsb), len(cfg.vds), len(cfg.vgs)
    pre = f"@n.xm1.n{DEV}"
    freqs = np.logspace(0, 4, 5)
    rng = np.random.default_rng(0)
    for il in range(nl):
        noise_rows = []
        for k in range(nb):
            jd, jg = np.meshgrid(np.arange(nd), np.arange(ng), indexing="ij")
            jd, jg = jd.ravel(), jg.ravel()  # vgs inner, vds outer
            idt = pattern(il, k, jd, jg)
            cols = {"v(v-sweep)": s * np.asarray(cfg.vgs)[jg],
                    "v(g)": s * np.asarray(cfg.vgs)[jg], "v(d)": s * np.asarray(cfg.vds)[jd],
                    "v(s)": np.zeros(jd.size), "v(b)": np.full(jd.size, -s * cfg.vsb[k]),
                    "i(vd)": -s * idt, "i(vg)": -s * 1e-3 * idt}
            for q in OPVARS["psp103"]:
                cols[f"i({pre}[{q}])"] = np.full(jd.size, 1e-15)
            cols[f"i({pre}[gm])"] = 2 * idt
            cols[f"i({pre}[gds])"] = 3 * idt
            cols[f"i({pre}[gmb])"] = 4 * idt
            cols[f"i({pre}[cgg])"] = 1e-15 * (1 + jg)
            cols[f"i({pre}[rg])"] = np.full(jd.size, 100.0)
            cols[f"i({pre}[lp_rse])"] = np.zeros(jd.size)
            cols[f"i({pre}[lp_rde])"] = np.zeros(jd.size)
            write_raw(tmp_path / f"dc_L{il}_V{k}.raw", list(cols), list(cols.values()))
            for p in range(jd.size):
                tag = k * nd * ng + jd[p] * ng + jg[p]
                if tag == drop_tag:
                    continue
                sth_rg = 1e-24 * (1 + 0.01 * tag) * (1 + il)
                spec = 1e-22 / freqs + sth_rg  # corner ~100 Hz, band reaches 10x it
                noise_rows += [(f, np.sqrt(v), tag) for f, v in zip(freqs, spec)]
        if shuffle:
            blocks = [noise_rows[i:i + 5] for i in range(0, len(noise_rows), 5)]
            order = rng.permutation(len(blocks))
            noise_rows = [r for b in order for r in blocks[b]]
        np.savetxt(tmp_path / f"noise_L{il}.txt", np.array(noise_rows))
    return tmp_path


@pytest.mark.parametrize("polarity", ["n", "p"])
def test_assemble_layout_signs_and_noise(tmp_path, polarity):
    cfg = make_cfg(polarity)
    t = assemble(cfg, fake_workdir(tmp_path, cfg))
    t.validate()
    assert t.meta["problems"] == []
    il, k, jd, jg = np.meshgrid(*(np.arange(n) for n in t.shape), indexing="ij")
    ref = pattern(il, k, jd, jg)
    np.testing.assert_allclose(t.data["id"], ref, rtol=1e-12)
    np.testing.assert_allclose(t.data["ig"], 1e-3 * ref, rtol=1e-12)
    np.testing.assert_allclose(t.data["gm"], 2 * ref, rtol=1e-12)
    np.testing.assert_allclose(t.data["gmb"], 4 * ref, rtol=1e-12)
    np.testing.assert_allclose(t.data["cgg"], 1e-15 * (1 + jg) + 3e-15, rtol=1e-12)  # + cgsol, cgdol, lp_cgbov (1e-15 each)
    tag = k * 3 * 4 + jd * 4 + jg
    sth_rg = 1e-24 * (1 + 0.01 * tag) * (1 + il)
    expected = sth_rg - 4 * BOLTZMANN * 300.15 * 100.0 * (2 * ref) ** 2
    np.testing.assert_allclose(t.data["sth"], expected, rtol=1e-6)
    np.testing.assert_allclose(t.data["sfl"], 1e-22, rtol=1e-5)
    assert t.data["ok_noise"].all()
    assert t.meta["series_elements"]["rg"]


def test_assemble_flags_missing_noise(tmp_path):
    cfg = make_cfg("n")
    t = assemble(cfg, fake_workdir(tmp_path, cfg, drop_tag=5))
    t.validate()
    assert any("without a full spectrum" in p for p in t.meta["problems"])
    # tag 5 = (k=0, jd=1, jg=1) in both lengths
    assert not t.data["ok_noise"][0, 0, 1, 1] and not t.data["ok_noise"][1, 0, 1, 1]
    assert np.isnan(t.data["sth"][0, 0, 1, 1]) and t.data["ok"][0, 0, 1, 1]
    assert t.data["ok_noise"].sum() == t.data["ok_noise"].size - 2


def test_assemble_round_trip(tmp_path):
    cfg = make_cfg("p")
    work = fake_workdir(tmp_path / "w", cfg) if (tmp_path / "w").mkdir() is None else None
    t = assemble(cfg, work)
    u = LookupTable.load(t.save(tmp_path / "t.npz"))
    for n in t.data:
        np.testing.assert_array_equal(u.data[n], t.data[n])
    assert set(schema.required_quantities()) <= set(u.data)
