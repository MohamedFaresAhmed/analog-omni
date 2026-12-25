"""Reader E (interp.read_e): synthetic EKV-like device, no simulator."""
import numpy as np
import pytest

from analog_omni.lut import LookupTable, schema
from analog_omni.lut.interp import _interpolate_local, interpolate, read_e, reader_spec, vds_ratio_tables

VT = 0.02585
N_SLOPE = 1.3
L_NODES = np.array([0.13, 0.15, 0.18, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]) * 1e-6
AXES = {"l": L_NODES, "vsb": np.array([0.0, 0.2, 0.4]),
        "vds": np.linspace(0.0, 1.2, 49), "vgs": np.linspace(0.0, 1.2, 49)}


def vth(l, vsb):
    """Curved roll-off in L plus body effect."""
    return 0.45 - 0.12 * np.exp(-l / 0.25e-6) + 0.4 * (np.sqrt(0.8 + vsb) - np.sqrt(0.8))


def ekv(l, vsb, vds, vgs, offset=0.0):
    """id, gm and gds(vds=0) of an EKV-like device; offset scales a gate-like id0 < 0."""
    vp = (vgs - vth(l, vsb)) / N_SLOPE
    a, b = vp / (2 * VT), (vp - vds) / (2 * VT)
    lf, lr = np.logaddexp(0, a), np.logaddexp(0, b)
    sa, sb = 1 / (1 + np.exp(-a)), 1 / (1 + np.exp(-b))
    ispec = 2 * N_SLOPE * 300e-6 * VT ** 2 * (1e-6 / l)
    i = ispec * (lf ** 2 - lr ** 2)
    gm = ispec * (2 * lf * sa - 2 * lr * sb) / (2 * VT * N_SLOPE)
    gds0 = ispec * 2 * lf * sa / (2 * VT)
    i0 = -offset * 1e-12 * np.exp(vgs / 0.12) * (l / 1e-6)
    return i + i0, gm + i0 / 0.12, gds0


def make(offset=0.0, axes=AXES):
    g = np.meshgrid(*(axes[a] for a in ("l", "vsb", "vds", "vgs")), indexing="ij")
    idd, gm, _ = ekv(*g, offset=offset)
    _, _, gds0 = ekv(g[0], g[1], 0.0 * g[2], g[3])
    gds = np.broadcast_to(gds0[:, :, :1, :], idd.shape).copy()   # only vds = 0 is used by the ratio
    return {"id": idd, "gm": gm, "gds": gds}


def rel(a, b):
    return np.abs(a - b) / np.abs(b)


def read(data, name, *pts, axes=AXES):
    return read_e(axes, data, name, *pts, allow_log=True, l_scale="log")


def test_local_pchip_equals_global_pchip_on_each_axis():
    rng = np.random.default_rng(3)
    ax = dict(AXES, vsb=np.linspace(0.0, 1.2, 7))
    n = 2000
    p = {"l": np.exp(rng.uniform(np.log(L_NODES[0]), np.log(L_NODES[-1]), n)), "vsb": rng.uniform(0, 1.2, n),
         "vds": rng.uniform(0, 1.2, n), "vgs": rng.uniform(0, 1.2, n)}
    shape = tuple(ax[a].size for a in ("l", "vsb", "vds", "vgs"))
    for k, a in enumerate(("l", "vsb", "vds", "vgs")):
        x = np.log(ax[a]) if a == "l" else ax[a]
        f = np.sin(5 * (x - x[0]) / (x[-1] - x[0]) * 3) + 0.3 * x / x[-1]
        sh = [1, 1, 1, 1]
        sh[k] = -1
        got = _interpolate_local(ax, np.broadcast_to(f.reshape(sh), shape), p["l"], p["vsb"], p["vds"], p["vgs"],
                                 allow_log=False)
        # the same curve placed along vgs, read by the global PCHIP of reader A
        ax_g = dict(ax, vgs=x)
        along = np.broadcast_to(f[None, None, None, :], shape[:3] + (f.size,))
        q = np.log(p["l"]) if a == "l" else p[a]
        ref = interpolate(ax_g, along, p["l"], p["vsb"], p["vds"], q, method="pchip")
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14, err_msg=a)


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_first_vds_cell_in_weak_inversion(offset):
    data = make(offset)
    n = 400
    rng = np.random.default_rng(5)
    l = rng.choice(L_NODES, n)
    vsb = rng.choice(AXES["vsb"], n)
    vds = rng.uniform(0.001, 0.024, n)
    vgs = vth(l, vsb) - rng.uniform(0.05, 0.2, n)                    # weak inversion
    ref_id, ref_gm, _ = ekv(l, vsb, vds, vgs, offset)
    id0, gm0, _ = ekv(l, vsb, 0.0 * vds, vgs, offset)
    # errors against the part that varies with vds: with the offset, id itself crosses zero here
    assert np.max(np.abs(read(data, "id", l, vsb, vds, vgs) - ref_id) / np.abs(ref_id - id0)) < 0.01
    assert np.max(np.abs(read(data, "gm", l, vsb, vds, vgs) - ref_gm) / np.abs(ref_gm - gm0)) < 0.02
    if offset == 0.0:
        old = interpolate(AXES, data["id"], l, vsb, vds, vgs, method="pchip-log")   # reader A
        assert np.max(rel(old, ref_id)) > 0.05


def test_nonzero_id_at_vds0_is_kept():
    data = make(offset=1.0)
    assert np.all(data["id"][:, :, 0, :] < 0)
    y0, r = vds_ratio_tables(AXES, data, "id")
    np.testing.assert_array_equal(y0[:, :, 0, :], data["id"][:, :, 0, :])
    np.testing.assert_allclose(r[:, :, 0, :], data["gds"][:, :, 0, :])
    l, vsb, vgs = L_NODES[4], 0.2, 0.3
    assert read(data, "id", l, vsb, 0.0, vgs) == pytest.approx(ekv(l, vsb, 0.0, vgs, 1.0)[0], rel=1e-12)


def test_gm_ratio_limit_is_the_vgs_derivative_of_gds0():
    data = make()
    _, r = vds_ratio_tables(AXES, data, "gm")
    g = np.meshgrid(L_NODES, AXES["vsb"], AXES["vgs"], indexing="ij")
    h = 1e-6
    exact = (ekv(g[0], g[1], 0.0, g[2] + h)[2] - ekv(g[0], g[1], 0.0, g[2] - h)[2]) / (2 * h)
    weak = g[2] < vth(g[0], g[1]) - 0.05
    assert np.max(rel(r[:, :, 0, :][weak], exact[weak])) < 0.01


def test_offgrid_l_with_curved_vth():
    data = make()
    n = 600
    rng = np.random.default_rng(7)
    k = rng.integers(0, L_NODES.size - 1, n)
    l = np.exp(np.log(L_NODES[k]) + rng.uniform(0.2, 0.8, n) * np.log(L_NODES[k + 1] / L_NODES[k]))
    vsb = rng.choice(AXES["vsb"], n)
    vds = rng.choice(AXES["vds"][8:], n)
    vgs = vth(l, vsb) - rng.uniform(0.0, 0.15, n)
    ref = ekv(l, vsb, vds, vgs)[0]
    e_e = rel(read(data, "id", l, vsb, vds, vgs), ref)
    e_a = rel(interpolate(AXES, data["id"], l, vsb, vds, vgs, method="pchip-log"), ref)
    assert np.mean(e_e <= 0.01) == 1.0
    assert np.mean(e_a <= 0.01) < 0.95
    assert np.percentile(e_e, 95) < 0.25 * np.percentile(e_a, 95)


def test_exact_at_grid_nodes():
    data = make(offset=1.0)
    rng = np.random.default_rng(9)
    idx = [rng.integers(0, AXES[a].size, 300) for a in ("l", "vsb", "vds", "vgs")]
    pts = [AXES[a][i] for a, i in zip(("l", "vsb", "vds", "vgs"), idx)]
    for name in ("id", "gm"):
        np.testing.assert_allclose(read(data, name, *pts), data[name][tuple(idx)], rtol=1e-12, atol=1e-30)


def test_nan_outside_grid_and_beside_masked_points():
    data = make()
    assert np.all(np.isnan(read(data, "id", [0.1e-6, 0.2e-6, 0.2e-6], [0.0, -0.1, 0.0],
                                [0.3, 0.3, 1.3], [0.5, 0.5, 0.5])))
    pt = (np.sqrt(L_NODES[1] * L_NODES[2]), 0.0, AXES["vds"][12] + 0.01, AXES["vgs"][20] + 0.01)
    inside = {k: v.copy() for k, v in data.items()}
    inside["id"][3, 0, 12, 20] = np.nan                     # L node 3: the far end of the 4-node L stencil
    assert np.isnan(read(inside, "id", *pt))
    outside = {k: v.copy() for k, v in data.items()}
    outside["id"][4, 0, 12, 20] = np.nan                    # L node 4: beyond it
    assert np.isfinite(read(outside, "id", *pt))
    on_node = (L_NODES[2], 0.0, AXES["vds"][12], AXES["vgs"][20])          # a node beside it stays exact
    assert read(inside, "id", *on_node) == pytest.approx(data["id"][2, 0, 12, 20], rel=1e-12)


def test_small_negative_gm_at_low_vgs_keeps_the_log_blend_near_the_point():
    g = np.meshgrid(*(AXES[a] for a in ("l", "vsb", "vds", "vgs")), indexing="ij")
    gm = 1e-9 * np.exp(5 * g[3]) * np.exp(-3 * g[1])
    gm[:, :, :, 0] = -1e-12                                      # small negative gm at vgs = 0 only
    rng = np.random.default_rng(11)
    n = 200
    p = (np.full(n, L_NODES[5]), rng.uniform(0.02, 0.38, n), np.full(n, AXES["vds"][20]),
         rng.uniform(0.5, 0.7, n))
    ref = 1e-9 * np.exp(5 * p[3]) * np.exp(-3 * p[1])
    np.testing.assert_allclose(_interpolate_local(AXES, gm, *p, allow_log=True), ref, rtol=1e-9)
    old = interpolate(AXES, gm, *p, method="pchip-log")         # reader A's whole-row rule: linear in vsb
    assert np.max(rel(old, ref)) > 1e-2
    near = _interpolate_local(AXES, gm, p[0][:5], p[1][:5], p[2][:5], np.full(5, 0.03), allow_log=True)
    assert np.all(np.isfinite(near))                             # the stencil holds the negative node
    # through the vds ratio: gm with the negative low-vgs values, gds0 positive
    data = make()
    data["gm"][:, :, :, 0] = -1e-12
    l, vsb, vds, vgs = L_NODES[6], 0.1, 0.3, rng.uniform(0.5, 0.7, n)
    np.testing.assert_allclose(read(data, "gm", l, vsb, vds, vgs), ekv(l, vsb, vds, vgs)[1], rtol=0.02)


def test_ratio_and_reader_arguments():
    with pytest.raises(ValueError):
        vds_ratio_tables(dict(AXES, vds=AXES["vds"][1:]), {k: v[:, :, 1:] for k, v in make().items()}, "id")
    with pytest.raises(ValueError):
        vds_ratio_tables(AXES, make(), "cgg")
    with pytest.raises(ValueError):
        reader_spec("B")
    assert reader_spec("E")["vds_ratio"] == ["id", "gm"]


# ------------------------------------------------------------------- status()
SAX = {"l": L_NODES, "vsb": np.linspace(0.0, 1.2, 7), "vds": np.linspace(0.0, 1.2, 25),
       "vgs": np.linspace(0.0, 1.2, 25)}


def status_table(masked=()):
    """A schema-valid table on SAX; every point in ``masked`` has ok and ok_noise false."""
    g = np.meshgrid(*(SAX[a] for a in schema.AXES), indexing="ij")
    base = make(axes=SAX)
    data = {}
    for name, (unit, required, _) in schema.QUANTITIES.items():
        if required or name in ("af", "ig"):
            data[name] = 1e-6 * (1 + g[3]) * (1 + 0.1 * g[2]) * (1 + 0.05 * g[1]) * (1e-6 / g[0])
    data.update(base)
    ok = np.ones(g[0].shape, dtype=bool)
    for m in masked:
        ok[m] = False
    data["ok"], data["ok_noise"] = ok, ok.copy()
    for name in data:
        if name not in schema.MASKS:
            data[name] = np.where(ok, data[name], np.nan)
    meta = {"schema_version": schema.SCHEMA_VERSION, "device": "nmos", "polarity": "n", "pdk": "synthetic",
            "corner": "tt", "temperature_c": 27.0, "w": 1e-6, "instance": {"w": 1e-6, "ng": 1},
            "quantities": {n: {"unit": schema.QUANTITIES[n][0], "view": "pin", "source": "synthetic"}
                           for n in data if n not in schema.MASKS},
            "simulator": {"name": "none"}, "generator": {"name": "test"}, "created": "2026-12-25T00:00:00Z",
            "confidential": False}
    return LookupTable(axes=dict(SAX), data=data, meta=meta).validate()


NAMES = ("id", "gm", "gds", "cgg", "ig", "sth", "sfl")


def test_status_matches_lookup_at_each_stencil_position_on_each_axis():
    lower = {"l": 5, "vsb": 2, "vds": 10, "vgs": 12}
    pt = (np.sqrt(L_NODES[5] * L_NODES[6]), 0.5, 0.52, 0.61)    # inside cell (5, 2, 10, 12) on every axis
    for k, a in enumerate(schema.AXES):
        for off in (-2, -1, 0, 1, 2, 3):
            node = [lower[b] for b in schema.AXES]
            node[k] += off
            t = status_table([tuple(node)])
            for name in NAMES:
                st = t.status(*pt, name=name)
                got = t.lookup(name, *pt)
                assert (st != 0) == np.isnan(got), (a, off, name)
            in_stencil = -1 <= off <= 2
            assert np.isnan(t.lookup("cgg", *pt)) == in_stencil, (a, off)
            assert t.status(*pt) == (2 if in_stencil else 0), (a, off)


def test_status_matches_lookup_with_random_masks():
    rng = np.random.default_rng(13)
    shape = tuple(SAX[a].size for a in schema.AXES)
    masked = [tuple(int(rng.integers(0, s)) for s in shape) for _ in range(60)]
    masked += [(int(rng.integers(0, shape[0])), int(rng.integers(0, shape[1])), 0, int(rng.integers(0, shape[3])))
               for _ in range(10)]                                    # vds = 0 nodes feed the ratio of id and gm
    t = status_table(masked)
    n = 4000
    pts = [np.exp(rng.uniform(np.log(L_NODES[0]) - 0.05, np.log(L_NODES[-1]) + 0.05, n)),
           rng.uniform(-0.05, 1.25, n), rng.uniform(0.0, 1.25, n), rng.uniform(0.0, 1.2, n)]
    on = rng.random(n) < 0.2                                          # some points exactly on nodes
    for k, a in enumerate(schema.AXES):
        pts[k] = np.where(on, SAX[a][rng.integers(0, SAX[a].size, n)], pts[k])
    for name in NAMES:
        st = t.status(*pts, name=name)
        got = t.lookup(name, *pts)
        np.testing.assert_array_equal(st != 0, np.isnan(got), err_msg=name)
        assert np.any(st == 2) and np.any(st == 1) and np.any(st == 0)


# ------------------------------------------------------------ step 3 validator
def ekv_table():
    """status_table's grid with id, gm and gds from the EKV device (n-equivalent)."""
    return status_table()


def holdout(t, n=150, seed=21):
    from analog_omni.lut.validate import sample_points

    pts = sample_points(t.axes, n, seed=seed)
    idd, gm, _ = ekv(pts["l"], pts["vsb"], pts["vds"], pts["vgs"])
    vdsat = 2 * VT + np.maximum(pts["vgs"] - vth(pts["l"], pts["vsb"]), 0) / N_SLOPE
    return pts, {"id": idd, "gm": gm, "vdsat": vdsat}


def test_protocol_covers_reader_and_the_three_checks():
    from analog_omni.lut.validate import protocol

    p = protocol()
    assert p["reader"]["name"] == "E" and p["on_grid_current_atol"] == 2e-12
    assert p["id_gate_referred"]["v"] == 1e-3
    assert p["sizing"]["peak_fraction"] == 0.8 and p["sizing"]["id_floor"] == 1e-9 and p["sizing"]["rtol"] == 0.01


def test_id_gate_referred_rule_and_plain_rate():
    from analog_omni.lut.validate import compare

    t = ekv_table()
    pts, ref = holdout(t)
    shifted = dict(ref, id=ref["id"] + 0.5e-3 * ref["gm"])          # 0.5 mV of gate voltage everywhere
    q = compare(t, pts, shifted)["quantities"]["id"]
    assert q["pass"] > 0.99                                          # within 1 mV
    assert q["pass_plain"] < q["pass"]                               # the plain rate shows the effect
    assert all("pass_plain" in v for v in q["by_region"].values())
    far = dict(ref, id=ref["id"] + 2e-3 * ref["gm"] + 0.02 * np.abs(ref["id"]))
    assert compare(t, pts, far)["quantities"]["id"]["pass"] < 0.5


def test_on_grid_current_allowance_is_fixed_at_2e_12():
    from analog_omni.lut.validate import compare

    t = ekv_table()
    pts, ref = holdout(t)
    on = pts["on_grid"]
    got = t.lookup("id", pts["l"], pts["vsb"], pts["vds"], pts["vgs"])
    exact = dict(ref, id=np.where(on, got, ref["id"]))
    assert compare(t, pts, exact)["on_grid"]["id"]["pass"]
    off_by = dict(exact, id=np.where(on, got + 5e-12, ref["id"]))   # below the old 1e-11, above 2e-12
    og = compare(t, pts, off_by)["on_grid"]["id"]
    expected = on & (5e-12 > 1e-6 * np.abs(got) + 2e-12)             # beyond rtol 1e-6 plus 2e-12 A
    assert expected.any() and not og["pass"] and og["atol"] == 2e-12
    assert len(og["failed"]) == int(expected.sum())


def test_sizing_check():
    from analog_omni.lut.validate import sizing_check

    t = ekv_table()
    pts, ref = holdout(t, n=250)
    sz = sizing_check(t, pts, ref)
    assert sz["n_gated"] >= 20 and sz["accepted"] and sz["no_solution_gated"] == 0
    assert sz["pass"] >= 0.95
    assert sz["ungated"]["triode"] > 0 and sz["ungated"]["above_peak_fraction"] > 0
    worse = dict(ref, id=ref["id"] * 1.03)                           # same gm/ID target, id off by 3 %
    worse["gm"] = ref["gm"] * 1.03
    assert sizing_check(t, pts, worse)["pass"] < 0.5
    # a target the table cannot reach counts as a miss, not as a skipped point
    with np.errstate(divide="ignore", invalid="ignore"):
        low = dict(ref, gm=ref["gm"] * np.where(ref["gm"] / ref["id"] < 8, 0.2, 1.0))
    s2 = sizing_check(t, pts, low)
    assert s2["no_solution_gated"] > 0 and s2["pass"] < sz["pass"]


def test_sizing_gate_needs_id_ref_above_the_floor():
    from analog_omni.lut.validate import SIZING, sizing_check

    t = ekv_table()
    pts, ref = holdout(t, n=250)
    sz = sizing_check(t, pts, ref)
    assert "id_ref > id_floor" in SIZING["gate"]
    # references below 1 nA with a low gm/ID (as gate leakage gives) are reported, never gated
    low = ref["id"] < SIZING["id_floor"]
    assert low.any()
    leaky = dict(ref, gm=np.where(low, ref["gm"] * 0.05, ref["gm"]))
    s2 = sizing_check(t, pts, leaky)
    assert s2["n_gated"] == sz["n_gated"] and s2["pass"] == sz["pass"]
    assert s2["ungated"]["below_id_floor"] > 0
