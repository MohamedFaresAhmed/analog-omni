"""Local-stencil interpolation (interp.Scheme): synthetic EKV-like device, no simulator."""
import numpy as np
import pytest

from analog_omni.lut.interp import (Scheme, interpolate, interpolate_local, lookup_local,
                                    vds_ratio_tables)

VT = 0.02585
N_SLOPE = 1.3
L_NODES = np.array([0.13, 0.15, 0.18, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]) * 1e-6
AXES = {"l": L_NODES, "vsb": np.array([0.0, 0.2, 0.4]),
        "vds": np.linspace(0.0, 1.2, 49), "vgs": np.linspace(0.0, 1.2, 49)}
LIN = Scheme(vds="linear", l="linear", vsb="linear", vds_ratio=True)          # variant B
D = Scheme(vds="pchip", l="pchip", vsb="linear", vds_ratio=True)              # variant D
E = Scheme(vds="pchip", l="pchip", vsb="pchip", vds_ratio=True)               # variant E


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


def make(offset=0.0):
    g = np.meshgrid(*(AXES[a] for a in ("l", "vsb", "vds", "vgs")), indexing="ij")
    idd, gm, _ = ekv(*g, offset=offset)
    _, _, gds0 = ekv(g[0], g[1], 0.0 * g[2], g[3])
    gds = np.broadcast_to(gds0[:, :, :1, :], idd.shape).copy()   # only vds = 0 is used by the ratio
    return {"id": idd, "gm": gm, "gds": gds}


def rel(a, b):
    return np.abs(a - b) / np.abs(b)


def test_local_pchip_equals_global_pchip():
    rng = np.random.default_rng(3)
    v = np.exp(rng.normal(size=(15, 3, 49, 49)))
    n = 3000
    p = (np.exp(rng.uniform(np.log(L_NODES[0]), np.log(L_NODES[-1]), n)), rng.uniform(0, 0.4, n),
         rng.uniform(0, 1.2, n), rng.uniform(0, 1.2, n))
    for old, sch in (("linear", Scheme(vgs="linear", vds_ratio=False)), ("pchip", Scheme(vds_ratio=False))):
        np.testing.assert_allclose(interpolate_local(AXES, v, *p, sch, allow_log=False),
                                   interpolate(AXES, v, *p, method=old), rtol=1e-12)
    # PCHIP along vds equals the global PCHIP of the same curve placed along vgs
    f = np.sin(7 * AXES["vds"]) + 0.3 * AXES["vds"]
    along_vds = np.broadcast_to(f[None, None, :, None], (15, 3, 49, 49))
    along_vgs = np.broadcast_to(f[None, None, None, :], (15, 3, 49, 49))
    q = rng.uniform(0, 1.2, n)
    got = interpolate_local(AXES, along_vds, p[0], p[1], q, p[3], Scheme(vds="pchip", vds_ratio=False),
                            allow_log=False)
    ref = interpolate(AXES, along_vgs, p[0], p[1], p[2], q, method="pchip")
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)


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
    for sch in (LIN, D):
        got = lookup_local(AXES, data, "id", l, vsb, vds, vgs, sch, True, "log")
        assert np.max(np.abs(got - ref_id) / np.abs(ref_id - id0)) < 0.01
        got = lookup_local(AXES, data, "gm", l, vsb, vds, vgs, sch, True, "log")
        assert np.max(np.abs(got - ref_gm) / np.abs(ref_gm - gm0)) < 0.02
    old = interpolate(AXES, data["id"], l, vsb, vds, vgs, method="pchip-log")
    assert np.max(rel(old, ref_id)) > 0.05                              # the case the ratio fixes


def test_nonzero_id_at_vds0_is_kept():
    data = make(offset=1.0)
    assert np.all(data["id"][:, :, 0, :] < 0)
    y0, r = vds_ratio_tables(AXES, data, "id")
    np.testing.assert_array_equal(y0[:, :, 0, :], data["id"][:, :, 0, :])
    np.testing.assert_allclose(r[:, :, 0, :], data["gds"][:, :, 0, :])
    l, vsb, vgs = L_NODES[4], 0.2, 0.3
    got = lookup_local(AXES, data, "id", l, vsb, 0.0, vgs, D, True, "log")
    assert got == pytest.approx(ekv(l, vsb, 0.0, vgs, 1.0)[0], rel=1e-12)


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
    e_lin = rel(lookup_local(AXES, data, "id", l, vsb, vds, vgs, LIN, True, "log"), ref)
    e_d = rel(lookup_local(AXES, data, "id", l, vsb, vds, vgs, D, True, "log"), ref)
    assert np.mean(e_d <= 0.01) == 1.0
    assert np.mean(e_lin <= 0.01) < 0.95
    assert np.percentile(e_d, 95) < 0.25 * np.percentile(e_lin, 95)


def test_exact_at_grid_nodes():
    data = make(offset=1.0)
    rng = np.random.default_rng(9)
    idx = [rng.integers(0, AXES[a].size, 300) for a in ("l", "vsb", "vds", "vgs")]
    pts = [AXES[a][i] for a, i in zip(("l", "vsb", "vds", "vgs"), idx)]
    for name in ("id", "gm"):
        for sch in (LIN, D, E):
            got = lookup_local(AXES, data, name, *pts, sch, True, "log")
            np.testing.assert_allclose(got, data[name][tuple(idx)], rtol=1e-12, atol=1e-30)


def test_nan_outside_grid_and_beside_masked_points():
    data = make()
    assert np.all(np.isnan(lookup_local(AXES, data, "id", [0.1e-6, 0.2e-6, 0.2e-6], [0.0, -0.1, 0.0],
                                        [0.3, 0.3, 1.3], [0.5, 0.5, 0.5], E, True, "log")))
    masked = {k: v.copy() for k, v in data.items()}
    masked["id"][3, 0, 12, 20] = np.nan                     # L node 3 is outside [1, 2]'s linear stencil
    pt = (np.sqrt(L_NODES[1] * L_NODES[2]), 0.0, AXES["vds"][12] + 0.01, AXES["vgs"][20] + 0.01)
    assert np.isfinite(lookup_local(AXES, masked, "id", *pt, Scheme(vds="pchip", l="linear"), True, "log"))
    assert np.isnan(lookup_local(AXES, masked, "id", *pt, D, True, "log"))   # inside the 4-node L stencil
    far = (np.sqrt(L_NODES[8] * L_NODES[9]), 0.0, AXES["vds"][12] + 0.01, AXES["vgs"][20] + 0.01)
    assert np.isfinite(lookup_local(AXES, masked, "id", *far, D, True, "log"))
    on_node = (L_NODES[2], 0.0, AXES["vds"][12], AXES["vgs"][20])          # a node beside it stays exact
    assert lookup_local(AXES, masked, "id", *on_node, E, True, "log") == pytest.approx(
        data["id"][2, 0, 12, 20], rel=1e-12)


def test_negative_values_far_from_the_point_keep_the_log_blend():
    g = np.meshgrid(*(AXES[a] for a in ("l", "vsb", "vds", "vgs")), indexing="ij")
    gm = 1e-9 * np.exp(5 * g[3]) * np.exp(-3 * g[1])
    gm[:, :, :, 0] = -1e-12                                      # small negative gm at vgs = 0 only
    rng = np.random.default_rng(11)
    n = 200
    p = (np.full(n, L_NODES[5]), rng.uniform(0.02, 0.38, n), np.full(n, AXES["vds"][20]),
         rng.uniform(0.5, 0.7, n))
    ref = 1e-9 * np.exp(5 * p[3]) * np.exp(-3 * p[1])
    got = interpolate_local(AXES, gm, *p, Scheme(vds_ratio=False), allow_log=True)
    np.testing.assert_allclose(got, ref, rtol=1e-9)
    old = interpolate(AXES, gm, *p, method="pchip-log")         # whole-row rule: linear in vsb
    assert np.max(rel(old, ref)) > 1e-2
    near = interpolate_local(AXES, gm, p[0][:5], p[1][:5], p[2][:5], np.full(5, 0.03),
                             Scheme(vds_ratio=False), allow_log=True)
    assert np.all(np.isfinite(near))                             # the stencil holds the negative node


def test_scheme_and_ratio_arguments():
    with pytest.raises(ValueError):
        Scheme(vds="cubic")
    with pytest.raises(AttributeError):
        D.vds = "linear"
    with pytest.raises(ValueError):
        vds_ratio_tables(dict(AXES, vds=AXES["vds"][1:]), {k: v[:, :, 1:] for k, v in make().items()}, "id")
    with pytest.raises(ValueError):
        vds_ratio_tables(AXES, make(), "cgg")
