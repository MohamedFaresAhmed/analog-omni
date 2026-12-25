"""Lookup-table schema: round trip, validation, interpolation and noise fit (synthetic data)."""
import json

import numpy as np
import pytest

from analog_omni.lut import LookupTable, TableError, schema
from analog_omni.lut.interp import _pchip_slopes
from analog_omni.lut.noisefit import fit_noise

AXES = {
    "l": np.array([0.13e-6, 0.2e-6, 0.5e-6, 1e-6]),
    "vsb": np.array([0.0, 0.3, 0.6]),
    "vds": np.linspace(0.0, 1.2, 7),
    "vgs": np.linspace(0.0, 1.2, 13),
}


def make_table(**overrides):
    grid = np.meshgrid(*(AXES[a] for a in schema.AXES), indexing="ij")
    l, vsb, vds, vgs = grid
    data = {}
    for name, (unit, required, _) in schema.QUANTITIES.items():
        if required or name in ("af", "ig"):
            data[name] = 1e-6 * (1 + vgs) * (1 + 0.1 * vds) * (1 + 0.05 * vsb) * (1e-6 / l)
    data["id"] = 1e-6 * np.exp(5 * vgs) * (1 + 0.1 * vds) * np.exp(-vsb) * (1e-6 / l)
    data["ok"] = np.ones(l.shape, dtype=bool)
    data["ok_noise"] = np.ones(l.shape, dtype=bool)
    quantities = {
        n: {"unit": schema.QUANTITIES[n][0], "view": "internal-gate" if n.startswith("c") or n == "sth" else "pin",
            "source": "synthetic"}
        for n in data if n not in schema.MASKS
    }
    meta = {
        "schema_version": schema.SCHEMA_VERSION, "device": "nmos", "polarity": "n", "pdk": "synthetic",
        "corner": "tt", "temperature_c": 27.0, "w": 1e-6, "instance": {"w": 1e-6, "ng": 1},
        "quantities": quantities, "simulator": {"name": "none"}, "generator": {"name": "test"},
        "created": "2026-12-25T00:00:00Z", "confidential": False,
    }
    table = LookupTable(axes=dict(AXES), data=data, meta=meta, native={"ids": data["id"].copy()})
    for k, v in overrides.items():
        setattr(table, k, v)
    return table


def test_round_trip_is_exact(tmp_path):
    t = make_table()
    path = t.save(tmp_path / "t.npz")
    u = LookupTable.load(path)
    assert u.meta == json.loads(json.dumps(t.meta, sort_keys=True))
    for a in schema.AXES:
        np.testing.assert_array_equal(u.axes[a], t.axes[a])
    for name in t.data:
        np.testing.assert_array_equal(u.data[name], t.data[name])
        assert u.data[name].dtype == (np.bool_ if name in schema.MASKS else np.float64)
    np.testing.assert_array_equal(u.native["ids"], t.native["ids"])


def test_load_refuses_pickles(tmp_path):
    path = tmp_path / "evil.npz"
    np.savez(path, meta=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError):
        LookupTable.load(path)


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda t: t.meta.update(schema_version="2.0"), "major version"),
        (lambda t: t.meta.pop("device"), "meta lacks 'device'"),
        (lambda t: t.axes.update(vgs=AXES["vgs"][::-1]), "not strictly increasing"),
        (lambda t: t.data.pop("gm"), "required quantity 'gm' missing"),
        (lambda t: t.data.pop("ok_noise"), "mask 'ok_noise' missing"),
        (lambda t: t.data.update(gm=t.data["gm"][:, :, :, :-1]), "'gm' has shape"),
        (lambda t: t.meta["quantities"]["gm"].update(unit="mS"), "unit 'mS'"),
        (lambda t: t.meta["quantities"]["gm"].update(view="mixed"), "view 'mixed'"),
        (lambda t: t.data.update(foo=t.data["gm"]), "unknown quantity 'foo'"),
        (lambda t: t.data["ok"].__setitem__((0, 0, 0, 0), False), "where its mask is false"),
        (lambda t: t.data["gm"].__setitem__((0, 0, 0, 1), np.nan), "not finite"),
    ],
)
def test_validator_rejects(mutate, expected):
    t = make_table()
    mutate(t)
    with pytest.raises(TableError) as err:
        t.validate()
    assert any(expected in p for p in err.value.problems), err.value.problems


def test_ok_false_points_must_be_nan():
    t = make_table()
    t.data["ok"][1, 1, 1, 1] = False
    t.data["ok_noise"][1, 1, 1, 1] = False
    for name in t.data:
        if name not in schema.MASKS:
            t.data[name][1, 1, 1, 1] = np.nan
    t.validate()


def test_lookup_on_grid_nodes_is_exact():
    t = make_table()
    i = (2, 1, 3, 5)
    pt = [AXES[a][k] for a, k in zip(schema.AXES, i)]
    for method in ("linear", "pchip", "pchip-log"):
        got = t.lookup("id", *pt, method=method, reader="A")
        assert got == pytest.approx(t.data["id"][i], rel=1e-12)


def test_pchip_log_is_exact_for_exponential_in_vgs():
    t = make_table()
    vgs = np.linspace(0.05, 1.15, 23)
    l, vsb, vds = AXES["l"][1], AXES["vsb"][1], AXES["vds"][2]
    got = t.lookup("id", l, vsb, vds, vgs)
    ref = 1e-6 * np.exp(5 * vgs) * (1 + 0.1 * vds) * np.exp(-vsb) * (1e-6 / l)
    np.testing.assert_allclose(got, ref, rtol=1e-10)


def test_linear_axes_are_exact_for_linear_functions():
    t = make_table()
    rng = np.random.default_rng(1)
    n = 200
    vsb = rng.uniform(0, 0.6, n)
    vds = rng.uniform(0, 1.2, n)
    vgs = rng.uniform(0, 1.2, n)
    l = np.full(n, 0.2e-6)
    got = t.lookup("gm", l, vsb, vds, vgs, method="linear", reader="A")
    ref = 1e-6 * (1 + vgs) * (1 + 0.1 * vds) * (1 + 0.05 * vsb) * 5.0
    np.testing.assert_allclose(got, ref, rtol=1e-12)


def test_lookup_outside_grid_is_nan():
    t = make_table()
    got = t.lookup("gm", [0.1e-6, 0.2e-6, 0.2e-6], [0.0, -0.1, 0.0], [0.6, 0.6, 1.3], [0.6, 0.6, 0.6])
    assert np.all(np.isnan(got))


def test_pchip_slopes_preserve_monotonicity():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([[0.0, 0.0, 1.0, 1.0, 1.0]])
    d = _pchip_slopes(x, y)
    assert np.all(d >= 0)
    assert d[0, 1] == 0 and d[0, 3] == 0


def test_noise_fit_recovers_parameters():
    f = np.logspace(0, 9, 10)
    sfl = np.array([3.19e-17, 1e-18, 5e-15, 2e-20])
    sth = np.array([2.55e-24, 1e-25, 3e-23, 1e-26])
    af = np.array([1.0, 0.85, 1.2, 1.0])
    s2 = np.array([0.0, 1e-44, 0.0, 3e-45])
    spectra = sfl[:, None] / f[None, :] ** af[:, None] + sth[:, None] + s2[:, None] * f[None, :] ** 2
    got_sfl, got_sth, got_af, resid, got_s2 = fit_noise(f, spectra)
    np.testing.assert_allclose(got_af, af, atol=1e-6)
    np.testing.assert_allclose(got_sfl, sfl, rtol=1e-5)
    np.testing.assert_allclose(got_sth, sth, rtol=1e-5)
    np.testing.assert_allclose(got_s2, s2, rtol=1e-4, atol=1e-40)  # s2*f^2 below 1e-22 of sth
    assert np.all(resid < 1e-6)


def test_noise_fit_keeps_coefficients_non_negative():
    f = np.logspace(0, 9, 10)
    white = np.full((1, 10), 1e-24) * (1 + 1e-3 * np.cos(np.arange(10)))  # white with ripple
    sfl, sth, af, resid, s2 = fit_noise(f, white)
    assert sfl[0] >= 0 and s2[0] >= 0 and sth[0] > 0
    assert sth[0] == pytest.approx(1e-24, rel=2e-3)


def test_noise_fit_flags_bad_rows():
    f = np.logspace(0, 9, 10)
    spectra = np.vstack([1e-17 / f + 1e-24, np.zeros(10)])
    sfl, sth, af, resid, s2 = fit_noise(f, spectra)
    assert np.isfinite(sfl[0]) and np.isnan(sfl[1]) and np.isnan(resid[1])


def test_pchip_log_blends_in_log_space_across_axes():
    # exp(-vsb) and (1/l) are exact in log space with a log-l axis; query off-grid in vsb and l.
    t = make_table()
    l = np.array([0.17e-6, 0.3e-6, 0.8e-6])
    vsb = np.array([0.1, 0.45, 0.2])
    vds = AXES["vds"][[1, 3, 5]]
    vgs = np.array([0.33, 0.71, 1.02])
    got = t.lookup("id", l, vsb, vds, vgs, method="pchip-log", reader="A")
    ref = 1e-6 * np.exp(5 * vgs) * (1 + 0.1 * vds) * np.exp(-vsb) * (1e-6 / l)
    np.testing.assert_allclose(got, ref, rtol=1e-10)
    assert np.max(np.abs(t.lookup("id", l, vsb, vds, vgs, method="pchip", reader="A") / ref - 1)) > 1e-3


def test_auto_method_per_quantity():
    from analog_omni.lut.interp import method_for

    assert method_for("id", "auto") == ("pchip-log", "log")
    assert method_for("cds", "auto") == ("pchip", "linear")
    assert method_for("cgs", "linear", "log") == ("linear", "log")


def test_status_codes():
    t = make_table()
    t.data["ok"][1, 1, 1, 1] = False
    t.data["ok_noise"][1, 1, 1, 1] = False
    st = t.status([0.2e-6, 0.2e-6, 0.05e-6], [0.3, 0.0, 0.0], [0.2, 1.1, 0.5], [0.1, 1.1, 0.5])
    assert list(st) == [2, 0, 1]


def test_noise_fit_adaptive_band_drops_high_frequency_anomaly():
    f = np.logspace(0, 9, 10)
    clean = 2.6e-20 / f + 3.6e-25
    bumped = clean * (1 + 0.3 * (f / 1e8) ** 1.2)  # rise that is not f**2, as at long L
    sfl, sth, af, res, s2 = fit_noise(f, bumped[None])
    assert res[0] > 1e-3
    sfl, sth, af, res, s2, fmax = fit_noise(f, bumped[None], max_residual=1e-3, return_fmax=True)
    assert res[0] <= 1e-3 and fmax[0] < 1e9
    assert sth[0] == pytest.approx(3.6e-25, rel=5e-3)


def test_holdout_compare_gates():
    from analog_omni.lut.validate import compare, sample_points

    t = make_table()
    pts = sample_points(t.axes, 200, seed=2)
    f = lambda: 1e-6 * (1 + pts["vgs"]) * (1 + 0.1 * pts["vds"]) * (1 + 0.05 * pts["vsb"]) * (1e-6 / pts["l"])
    idf = 1e-6 * np.exp(5 * pts["vgs"]) * (1 + 0.1 * pts["vds"]) * np.exp(-pts["vsb"]) * (1e-6 / pts["l"])
    ref = {"gm": f(), "cgg": f(), "id": idf, "vdsat": np.full(200, 0.2)}
    rep = compare(t, pts, ref)
    assert rep["quantities"]["gm"]["accepted"] and rep["on_grid"]["gm"]["pass"]
    assert rep["offgrid_share"] == pytest.approx(0.9) and rep["extrapolated_points"] == 0
    assert len(rep["protocol_sha256"]) == 64 and rep["reader"] == "E"
    assert compare(t, pts, ref, current_atol=1e-11)["protocol_sha256"] is None    # overrides drop the hash
    assert compare(t, pts, ref, reader="A")["protocol_sha256"] is None
    bad = dict(ref, gm=ref["gm"] * np.where(pts["on_grid"], 1 + 1e-4, 1.0))  # on-grid mismatch only
    rep = compare(t, pts, bad)
    assert not rep["on_grid"]["gm"]["pass"] and not rep["quantities"]["gm"]["accepted"]


def test_noise_quality_band_rules():
    from analog_omni.lut.noisefit import noise_quality

    f = np.logspace(0, 9, 10)
    sth, sfl = 1e-24, 1e-18  # fitted corner 1 MHz
    spec = np.vstack([sfl / f + sth] * 3)
    fmax = np.array([1e9, 1e7, 1e6])  # full band; truncated at 10x the corner; truncated at the corner
    white, fknee, ok = noise_quality(f, spec, [sfl] * 3, [sth] * 3, [1.0] * 3, fmax)
    np.testing.assert_allclose(fknee, 1e6)
    assert ok.tolist() == [True, True, False]
    assert white[0] == pytest.approx(1 / (1 + 1e-3)) and white[2] == pytest.approx(0.5)


def test_reader_e_is_the_default_and_a_stays_selectable():
    t = make_table()
    i = (2, 1, 3, 5)
    pt = [AXES[a][k] for a, k in zip(schema.AXES, i)]
    for name in ("id", "gm", "cgg", "ig"):
        for reader in ("E", "A"):
            assert t.lookup(name, *pt, reader=reader) == pytest.approx(t.data[name][i], rel=1e-12)
    vgs = np.linspace(0.05, 1.15, 23)
    l, vsb = AXES["l"][1], AXES["vsb"][1]
    vds = AXES["vds"][2]
    ref = 1e-6 * np.exp(5 * vgs) * (1 + 0.1 * vds) * np.exp(-vsb) * (1e-6 / l)
    for reader in ("E", "A"):   # exponential in vgs: exact in log for both readers
        np.testing.assert_allclose(t.lookup("id", l, vsb, vds, vgs, reader=reader), ref, rtol=1e-10)
    with pytest.raises(ValueError):
        t.lookup("id", l, vsb, vds, vgs, method="linear")          # method belongs to reader A
    with pytest.raises(ValueError):
        t.lookup("id", l, vsb, vds, vgs, reader="B")
