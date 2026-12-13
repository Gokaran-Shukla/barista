"""barista.bayes.run / checks / design / figures and the `barista bayes` command."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from barista.bayes import BayesData
from barista.bayes.run import build_model, run_comparison, data_from_dataset, export, posterior_table
from barista.bayes.checks import ppc, check_all
from barista.bayes.design import box_hill, default_grid, suggest, best_per_axis
from barista.device import DeviceInfo
from barista.synth import generate

DEV = DeviceInfo(n_opt=np.sqrt(5.0), area_um2=1.0)
PF = dict(phit=0.45, eps_r=5.0)


def _pf_frame(T=(250, 300, 350), d=(20,), n=16, noise=0.04, seed=1):
    return generate("poole_frenkel", PF, V=(0.5, 6.0), T=T, d=d, n_points=n, noise=noise, dev=DEV, seed=seed)


@pytest.fixture(scope="module")
def run3():
    df = _pf_frame()
    data = BayesData.from_frame(df, area_m2=1e-12)
    return run_comparison(data, ["poole_frenkel", "schottky"], DEV, nlive=80, dlogz=0.5, seed=0)


def test_build_model_targets_and_two_channel():
    m = build_model("mp_tat", DEV, overrides={"mp_tat.S": (2.0, 6.0), "schottky.phiB": (0.1, 0.2)})
    pr = {p.name: p for p in m.priors}
    assert (pr["S"].lo, pr["S"].hi) == (2.0, 6.0)
    tc = build_model("poole_frenkel+schottky", DEV)
    assert any(n.startswith("a.") for n in tc.names) and any(n.startswith("b.") for n in tc.names)
    with pytest.raises(KeyError):
        build_model("no_such_mechanism", DEV)


def test_thickness_series_frees_d_axis_parameter():
    m1 = build_model("single_level", DEV, n_thicknesses=1)
    m2 = build_model("single_level", DEV, n_thicknesses=3)
    assert "beta" not in m1.names and "beta" in m2.names


def test_comparison_recovers_truth(run3):
    assert run3.best == "poole_frenkel"
    post = posterior_table(run3)
    row = post[(post.model == "poole_frenkel") & (post.parameter == "phit")].iloc[0]
    assert abs(row["median"] - PF["phit"]) < 0.03


def test_posterior_predictive_check(run3):
    good = ppc(run3.model("poole_frenkel"), run3.result("poole_frenkel"), run3.data, n_draws=150)
    bad = ppc(run3.model("schottky"), run3.result("schottky"), run3.data, n_draws=150)
    assert good["verdict"].startswith("ADEQUATE")
    assert not bad["verdict"].startswith("ADEQUATE")
    assert 0.5 < good["coverage95"] <= 1.0


def test_box_hill_basic():
    mu = np.array([[0.0, 1.0], [0.0, 3.0]]); v = np.ones((2, 2))
    D = box_hill(mu, v, np.array([0.5, 0.5]))
    assert D[0] == pytest.approx(0.0) and D[1] > 0
    assert box_hill(mu, v, np.array([1.0, 0.0]))[1] == pytest.approx(0.0)


def test_default_grid_extends_axes():
    df = _pf_frame(T=(300,), d=(20,), n=10)
    data = BayesData.from_frame(df, area_m2=1e-12)
    g = default_grid(data)
    assert g["T"].min() >= 4.2 and g["T"].max() > 300 and g["T"].min() < 300
    assert g.d_nm.nunique() >= 3


def test_design_points_off_the_measured_window():
    """With one temperature, the most discriminating extra data are at other T, d or bias."""
    df = _pf_frame(T=(300,), n=20)
    data = BayesData.from_frame(df, area_m2=1e-12)
    run = run_comparison(data, ["poole_frenkel", "schottky"], DEV, nlive=60, dlogz=0.5, seed=0)
    tab = suggest(run, n_draws=60, weights="equal")
    assert len(tab) > 0 and np.all(np.diff(tab.D.to_numpy()) <= 0)
    assert tab.new_axis.iloc[0] != "inside measured window"
    per = best_per_axis(tab)
    assert per.new_axis.is_unique


def test_export_writes_everything(run3, tmp_path):
    checks = check_all(run3, n_draws=80)
    design = suggest(run3, n_draws=40, weights="equal")
    export(run3, str(tmp_path), checks=checks, design=design, figures=True)
    for f in ("evidence.csv", "posteriors.csv", "posterior_checks.csv", "next_measurements.csv",
              "summary.txt", "bayes_results.json"):
        assert (tmp_path / f).exists(), f
    js = json.loads((tmp_path / "bayes_results.json").read_text())
    assert js["best"] == "poole_frenkel"
    assert any(p.suffix in (".pdf", ".png") for p in tmp_path.rglob("*evidence*"))


def test_data_from_dataset_cuts(tmp_path):
    from barista import io
    df = _pf_frame()
    p = tmp_path / "pf.csv"; df.to_csv(p, index=False)
    ds = io.load(str(p), DEV)
    data = data_from_dataset(ds, tmin=260)
    assert set(np.unique(data.T)) == {300.0, 350.0}
    with pytest.raises(ValueError):
        data_from_dataset(ds, group="no_such_column")


def test_cli_bayes_end_to_end(tmp_path, capsys):
    from barista.cli import main
    p = tmp_path / "pf.csv"; _pf_frame().to_csv(p, index=False)
    out = tmp_path / "out"
    main(["bayes", str(p), "-o", str(out), "--models", "poole_frenkel,schottky", "--nlive", "60",
          "--dlogz", "0.5", "--ppc-draws", "60", "--no-figures", "-j", "1", "--n-opt", "2.236", "--area", "1"])
    text = capsys.readouterr().out
    assert "poole_frenkel" in text
    assert (out / "evidence.csv").exists() and (out / "next_measurements.csv").exists()
    ev = pd.read_csv(out / "evidence.csv")
    assert ev.iloc[0].key == "poole_frenkel"


def test_text_label_columns_survive_loading_and_group(tmp_path):
    """A 'device' text column is kept by io.load and gives each device its own prefactor."""
    from barista import io
    a = _pf_frame(T=(300,), n=10); a["device"] = "dev A"
    b = _pf_frame(T=(300,), n=10, seed=2); b["I (A)"] *= 3.0; b["device"] = "dev B"
    p = tmp_path / "two.csv"; pd.concat([a, b]).to_csv(p, index=False)
    ds = io.load(str(p), DEV)
    assert set(ds.df.device) == {"dev A", "dev B"}
    data = data_from_dataset(ds, group="device")
    assert data.n_groups == 2
