"""Automated checks. Run:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
from forecaster import Forecaster  # noqa: E402
import analysis as A  # noqa: E402


def make_data(n_series=6, weeks=130, seed=1, promo=True):
    rng = np.random.default_rng(seed)
    w = pd.date_range("2022-01-03", periods=weeks, freq="W-MON")
    rows = []
    for s in range(n_series):
        base = rng.uniform(200, 2000)
        p = (rng.random(weeks) < .15) * rng.choice([10, 20, 30], weeks) if promo else np.zeros(weeks)
        d = base * (1 + .2 * np.sin(2 * np.pi * np.arange(weeks) / 52)) * (1 + p / 100) ** 1.8 * rng.lognormal(0, .1, weeks)
        rows += [{"date": x.strftime("%Y-%m-%d"), "sku": f"S{s}", "region": "R1", "units": round(v, 1), "promo": pp}
                 for x, v, pp in zip(w, d, p)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------- reading files
@pytest.mark.parametrize("values, expected", [
    (["1,360", "2,500", "980"], [1360, 2500, 980]),       # US thousands
    (["12,5", "860,0"], [12.5, 860.0]),                    # Turkish decimals
    (["1.234,5", "980,1"], [1234.5, 980.1]),               # Turkish thousands + decimals
    (["1,234.5", "80.2"], [1234.5, 80.2]),                 # US
    (["(100)", "100-", "-5", "7"], [-100, -100, -5, 7]),   # negatives / returns
    (["₺1.250,50", "₺300,00"], [1250.5, 300.0]),           # currency sign
])
def test_number_formats(values, expected):
    assert list(Forecaster._to_number(pd.Series(values))) == pytest.approx(expected)


@pytest.mark.parametrize("values, dayfirst", [
    (["01/10/2022", "12/31/2022"], False), (["31/12/2022", "01/10/2022"], True),
    (["03.01.2022"], True), (["01/03/2022"], False), (["2022-01-03"], False)])
def test_date_order(values, dayfirst):
    assert Forecaster._dayfirst(pd.Series(values)) == dayfirst


def test_turkish_columns_detected():
    df = make_data(2, 60).rename(columns={"date": "Tarih", "sku": "Ürün Kodu", "region": "Bölge", "units": "Satış Adedi", "promo": "İndirim"})
    fc = Forecaster(data=df, verbose=False).load()
    assert fc.cols["date"] == "Tarih" and fc.cols["demand"] == "Satış Adedi" and fc.cols["promo"] == "İndirim"
    assert fc.cols["item"] == ["Ürün Kodu"] and fc.cols["location"] == ["Bölge"]


# --------------------------------------------------------------- no look-ahead
def test_inputs_use_only_old_data():
    """Changing demand in the last H-1 weeks must not change any input of the last week."""
    fc = Forecaster(data=make_data(3, 120), freq="W", horizon=4, verbose=False).load().check()
    p1 = fc._features(fc.panel.copy())
    changed = fc.panel.copy()
    last = changed["period"].max()
    recent = changed["period"] > last - pd.Timedelta(weeks=fc.horizon)
    changed.loc[recent & (changed["period"] < last), "demand"] *= 5
    p2 = fc._features(changed)
    cols = [c for c in p1.columns if c.startswith(("lag_", "roll_", "base", "tsb", "zero_share", "trend", "yoy", "seasonal"))]
    a = p1[p1["period"] == last][cols].reset_index(drop=True)
    b = p2[p2["period"] == last][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------- end to end
def test_full_run(tmp_path):
    fc = Forecaster(data=make_data(), freq="W", horizon=4, country="TR", output_dir=str(tmp_path), verbose=False).run()
    assert fc.best in fc.methods
    assert len(fc.future) == 6 * 4
    assert (fc.future["P10"] <= fc.future["forecast"] + 1e-6).all() and (fc.future["forecast"] <= fc.future["P90"] + 1e-6).all()
    for f in ["future_forecast.csv", "backtest_scores.csv", "data_check.json", "chart_total_forecast.png"]:
        assert (tmp_path / f).exists()
    assert 60 <= fc.range_check["actual coverage %"] <= 97


def test_tiny_data_falls_back_to_simple_methods():
    df = pd.DataFrame({"week_start": pd.date_range("2026-09-07", periods=10, freq="W-MON").strftime("%Y-%m-%d"),
                       "demand_units": [985, 1090, 1210, 1040, 1330, 1170, 1420, 1020, 1260, 1380]})
    fc = Forecaster(data=df, freq="W", horizon=2, verbose=False).load().check().backtest()
    assert fc.model is None and fc.best != "LightGBM"


def test_lightgbm_beats_naive_on_learnable_promotions():
    fc = Forecaster(data=make_data(8, 150), freq="W", horizon=4, verbose=False).load().check().backtest()
    assert fc.scores.loc["LightGBM", "WMAPE % (series level)"] < fc.scores.loc["Naive", "WMAPE % (series level)"]


def test_events_are_kept_out_of_last_year_inputs():
    df = make_data(2, 120, promo=False)
    spike = pd.to_datetime(df["date"]).between("2022-06-06", "2022-06-12")
    df.loc[spike, "units"] *= 10
    fc = Forecaster(data=df, freq="W", horizon=4, events=[["2022-06-06", "2022-06-12"]], verbose=False).load().check()
    p = fc._features(fc.panel.copy())
    year_later = p[p["period"] == pd.Timestamp("2023-06-05")]
    assert (year_later["lag_52"] < 3 * p["demand"].median()).all()


def test_tsb_for_rarely_selling():
    rng = np.random.default_rng(3)
    w = pd.date_range("2022-01-03", periods=100, freq="W-MON")
    d = np.where(rng.random(100) < .25, rng.integers(5, 15, 100), 0)
    fc = Forecaster(data=pd.DataFrame({"date": w, "units": d}), freq="W", horizon=4, verbose=False).load().check()
    p = fc._features(fc.panel.copy())
    t = p["tsb"].dropna()
    assert (t >= 0).all() and (t.iloc[5:] > 0).all()
    assert t.iloc[-20:].mean() == pytest.approx(d[d > 0].mean() * .25, rel=.6)   # ~ chance x size


def test_inventory_simulation_reaches_target():
    fc = Forecaster(data=make_data(), freq="W", horizon=4, verbose=False).load().check().backtest()
    inv = A.inventory_impact(fc, fill_target=.98, lead_time=1, plot=False)
    assert (inv["fill rate %"].round(0) == 98).all()


def test_simple_methods_use_only_past_weeks():
    import json
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "evidence"))
    import benchmark as B
    y = np.random.default_rng(3).gamma(5, 20, (4, 160))
    a, z = B.simple_methods(y), y.copy()
    z[:, 121:] = 1e6                                   # the future changes; forecasts for weeks up to 124 must not
    b = B.simple_methods(z)
    for m in a:
        np.testing.assert_allclose(a[m][:, :125], b[m][:, :125])
    np.testing.assert_allclose(a["Last value"][:, 100], y[:, 96])
    r = json.loads((root / "evidence/benchmark.json").read_text())
    assert [round(r[k]["against_best_simple"][0]) for k in ("turkey", "ecuador")] == [11, 19]
