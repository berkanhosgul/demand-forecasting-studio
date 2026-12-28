"""Is the model better than stronger simple methods, not only the last known value?

Every forecast is made four weeks ahead, with data up to that day only. Same weeks and same series for all methods.
    python evidence/benchmark.py <favorita.zip> <EVDS card spending.xlsx> <EVDS CPI.xlsx> [--save forecasts.parquet]
--save keeps the Ecuador forecasts; inventory-network-optimizer/evidence/forecast_value.py turns them into weeks of stock.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import prepare_evds  # noqa: E402
from forecaster import Forecaster  # noqa: E402
from reproduce import FMCG  # noqa: E402

warnings.filterwarnings("ignore")
H = 4


def ses_level(Y, alphas=np.arange(.05, 1, .05)):
    """Simple exponential smoothing for every series, the best alpha chosen on past one-step errors at each point in time."""
    n, T = Y.shape
    lev = np.repeat(np.nan_to_num(Y[:, :1])[None], len(alphas), 0)[:, :, 0]
    err, out = np.zeros((len(alphas), n)), np.zeros((n, T))
    for t in range(T):
        y = np.where(np.isnan(Y[:, t]), lev, Y[:, t])
        err = .98 * err + np.abs(y - lev)
        lev = lev + alphas[:, None] * (y - lev)
        out[:, t] = lev[err.argmin(0), np.arange(n)]
    return out


def simple_methods(Y):
    """Y: series x weeks. Returns forecasts for week t made at the end of week t-H."""
    T = Y.shape[1]
    lag = lambda A, k: np.concatenate([np.full((len(A), k), np.nan), A[:, :T - k]], 1)
    ma = pd.DataFrame(Y.T).rolling(4, min_periods=2).mean().to_numpy().T
    drift = pd.DataFrame(Y.T).diff().rolling(52, min_periods=20).mean().to_numpy().T
    ses = ses_level(Y)
    return {"Last value": lag(Y, H), "Four-week average": lag(ma, H), "Same week last year": lag(Y, 52),
            "Last year adjusted for growth": lag(Y, 52) * np.clip(lag(ma, H) / np.maximum(lag(ma, 52 + H), 1e-9), .2, 5),
            "Theta (smoothing with half trend)": lag(ses + H * drift / 2, H)}


def backtests(fc, ends):
    for e in ends:
        yield fc.backtest(end=e).test.copy()


def score(t, methods):
    w = lambda f: float(np.abs(t["demand"] - t[f]).sum() / t["demand"].sum() * 100)
    b = lambda f: float((t[f].sum() / t["demand"].sum() - 1) * 100)
    return {m: {"error": round(w(m), 2), "bias": round(b(m), 2)} for m in methods}


def interval(t, a, b, n=2000):
    """90% range for how much lower the error of a is than that of b. Weeks are drawn in blocks of four."""
    e = t.assign(a=(t["demand"] - t[a]).abs(), b=(t["demand"] - t[b]).abs()).groupby("period")[["a", "b"]].sum().to_numpy()
    r, k = np.random.default_rng(1), len(e) // 4
    i = (r.integers(0, len(e) - 3, (n, k))[:, :, None] + np.arange(4)).reshape(n, -1)
    s = e[i].sum(1)
    c = 100 * (1 - s[:, 0] / s[:, 1])
    return [round(100 * (1 - e[:, 0].sum() / e[:, 1].sum()), 1), *np.round(np.quantile(c, [.05, .95]), 1).tolist()]


def run(fc, ends):
    keys = list(fc.keys)
    test = pd.concat(backtests(fc, ends)).drop_duplicates([*keys, "period"])
    hist = fc.panel
    Y = hist.pivot_table(index=keys, columns="period", values="demand", aggfunc="sum").sort_index()
    Y = Y.reindex(columns=pd.date_range(Y.columns.min(), Y.columns.max(), freq="7D"))
    for name, F in simple_methods(Y.to_numpy(float)).items():
        s = pd.DataFrame(F, index=Y.index, columns=Y.columns).stack().rename(name)
        s.index.names = [*keys, "period"]
        test = test.merge(s.reset_index(), on=[*keys, "period"], how="left")
    M = ["LightGBM", "Last value", "Four-week average", "Same week last year", "Last year adjusted for growth", "Theta (smoothing with half trend)"]
    test = test.dropna(subset=M)
    test["Average of model and Theta"] = (test["LightGBM"] + test[M[-1]]) / 2
    M.append("Average of model and Theta")
    sc = score(test, M)
    best = min(M[1:6], key=lambda m: sc[m]["error"])
    g = test.groupby(keys[0])
    by = {k: score(x, ["LightGBM", best, "Last value"]) for k, x in g}
    series = test.groupby("period")[["demand", *M]].sum().round(0).reset_index()
    series["period"] = series["period"].dt.strftime("%Y-%m-%d")
    return {"weeks": int(test["period"].nunique()), "series": int(len(Y)), "methods": sc, "best_simple": best, "against_best_simple": interval(test, "LightGBM", best),
            "against_last_value": interval(test, "LightGBM", "Last value"), "mix_against_model": interval(test, "Average of model and Theta", "LightGBM"),
            "by_group": by, "groups_better_than_best_simple": int(sum(v["LightGBM"]["error"] < v[best]["error"] for v in by.values())), "total": series.to_dict("list")}, test


if __name__ == "__main__":
    favorita, cards, cpi = sys.argv[1:4]
    out = {}
    t = Forecaster(data=prepare_evds.load(cards, cpi), columns={"date": "date", "item": "sector", "demand": "real_spending"}, freq="W",
                   horizon=H, country="TR", events=prepare_evds.TURKEY_EVENTS, verbose=False).load().check()
    out["turkey"], x = run(t, ["2024-12-27", "2025-06-27", "2025-12-26", "2026-06-26", None])
    x["week"] = x["period"].dt.strftime("%Y-%m-%d")
    out["turkey"]["weekly"] = {k: g.sort_values("week")[["week", "demand", "LightGBM", "Last value", out["turkey"]["best_simple"]]].round(0).to_dict("list") for k, g in x.groupby("sector")}
    print(out["turkey"]["methods"], flush=True)
    a = Forecaster(data_path=favorita, file_in_zip="train.csv", filters={"family": FMCG}, freq="W", horizon=H, country="EC",
                   events=[["2016-04-16", "2016-05-15"]], verbose=False).load().check()
    out["ecuador"], x = run(a, ["2016-08-15", "2017-02-13", "2017-08-07"])
    if "--save" in sys.argv:
        x.to_parquet(sys.argv[sys.argv.index("--save") + 1])
    print(out["ecuador"]["methods"])
    (HERE / "benchmark.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
