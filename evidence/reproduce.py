"""Rebuild evidence/results.json from the original downloads (not redistributed here).
    python evidence/reproduce.py <favorita.zip> <EVDS card spending.xlsx> <EVDS CPI.xlsx>
  1. Kaggle, "Store Sales - Time Series Forecasting": store-sales-time-series-forecasting.zip
  2. evds3.tcmb.gov.tr: weekly card spending by sector (TP.KKHARTUT.*)
  3. evds3.tcmb.gov.tr: monthly consumer price index (TP.GENENDEKS.T1)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import prepare_evds  # noqa: E402
from forecaster import Forecaster  # noqa: E402

FMCG = ["CLEANING", "HOME CARE", "PERSONAL CARE", "BEAUTY", "GROCERY I", "BEVERAGES", "DAIRY", "FROZEN FOODS"]
W = "WMAPE % (series level)"


def windows(fc, ends):
    out = []
    for e in ends:
        fc.backtest(end=e)
        m, n = float(fc.scores.loc["LightGBM", W]), float(fc.scores.loc["Naive", W])
        out.append({"window": f"{fc.test.period.min().date()} to {fc.test.period.max().date()}",
                    "lgbm": round(m, 2), "naive": round(n, 2), "cut": round(100 * (1 - m / n), 1)})
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    favorita, cards, cpi = sys.argv[1:4]
    a = Forecaster(data_path=favorita, file_in_zip="train.csv", filters={"family": FMCG}, freq="W", horizon=4, country="EC",
                   events=[["2016-04-16", "2016-05-15"]], verbose=False).load().check()
    out = {"favorita": windows(a, ["2016-08-15", "2017-02-13", "2017-08-07"])}
    t = Forecaster(data=prepare_evds.load(cards, cpi), columns={"date": "date", "item": "sector", "demand": "real_spending"}, freq="W",
                   horizon=4, country="TR", events=prepare_evds.TURKEY_EVENTS, verbose=False).load().check()
    out["turkey"] = windows(t, ["2024-12-27", "2025-06-27", "2025-12-26", "2026-06-26", None])
    s = t.test.groupby("period")[["demand", "LightGBM", "Naive"]].sum().round(1)
    s.index = s.index.astype(str)
    out["turkey_series"] = s.reset_index().to_dict("list")
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
