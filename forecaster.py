"""
forecaster.py — general demand forecasting engine
=================================================
Works with any sales history that has (at least) a date column and a quantity column.
Product / location columns, promotions, prices, other drivers and an existing
company forecast are optional.

    from forecaster import Forecaster
    fc = Forecaster(data_path="sales.csv", columns={"date": "Week", "demand": "Units"},
                    freq="W", horizon=4, country="TR")
    fc.run()          # load -> check -> features -> backtest -> pick best -> forecast future
    fc.summary()

Or from the command line:   python forecaster.py config.json
"""
from __future__ import annotations

import json
import re
import sys
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import lightgbm as lgb
    lgb.LGBMRegressor()          # the scikit-learn interface also needs the scikit-learn package
except Exception as _e:          # the tool still works with the baseline methods
    print(f"LightGBM is not usable ({type(_e).__name__}: {_e}). Using the simple methods only. "
          f"Fix: pip install lightgbm scikit-learn")
    lgb = None
try:
    import holidays as holidays_lib
except ImportError:
    holidays_lib = None

# --------------------------------------------------------------------------- settings
FREQ = {  # how a period is defined + sensible window sizes for each frequency
    "D": dict(season=7, year=365, roll=[7, 14, 28], long=28, label="day"),
    "W": dict(season=52, year=52, roll=[4, 8, 13], long=13, label="week"),
    "M": dict(season=12, year=12, roll=[3, 6, 12], long=6, label="month"),
}

# column names the tool recognises automatically (English + Turkish + common Kaggle names)
GUESS = {
    "date": r"^(date|tarih|tarihi|week|week_start|hafta|month|ay|period|donem|day|gun|ds|order_date)$",
    "item": r"^(sku|item|item_id|product|product_code|product_id|urun|urun_kodu|material|malzeme|family|category|kategori|brand|marka)$",
    "location": r"^(store|store_nbr|store_id|location|region|bolge|warehouse|depo|branch|sube|customer|musteri|channel|kanal|city|sehir|country)$",
    "demand": r"^(demand|demand_units|sales|qty|quantity|units|unit|volume|order_demand|satis|adet|adedi|miktar|miktari|y|sell_in|sellin|shipments|cases|koli)$",
    "promo": r"^(promo|promotion|onpromotion|discount|indirim|kampanya|promo_flag)$",
    "price": r"^(price|unit_price|list_price|fiyat|fiyati|birim_fiyat|sell_price)$",
    "baseline_forecast": r"^(forecast|company_forecast|current_forecast|tahmin|fcst|statistical_forecast)$",
}


@dataclass
class Forecaster:
    data_path: str | None = None
    data: pd.DataFrame | None = None           # or pass a DataFrame directly
    columns: dict = field(default_factory=dict)  # role -> your column name (anything missing is auto-detected)
    file_in_zip: str | None = None             # e.g. "train.csv" when data_path is a .zip
    sheet: str | int | None = 0                # Excel sheet
    freq: str = "W"                            # "D", "W" or "M"
    horizon: int = 4                           # periods ahead to forecast
    test_periods: int | None = None            # hold-out length (default: 1/2 year, auto-shortened)
    country: str | None = None                 # holiday calendar, e.g. "TR", "EC", "DE", "US"
    known_regressors: list = field(default_factory=list)   # extra columns known in advance (planned)
    lagged_regressors: list = field(default_factory=list)  # extra columns only known after the fact
    filters: dict = field(default_factory=dict)            # e.g. {"family": ["CLEANING", "HOME CARE"]}
    future_plan_path: str | None = None        # optional promo/price plan for future periods
    events: list = field(default_factory=list) # one-off events: "2016-04-16" or ["2016-04-16", "2016-05-15"]
    output_dir: str = "forecast_output"
    use_lightgbm: bool = True
    params: dict = field(default_factory=dict)            # LightGBM settings (filled by tune() or by you)
    interval: tuple = (0.10, 0.90)                         # forecast range: P10-P90 = 80% of outcomes expected inside
    extra_training: list = field(default_factory=list)    # other Forecaster objects (loaded) to pre-train with
    extra_weight: float = 0.3                              # total weight of extra data vs. your data
    recency_half_life: float | None = None     # periods; e.g. 52 = data from a year ago counts half. Default off
    random_state: int = 42
    verbose: bool = True

    # ------------------------------------------------------------------ helpers
    def _log(self, *a):
        if self.verbose:
            print(*a)

    def _read(self, path, member=None):
        p = Path(path)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if n.lower().endswith((".csv", ".xlsx", ".xls"))]
                member = member or (max(names, key=lambda n: z.getinfo(n).file_size))
                self._log(f"Reading '{member}' from zip")
                with z.open(member) as f:
                    return pd.read_excel(f, sheet_name=self.sheet) if member.lower().endswith(("xlsx", "xls")) \
                        else pd.read_csv(f, sep=None, engine="python") if z.getinfo(member).file_size < 5e6 \
                        else pd.read_csv(f)
        if p.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(p, sheet_name=self.sheet)
        if p.suffix.lower() == ".parquet":
            return pd.read_parquet(p)
        # sep=None sniffs ; or , (Turkish Excel exports often use ;)
        return pd.read_csv(p, sep=None, engine="python") if p.stat().st_size < 5e7 else pd.read_csv(p)

    @staticmethod
    def _to_number(s):
        """Text -> number, deciding the format for the whole column:
        1.234,5 / 860,0 (Turkish/European)  vs.  1,234.5 / 1,360 (US/UK)."""
        if pd.api.types.is_numeric_dtype(s):
            return s.astype(float)
        raw = s.astype(str).str.strip()
        neg = raw.str.match(r"^\(.*\)$") | raw.str.endswith("-") | raw.str.startswith("-")   # (100), 100-, -100
        s = raw.str.replace(r"[^\d,.]", "", regex=True)          # drop currency signs, spaces, letters
        has_c, has_d = s.str.contains(","), s.str.contains(r"\.")
        both = s[has_c & has_d]
        if len(both):                       # both separators: the LAST one is the decimal mark
            euro = (both.str.rfind(",") > both.str.rfind(".")).mean() > .5
        elif has_c.any():                   # only commas: "12,5" is decimal; "1,234" everywhere is thousands
            after = s[has_c].str.extract(r",(\d+)$")[0].str.len()
            euro = bool((after != 3).any())
        elif has_d.any():                   # only dots: "1.234.567" / every value like 1.234 -> thousands
            euro = bool(s[has_d].str.match(r"^\d{1,3}(\.\d{3})+$").all() and s[has_d].str.count(r"\.").max() > 1)
        else:
            euro = False
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False) if euro else s.str.replace(",", "", regex=False)
        out = pd.to_numeric(s, errors="coerce")
        return out.where(~neg, -out)

    def _period(self, d):
        if self.freq == "W":
            return d.dt.to_period("W-SUN").dt.start_time    # Monday-start weeks
        if self.freq == "M":
            return d.dt.to_period("M").dt.start_time
        return d.dt.normalize()

    def _offset(self, n=1):
        return {"W": pd.Timedelta(weeks=n), "D": pd.Timedelta(days=n)}.get(self.freq, pd.DateOffset(months=n))

    # ------------------------------------------------------------------ 1. load + map columns
    def load(self):
        raw = self.data.copy() if self.data is not None else self._read(self.data_path, self.file_in_zip)
        raw.columns = [str(c).strip() for c in raw.columns]
        self.raw_columns = list(raw.columns)
        cols = dict(self.columns)
        norm = {self._norm(c): c for c in raw.columns}
        taken = {c for v in cols.values() for c in (v if isinstance(v, list) else [v])}
        for role in ["date", "price", "promo", "baseline_forecast", "item", "location", "demand"]:
            if role in cols:
                continue
            words = [w for w in re.sub(r"[\^\$\(\)]", "", GUESS[role]).split("|")]
            exact = [norm[n] for n in norm if n in words and norm[n] not in taken]
            part = [norm[n] for n in norm if norm[n] not in taken and any(w in n.split("_") for w in words)]
            hits = exact or part
            if hits:
                cols[role] = hits[0]
                taken.add(hits[0])
        # item / location may be a list of columns (e.g. ["family", "store_nbr"])
        for role in ("item", "location"):
            if role in cols and isinstance(cols[role], str):
                cols[role] = [cols[role]]
        missing = [r for r in ("date", "demand") if r not in cols]
        if missing:
            raise ValueError(f"Could not find column(s) for {missing}. Columns in file: {self.raw_columns}. "
                             f"Tell the tool, e.g. columns={{'date': 'Week', 'demand': 'Units'}}")
        used = [c for r in cols.values() for c in (r if isinstance(r, list) else [r])]
        bad = [c for c in used if c not in raw.columns]
        if bad:
            raise ValueError(f"Column(s) {bad} not in file. Available: {self.raw_columns}")
        self.cols = cols
        self._log("Column mapping:", json.dumps(cols, ensure_ascii=False))

        for k, v in self.filters.items():
            raw = raw[raw[k].isin(v if isinstance(v, list) else [v])]

        df = pd.DataFrame({"date": pd.to_datetime(raw[cols["date"]], errors="coerce", dayfirst=self._dayfirst(raw[cols["date"]]))})
        df["demand"] = self._to_number(raw[cols["demand"]])
        keys = []
        for role in ("item", "location"):
            for c in cols.get(role, []):
                df[c] = raw[c].astype(str).str.strip()
                keys.append(c)
        self.keys = keys
        for role in ("promo", "price", "baseline_forecast"):
            if role in cols:
                df[role] = self._to_number(raw[cols[role]])
        for c in self.known_regressors + self.lagged_regressors:
            df[c] = self._to_number(raw[c])
        self.df_raw = df
        return self

    @staticmethod
    def _norm(name):
        tr = str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosucgiosuaiu")
        return re.sub(r"[^a-z0-9]+", "_", str(name).translate(tr).lower()).strip("_")

    @staticmethod
    def _dayfirst(s):
        """31.12.2024 / 31/12/2024 -> day first; 12/31/2024 -> month first.
        Decided from all values: a first number > 12 means day-first, a second number > 12 means month-first.
        If every date is ambiguous: dots = Turkish/European (day-first), slashes = US (month-first)."""
        vals = pd.Series(s.dropna().astype(str).str.strip().unique())
        m = vals.str.extract(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})").dropna()
        if m.empty:
            return False
        a, b = m[0].astype(int), m[1].astype(int)
        if (a > 12).any():
            return True
        if (b > 12).any():
            return False
        return bool(vals.str.match(r"^\d{1,2}\.\d{1,2}\.").any())

    # ------------------------------------------------------------------ 2. checks + clean panel
    def check(self):
        d, rep = self.df_raw, {}
        rep["rows_in_file"] = len(d)
        rep["bad_dates_dropped"] = int(d["date"].isna().sum())
        rep["bad_quantities_dropped"] = int(d["demand"].isna().sum())
        d = d.dropna(subset=["date", "demand"]).copy()
        rep["negative_quantities_set_to_0"] = int((d["demand"] < 0).sum())   # returns / corrections
        d["demand"] = d["demand"].clip(lower=0)
        d["period"] = self._period(d["date"])

        agg = {"demand": "sum"}
        for c in ("promo", "baseline_forecast"):
            if c in d:
                agg[c] = "sum" if c == "baseline_forecast" else "mean"
        if "price" in d:
            agg["price"] = "mean"
        for c in self.known_regressors + self.lagged_regressors:
            agg[c] = "mean"
        gkeys = ["period"] + self.keys
        p = d.groupby(gkeys, as_index=False).agg(agg)
        rep["rows_combined_into_periods"] = int(len(d) - len(p))

        # drop the last period if it is incomplete (e.g. data ends on a Tuesday)
        last = d["date"].max()
        step = pd.Series(sorted(d["date"].unique())).diff().dt.days.median()
        native = (self.freq == "W" and step >= 6) or (self.freq == "M" and step >= 27)
        if self.freq != "D" and not native and (self._period(pd.Series([last + pd.Timedelta(days=1)])).iloc[0] == p["period"].max()):
            p = p[p["period"] < p["period"].max()]
            rep["incomplete_last_period_dropped"] = True
        first_day = d["date"].min()
        if self.freq != "D" and not native and self._period(pd.Series([first_day])).iloc[0] < first_day.normalize():
            p = p[p["period"] > p["period"].min()]
            rep["incomplete_first_period_dropped"] = True

        # complete grid: every series from its first sale to the end, gaps = 0 sales
        end = p["period"].max()
        if self.keys:
            p["series"] = p[self.keys].astype(str).agg(" | ".join, axis=1)
        else:
            p["series"] = "TOTAL"
        first = p[p["demand"] > 0].groupby("series")["period"].min()
        full = []
        rng = pd.date_range(p["period"].min(), end, freq={"W": "W-MON", "M": "MS", "D": "D"}[self.freq])
        idx = pd.MultiIndex.from_product([first.index, rng], names=["series", "period"])
        grid = pd.DataFrame(index=idx).reset_index()
        grid = grid[grid["period"] >= grid["series"].map(first)]
        lookup = p.drop_duplicates("series").set_index("series")[self.keys] if self.keys else None
        p = grid.merge(p.drop(columns=self.keys), on=["series", "period"], how="left")
        if lookup is not None:
            p = p.join(lookup, on="series")
        rep["missing_periods_filled_with_0"] = int(p["demand"].isna().sum())
        p["demand"] = p["demand"].fillna(0)
        if "promo" in p:
            p["promo"] = p["promo"].fillna(0)
        if "price" in p:
            p["price"] = p.groupby("series")["price"].transform(lambda x: x.ffill().bfill())
        for c in self.known_regressors + self.lagged_regressors:
            p[c] = p.groupby("series")[c].transform(lambda x: x.ffill().bfill())

        n_per = p.groupby("series").size()
        zero_share = p.groupby("series")["demand"].apply(lambda x: (x == 0).mean())
        rep.update(series=int(n_per.size), periods=int(len(rng)),
                   first_period=str(p["period"].min().date()), last_period=str(end.date()),
                   short_series_lt_2_seasons=int((n_per < 2 * FREQ[self.freq]["season"]).sum()),
                   intermittent_series_gt_50pct_zero=int((zero_share > .5).sum()),
                   stopped_series_no_sales_last_season=int(p[p["period"] > end - self._offset(FREQ[self.freq]["season"])]
                                                          .groupby("series")["demand"].sum().eq(0).sum()))
        tot = p.groupby("period")["demand"].sum()
        med = tot.rolling(9, center=True, min_periods=5).median()
        dev = (tot / med - 1)
        mad = (dev - dev.median()).abs().median()
        odd = dev[(dev - dev.median()).abs() > 5 * max(mad, 0.02)].sort_values(key=abs, ascending=False).head(5)
        rep["unusual_periods_check_for_events"] = [f"{d.date()} ({v:+.0%})" for d, v in odd.items()]
        self.report = rep
        self.panel = p.sort_values(["series", "period"]).reset_index(drop=True)
        self._log("\nDATA CHECK")
        for k, v in rep.items():
            self._log(f"  {k:40s} {v}")
        return self

    # ------------------------------------------------------------------ 3. features
    def _calendar(self, periods):
        cal = pd.DataFrame({"period": periods})
        cal["month"] = cal["period"].dt.month
        if self.freq == "W":
            cal["period_of_year"] = cal["period"].dt.isocalendar().week.astype(int).values
        elif self.freq == "D":
            cal["period_of_year"] = cal["period"].dt.dayofyear
            cal["day_of_week"] = cal["period"].dt.dayofweek
        else:
            cal["period_of_year"] = cal["month"]
        if self.freq == "W":   # does the week contain pay/shopping days (1st, 15th, month end)?
            days = [pd.date_range(p0, periods=7) for p0 in cal["period"]]
            cal["has_month_start"] = [int(any(x.day == 1 for x in d)) for d in days]
            cal["has_mid_month"] = [int(any(x.day == 15 for x in d)) for d in days]
            cal["has_month_end"] = [int(any(x.is_month_end for x in d)) for d in days]
        if self.freq == "D":
            cal["day_of_month"] = cal["period"].dt.day
        if self.country and holidays_lib is not None:
            years = range(periods.min().year - 1, periods.max().year + 2)
            hd = pd.Series(holidays_lib.country_holidays(self.country, years=years))
            hd.index = pd.to_datetime(hd.index)
            hdays = pd.DataFrame({"date": hd.index})
            hdays["period"] = self._period(hdays["date"])
            # count of holiday days in the period, and in the NEXT period (pre-holiday buying)
            cnt = hdays.groupby("period").size()
            cal["holidays"] = cal["period"].map(cnt).fillna(0)
            cal["holidays_next"] = (cal["period"] + self._offset(1)).map(cnt).fillna(0)
            if self.freq == "M":
                cal["holidays_next"] = 0
        elif self.country:
            self._log("  (install the 'holidays' package for holiday features)")
        return cal

    def _event_periods(self):
        out = set()
        for e in self.events:
            a, b = (e, e) if isinstance(e, str) else (e[0], e[-1])
            days = pd.Series(pd.date_range(a, b, freq="D"))
            out |= set(self._period(days))
        return out

    def _features(self, p):
        H, F = self.horizon, FREQ[self.freq]
        # one-off events: flag them, and keep them out of the history the inputs are built from,
        # so a one-off spike is not repeated as "same period last year"
        ev = self._event_periods()
        p["event"] = p["period"].isin(ev).astype(int)
        p["demand_actual"] = p["demand"]
        if ev:
            known = p["demand"].notna()
            p["demand"] = p["demand"].mask((p["event"] == 1) & known)
            p["demand"] = p.groupby("series")["demand"].transform(lambda x: x.interpolate(limit_area="inside"))
            p["demand"] = p["demand"].where(~known | p["demand"].notna(), p["demand_actual"])
        g = p.groupby("series")["demand"]
        lags = sorted({H, H + 1, H + 2, 2 * H, F["season"]})
        for L in lags:
            p[f"lag_{L}"] = g.shift(L)
        shifted = g.shift(H)
        gs = shifted.groupby(p["series"])
        for w in F["roll"]:
            p[f"roll_mean_{w}"] = gs.rolling(w, min_periods=max(1, w // 2)).mean().reset_index(level=0, drop=True)
        p["roll_std"] = gs.rolling(F["roll"][1], min_periods=2).std().reset_index(level=0, drop=True)
        p["roll_max"] = gs.rolling(F["roll"][1], min_periods=1).max().reset_index(level=0, drop=True)
        p["base"] = p[f"roll_mean_{F['long']}"]
        p["zero_share"] = (shifted == 0).astype(float).groupby(p["series"]).rolling(F["roll"][-1], min_periods=1).mean().reset_index(level=0, drop=True)
        p["tsb"] = self._tsb(p, H)
        p["seasonal_ratio"] = p[f"lag_{F['season']}"] / (p["base"] + 1e-9)
        # growth of the level vs. one season ago (used to rescale "same period last year")
        p["yoy_level"] = p["base"] / (p.groupby("series")["base"].shift(F["season"]) + 1e-9)
        p["trend_ratio"] = p[f"roll_mean_{F['roll'][0]}"] / (p[f"roll_mean_{F['roll'][-1]}"] + 1e-9)
        if "promo" in p:
            gp = p.groupby("series")["promo"]
            # promotions are described RELATIVE to the series' usual promo level: promo intensity
            # often grows over the years, and raw levels never seen in training cannot be extrapolated
            usual = gp.shift(H).groupby(p["series"]).rolling(F["roll"][-1], min_periods=1).mean().reset_index(level=0, drop=True)
            scale = usual.where(usual > 0, np.nan).fillna(p.groupby("series")["promo"].transform(lambda x: x[x > 0].mean())).fillna(1)
            p["promo_on"] = (p["promo"] > 0).astype(int)
            p["promo_rel"] = p["promo"] / scale                      # 1 = usual promo level
            p["promo_rel_lag"] = gp.shift(H) / scale                 # promo in the lag week (avoids mistaking uplift for baseline)
            p["promo_rel_next"] = gp.shift(-1) / scale               # planned promo next period (pull-forward / dip)
            p["promo_raw"] = p["promo"]
            p = p.drop(columns="promo").rename(columns={"promo_raw": "promo"})
        if "price" in p:
            gp = p.groupby("series")["price"]
            # relative price only: nominal levels drift with inflation and trees cannot extrapolate
            p["price_change_vs_lag"] = p["price"] / gp.shift(H) - 1
            p["price_vs_avg"] = p["price"] / gp.shift(H).groupby(p["series"]).rolling(F["roll"][-1], min_periods=1).mean().reset_index(level=0, drop=True) - 1
            p["price_increase_next"] = (gp.shift(-1) / p["price"] - 1).clip(lower=0)   # pre-buying signal
        for c in self.lagged_regressors:
            p[f"{c}_lag"] = p.groupby("series")[c].shift(H)
            p[f"{c}_chg"] = p[f"{c}_lag"] / p.groupby("series")[c].shift(H + F["roll"][-1]) - 1
        p = p.merge(self._calendar(pd.Series(sorted(p["period"].unique()))), on="period", how="left")
        for c in self.keys + ["series"]:
            p[c] = p[c].astype("category")
        p["demand"] = p.pop("demand_actual")     # target and scores always use the real demand
        if self.extra_training:
            p["domain"] = 0                       # 0 = your data, 1 = extra (pre-training) data
        if not ev:
            p = p.drop(columns="event")
        return p

    @staticmethod
    def _tsb(p, H, a=0.1, b=0.1, warmup=8):
        """TSB (Teunter-Syntetos-Babai) forecast for rarely-selling items: smoothed chance of a sale x
        smoothed size of a sale. Starts from the first `warmup` periods, then updates period by period.
        Uses only history up to H periods earlier (no look-ahead)."""
        out = np.full(len(p), np.nan)
        for idx in p.groupby("series", sort=False).indices.values():
            d = p["demand"].values[idx]
            f = np.full(len(idx), np.nan)
            seen = [x for x in d[:warmup] if not np.isnan(x)]
            if len(seen) < warmup:
                continue
            pos = [x for x in seen if x > 0]
            prob, size = len(pos) / len(seen), (np.mean(pos) if pos else np.nan)
            for t in range(warmup, len(d)):
                f[t] = prob * size if not np.isnan(size) else 0.0     # forecast for t from data before t
                x = d[t]
                if np.isnan(x):
                    continue
                prob += b * ((x > 0) - prob)
                if x > 0:
                    size = x if np.isnan(size) else size + a * (x - size)
            out[idx] = np.r_[np.full(H - 1, np.nan), f][:len(idx)]   # made H-1 periods earlier
        return out

    def _feature_list(self, p):
        drop = {"period", "demand", "baseline_forecast", "price", "promo", "base", "is_future", "tsb"} | set(self.lagged_regressors)
        feats = [c for c in p.columns if c not in drop]
        if self.extra_training:                 # pooled training: product/location codes don't exist across datasets
            return [f for f in feats if f not in set(self.keys) | {"series"}]
        if len(self.keys) == 0:
            feats.remove("series")
        elif p["series"].nunique() > 2000:     # very many series: item/location codes generalise better
            feats.remove("series")
        return feats

    # ------------------------------------------------------------------ 4. models
    def _baselines(self, t):
        F = FREQ[self.freq]
        out = {"Naive": t[f"lag_{self.horizon}"],
               f"Moving average ({F['roll'][1]} {F['label']}s)": t[f"roll_mean_{F['roll'][1]}"]}
        sl = t[f"lag_{F['season']}"]
        if sl.notna().mean() > .8:
            out["Same period last year (rescaled)"] = sl * t["yoy_level"].clip(0.2, 5)
        if "tsb" in t and (t["zero_share"] > .3).any():
            out["TSB (rarely-selling items)"] = t["tsb"]
        if "baseline_forecast" in t and t["baseline_forecast"].notna().any():
            out["Your current forecast"] = t["baseline_forecast"]
        return {k: v.fillna(t["base"]).fillna(0).clip(lower=0) for k, v in out.items()}

    def _default_params(self, n):
        big = n > 20000
        return dict(objective="l1", n_estimators=600 if big else 300, learning_rate=0.03 if big else 0.05,
                    num_leaves=63 if big else 15, min_child_samples=40 if big else 10,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=0.0)

    def _source_rows(self):
        """Feature rows from the extra (pre-training) datasets, built once with this run's horizon."""
        if getattr(self, "_src_cache", None) is None:
            frames = []
            for src in self.extra_training:
                if src.freq != self.freq:
                    raise ValueError("extra_training data must use the same freq")
                src.horizon = self.horizon
                f = src._features(src.panel.copy())
                f = f[(f["base"] > 0) & f[f"lag_{self.horizon}"].notna()].copy()
                f["domain"] = 1
                frames.append(f)
            self._src_cache = pd.concat(frames, ignore_index=True) if frames else None
        return self._src_cache

    def _fit_lgbm(self, tr, params=None):
        tr = tr[(tr["base"] > 0) & tr[f"lag_{self.horizon}"].notna()]
        if lgb is None or not self.use_lightgbm or len(tr) < 150:
            return None
        prm = {**self._default_params(len(tr)), **self.params, **(params or {})}
        half = prm.pop("recency_half_life", self.recency_half_life) or None
        ratio = tr["demand"] / tr["base"]
        y = ratio.clip(upper=ratio.quantile(.999))
        # weight = volume (x recency, if set): big products and recent behaviour count most
        age = (tr["period"].max() - tr["period"]).dt.days / {"W": 7, "M": 30.44, "D": 1}[self.freq]
        w = tr["base"] * (0.5 ** (age / half) if half else 1.0)
        X = tr[self.features]
        if self.extra_training:                 # pre-training data, down-weighted to extra_weight of your data
            src = self._source_rows()
            r = src["demand"] / src["base"]
            X = pd.concat([X, src.reindex(columns=self.features)], ignore_index=True)
            y = pd.concat([y, r.clip(upper=r.quantile(.999))], ignore_index=True)
            w = pd.concat([w, src["base"] * (self.extra_weight * w.sum() / src["base"].sum())], ignore_index=True)
        model = lgb.LGBMRegressor(**prm, verbose=-1, random_state=self.random_state)
        model.fit(X, y, sample_weight=w)
        model.scale_ = 1.0
        return model

    def _fit_lgbm_calibrated(self, tr, val_periods):
        """Inner validation on the last part of the TRAINING data only:
        1) choose the feature set (with / without calendar position: with few years of
           history, month-of-year effects can be memorised noise),
        2) learn a bias-correction factor (L1 models aim at the median and can under-forecast).
        Then refit on all training data."""
        full = list(self.features)
        options = {"all features": full}
        no_cal = [f for f in full if f not in ("month", "period_of_year")]
        if len(no_cal) < len(full):
            options["without month-of-year"] = no_cal
        periods = sorted(tr["period"].unique())
        choice, scale = "all features", 1.0
        self._calib = None
        if len(periods) > 3 * val_periods:
            cut = periods[-val_periods - 1]
            inner, val = tr[tr["period"] <= cut], tr[tr["period"] > cut]
            val = val[val["base"] > 0]
            res = {}
            for name, feats in options.items():
                self.features = feats
                m = self._fit_lgbm(inner)
                if m is None:
                    continue
                pred = self._predict_lgbm(m, val)
                res[name] = (self.wmape(val["demand"], pred), float(np.clip(val["demand"].sum() / max(pred.sum(), 1e-9), 0.9, 1.1)), pred)
            if res:
                # switch to the simpler feature set only if it is clearly better (>2% less error)
                if "without month-of-year" in res and "all features" in res and \
                        res["without month-of-year"][0] < 0.98 * res["all features"][0]:
                    choice = "without month-of-year"
                elif "all features" not in res:
                    choice = min(res, key=lambda k: res[k][0])
                scale = res[choice][1]
                self._calib = (val, res[choice][2] * scale)      # out-of-sample predictions, used for ranges
                self._log("  inner validation: " + ", ".join(f"{k} {v[0]:.2f}%" for k, v in res.items()) + f" -> {choice}")
        self.features = options[choice]
        model = self._fit_lgbm(tr)
        if model is not None:
            model.scale_ = scale
            model.features_ = list(self.features)
        self.features = full
        return model

    # ------------------------------------------------------------------ forecast ranges
    def _range_table(self, actual, pred, base):
        """Quantiles of actual/forecast, by volume group (small series are relatively noisier).
        Built from OUT-OF-SAMPLE forecasts only."""
        d = pd.DataFrame({"a": actual.values, "f": pred.values, "b": base.values})
        d = d[(d["f"] > 0) & d["b"].notna()]
        if len(d) < 30:
            return None
        cuts = list(np.unique(d["b"].quantile([1 / 3, 2 / 3]).values))
        d["g"] = np.digitize(d["b"], cuts)
        lo, hi = self.interval
        q = d.assign(r=d["a"] / d["f"]).groupby("g")["r"].quantile([lo, hi]).unstack()
        return {"cuts": cuts, "q": q, "n": len(d)}

    def _apply_range(self, table, pred, base):
        if table is None:
            return pd.Series(np.nan, index=pred.index), pd.Series(np.nan, index=pred.index)
        g = np.digitize(base.fillna(0).values, table["cuts"])
        q = table["q"].reindex(range(len(table["cuts"]) + 1)).ffill().bfill()
        lo = pred.values * q.iloc[g, 0].values
        hi = pred.values * q.iloc[g, 1].values
        return pd.Series(lo, index=pred.index).clip(lower=0), pd.Series(hi, index=pred.index)

    def _predict_lgbm(self, model, t):
        feats = getattr(model, "features_", self.features)
        return pd.Series((model.predict(t[feats]) * model.scale_ * t["base"].fillna(0)).clip(lower=0), index=t.index)

    @staticmethod
    def wmape(a, f):
        return 100 * np.abs(a - f).sum() / max(a.sum(), 1e-9)

    @staticmethod
    def bias(a, f):
        return 100 * (f - a).sum() / max(a.sum(), 1e-9)

    # ------------------------------------------------------------------ 5. backtest
    def _test_len(self, n_periods):
        tp = self.test_periods or {"W": 26, "M": 6, "D": 56}[self.freq]
        return int(max(1, min(tp, n_periods // 4)))

    # ------------------------------------------------------------------ tuning
    def tune(self, n_trials=25, folds=3, timeout=None, save_path=None, seed=42):
        """Search LightGBM settings with time-series cross-validation.
        Only the periods BEFORE the final test period are used, split into `folds` rolling
        validation windows; the final test stays untouched for an honest before/after comparison.
        The best settings are kept in self.params (only if they beat the defaults) and saved as JSON."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        F = FREQ[self.freq]
        p = self._features(self.panel.copy())
        self.features = self._feature_list(p)
        periods = sorted(p["period"].unique())
        tp = self._test_len(len(periods))
        dev = p[p["period"] < periods[-tp]]
        dp = sorted(dev["period"].unique())
        fl = max(self.horizon, tp // 2)
        splits = []
        for k in range(folds):
            end = len(dp) - k * fl
            if end - fl < len(dp) // 2:
                break
            splits.append((dp[end - fl], dp[end - 1]))
        if not splits:
            self._log("Not enough history to tune; keeping default settings.")
            return self

        def cv(prm):
            errs = []
            for a, b in splits:
                m = self._fit_lgbm(dev[dev["period"] < a], prm)
                if m is None:
                    return float("inf")
                va = dev[(dev["period"] >= a) & (dev["period"] <= b)]
                errs.append(self.wmape(va["demand"], self._predict_lgbm(m, va)))
            return float(np.mean(errs))

        base_score = cv({})
        S = F["season"]

        def objective(trial):
            prm = dict(
                objective=trial.suggest_categorical("objective", ["l1", "huber"]),
                num_leaves=trial.suggest_int("num_leaves", 7, 255, log=True),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                n_estimators=trial.suggest_int("n_estimators", 100, 1500, step=50),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 300, log=True),
                subsample=trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20, log=True),
                recency_half_life=trial.suggest_categorical("recency_half_life", [0, S // 2, S, 2 * S]),
            )
            return cv(prm)

        self._log(f"TUNING  {n_trials} trials x {len(splits)} validation windows of {fl} {F['label']}s "
                  f"(final {tp} {F['label']}s kept out). Default settings: {base_score:.2f}% WMAPE")
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        best, best_score = dict(study.best_params), study.best_value
        improved = best_score < base_score
        self.params = best if improved else {}
        self.tuning = {"default_cv_wmape": round(base_score, 3), "tuned_cv_wmape": round(best_score, 3),
                       "used": "tuned" if improved else "default", "params": best, "trials": len(study.trials),
                       "validation_windows": [f"{pd.Timestamp(a).date()} to {pd.Timestamp(b).date()}" for a, b in splits]}
        self._log(f"  best: {best_score:.2f}% WMAPE -> using {'tuned' if improved else 'default'} settings")
        if save_path:
            Path(save_path).write_text(json.dumps(self.tuning, indent=2, default=str))
        return self

    def backtest(self, end=None):
        """Hold out the last `test_periods` and score every method.
        end: optional date — pretend the data stops there (used for the robustness test)."""
        F = FREQ[self.freq]
        panel = self.panel if end is None else self.panel[self.panel["period"] <= pd.Timestamp(end)]
        p = self._features(panel.copy())
        self.features = self._feature_list(p)
        tp = self._test_len(p["period"].nunique())
        self._tp = tp
        cutoff = sorted(p["period"].unique())[-tp - 1]
        tr, te = p[p["period"] <= cutoff], p[p["period"] > cutoff].copy()
        self._log(f"\nBACKTEST  train to {pd.Timestamp(cutoff).date()}, test {tp} {F['label']}s, "
                  f"{self.horizon} {F['label']}s ahead, {len(self.features)} features")
        preds = self._baselines(te)
        self.model = self._fit_lgbm_calibrated(tr, tp)
        if self.model is not None:
            self._log(f"  bias correction factor learned on training data: {self.model.scale_:.3f}")
            preds["LightGBM"] = self._predict_lgbm(self.model, te)
        else:
            self._log("  LightGBM skipped (too little data or not installed) — using baseline methods")
        for k, v in preds.items():
            te[k] = v.values
        if "TSB (rarely-selling items)" in preds:
            inter = te["zero_share"] > .3
            v = tr[tr["period"] > sorted(tr["period"].unique())[-tp - 1]]
            vi = v[v["zero_share"] > .3]
            best_guess = "LightGBM" if "LightGBM" in preds else "Naive"
            if len(vi) and inter.any():
                if best_guess == "LightGBM" and getattr(self, "_calib", None) is not None:
                    cv, cp = self._calib
                    m = cv["zero_share"] > .3
                    e_best = self.wmape(cv.loc[m, "demand"], cp[m]) if m.any() else np.inf
                else:
                    e_best = self.wmape(vi["demand"], self._baselines(vi)[best_guess])
                e_tsb = self.wmape(vi["demand"], vi["tsb"].fillna(0))
                if e_tsb < 0.95 * e_best:          # decided BEFORE the test period
                    h = preds[best_guess].copy()
                    h[inter.values] = te.loc[inter, "tsb"].fillna(0).values
                    preds[f"{best_guess} + TSB for rarely-selling"] = h
                    te[f"{best_guess} + TSB for rarely-selling"] = h.values
                    self._log(f"  rarely-selling series ({int(inter.groupby(te['series']).any().sum())}): TSB {e_tsb:.1f}% vs {best_guess} {e_best:.1f}% before the test -> hybrid added")
        self.methods = list(preds)
        rows = {}
        tot = te.groupby("period")[["demand"] + self.methods].sum()
        for m in self.methods:
            rows[m] = {"WMAPE % (series level)": self.wmape(te["demand"], te[m]),
                       "Bias %": self.bias(te["demand"], te[m]),
                       "WMAPE % (total)": self.wmape(tot["demand"], tot[m])}
        sc = pd.DataFrame(rows).T
        sc["Error cut vs naive %"] = 100 * (1 - sc["WMAPE % (series level)"] / sc.loc["Naive", "WMAPE % (series level)"])
        self.scores = sc.round(2).sort_values("WMAPE % (series level)")
        compare = [m for m in self.methods if m != "Your current forecast"]
        self.best = self.scores[self.scores.index.isin(compare)].index[0]
        # forecast ranges: calibrated on periods BEFORE the test, then checked on the test
        if self.best == "LightGBM" and getattr(self, "_calib", None) is not None:
            v, vp = self._calib
            table = self._range_table(v["demand"], vp, v["base"])
        else:
            v = tr[tr["period"] > sorted(tr["period"].unique())[-tp - 1]] if tr["period"].nunique() > tp else tr
            table = self._range_table(v["demand"], self._baselines(v).get(self.best.replace(" + TSB for rarely-selling", ""), v["base"])
                                      if self.best != "LightGBM" else v["base"], v["base"])
        te["P10"], te["P90"] = self._apply_range(table, te[self.best], te["base"])
        ok = te["P10"].notna()
        lo, hi = self.interval
        self.range_check = {"target coverage %": round(100 * (hi - lo)),
                            "actual coverage %": float(round(100 * ((te.loc[ok, "demand"] >= te.loc[ok, "P10"]) & (te.loc[ok, "demand"] <= te.loc[ok, "P90"])).mean(), 1)) if ok.any() else None,
                            "average range width % of forecast": float(round(100 * ((te.loc[ok, "P90"] - te.loc[ok, "P10"]).sum() / max(te.loc[ok, self.best].sum(), 1e-9)), 1)) if ok.any() else None}
        self.test = te
        self._log(self.scores.to_string())
        self._log(f"\nBest method on this data: {self.best}")
        self._log(f"Forecast range P{round(100*self.interval[0])}-P{round(100*self.interval[1])}: {self.range_check}")
        return self

    # ------------------------------------------------------------------ 6. forecast the future
    def forecast(self):
        H, p = self.horizon, self.panel.copy()
        end = p["period"].max()
        fut_periods = [end + self._offset(h) for h in range(1, H + 1)]
        last = p[p["period"] == end].drop(columns=["demand", "period"])
        fut = pd.concat([last.assign(period=fp) for fp in fut_periods], ignore_index=True)
        fut["demand"] = np.nan
        fut["is_future"] = 1
        if "promo" in fut:
            fut["promo"] = 0.0
        if self.future_plan_path:                # planned promotions / prices for future periods
            plan = self._read(self.future_plan_path)
            plan.columns = [str(c).strip() for c in plan.columns]
            plan = plan.rename(columns={v: k for k, v in self.cols.items() if isinstance(v, str)})
            plan["period"] = self._period(pd.to_datetime(plan["date"], errors="coerce", dayfirst=self._dayfirst(plan["date"])))
            on = ["period"] + [k for k in self.keys if k in plan]
            for k in self.keys:
                if k in plan:
                    plan[k] = plan[k].astype(str).str.strip()
            for c in ("promo", "price", *self.known_regressors):
                if c in plan:
                    plan[c] = self._to_number(plan[c])
            plan = plan.groupby(on, as_index=False).mean(numeric_only=True)
            self._log(f"  Future plan loaded: {len(plan)} rows")
            for c in ("promo", "price", *self.known_regressors):
                if c in plan and c in fut:
                    fut = fut.drop(columns=c).merge(plan[on + [c]], on=on, how="left")
                    fut[c] = fut[c].fillna(0 if c == "promo" else np.nan)
        elif "promo" in p:
            self._log("  No future promo plan given: future periods assume NO promotion.")
        allp = pd.concat([p.assign(is_future=0), fut], ignore_index=True).sort_values(["series", "period"])
        allp = self._features(allp)
        f = allp[allp["is_future"] == 1].copy()
        hybrid = self.best.endswith("+ TSB for rarely-selling")
        core = self.best.replace(" + TSB for rarely-selling", "")
        if core == "LightGBM" and self.model is not None:
            hist = allp[allp["is_future"] == 0]
            self.final_model = self._fit_lgbm_calibrated(hist, self._tp)   # refit on all history
            f["LightGBM"] = self._predict_lgbm(self.final_model, f).values
        base_cols = self._baselines(f)
        f["forecast"] = f[core].values if core in f else base_cols[core].values
        if hybrid:
            m = (f["zero_share"] > .3).values
            f.loc[m, "forecast"] = f.loc[m, "tsb"].fillna(0).values
        f["method"] = self.best
        t = self.test
        table = self._range_table(t["demand"], t[self.best], t["base"])
        f["P10"], f["P90"] = self._apply_range(table, f["forecast"], f["base"])
        lo, hi = self.interval
        f = f.rename(columns={"P10": f"P{round(100*lo)}", "P90": f"P{round(100*hi)}"})
        self.future = f[["period", "series"] + self.keys + ["forecast", f"P{round(100*lo)}", f"P{round(100*hi)}", "method"]].reset_index(drop=True)
        self._log(f"\nFORECAST  {H} {FREQ[self.freq]['label']}s after {end.date()} for {f['series'].nunique()} series")
        return self

    # ------------------------------------------------------------------ 7. outputs
    def save(self):
        import matplotlib
        import matplotlib.ticker
        import matplotlib.pyplot as plt
        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.future.to_csv(out / "future_forecast.csv", index=False)
        self.scores.to_csv(out / "backtest_scores.csv")
        cols = ["period", "series"] + self.keys + ["demand"] + self.methods + ["P10", "P90"]
        self.test[cols].to_csv(out / "backtest_forecasts.csv", index=False)
        (out / "data_check.json").write_text(json.dumps({**self.report, "forecast_range_check": self.range_check}, indent=2, ensure_ascii=False, default=str))

        # chart 1: total demand, backtest + future
        hist = self.panel.groupby("period")["demand"].sum()
        tot = self.test.groupby("period")[["demand"] + self.methods].sum()
        fut = self.future.groupby("period")["forecast"].sum()
        show = hist[hist.index >= tot.index.min() - self._offset(2 * len(tot))]
        fig, ax = plt.subplots(figsize=(13, 4.8))
        ax.plot(show.index, show.values, color="black", lw=2, label="Actual")
        styles = {"LightGBM": dict(color="#b8740c", lw=2.2), "Naive": dict(color="#bfbfbf", lw=1.3, ls=":")}
        for m in self.methods:
            st = styles.get(m, dict(lw=1.5, ls="--", alpha=.8))
            ax.plot(tot.index, tot[m], label=f"{m} ({self.scores.loc[m, 'WMAPE % (total)']:.1f}%)", **st)
        ax.plot(fut.index, fut.values, color="#c55a11", lw=2.5, marker="o", label=f"Future forecast ({self.best})")
        ax.axvspan(tot.index.min(), tot.index.max(), color="#f2f2f2", zorder=0)
        ax.text(tot.index.min(), ax.get_ylim()[1], " test period", va="top", color="#7f7f7f")
        ax.set_title(f"Total demand: backtest ({self.horizon} {FREQ[self.freq]['label']}s ahead) and future forecast\n"
                     f"legend = WMAPE on total")
        ax.grid(alpha=.3)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel("demand per period")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "chart_total_forecast.png", dpi=150)
        plt.close(fig)

        if self.model is not None:
            imp = pd.Series(self.model.booster_.feature_importance("gain"), index=self.model.features_)
            imp = (100 * imp / imp.sum()).sort_values().tail(15)
            fig, ax = plt.subplots(figsize=(8, 6))
            imp.plot.barh(ax=ax, color="#b8740c")
            ax.set_xlabel("% of total gain")
            ax.set_title("What drives the forecast")
            fig.tight_layout()
            fig.savefig(out / "chart_drivers.png", dpi=150)
            plt.close(fig)
        self._log(f"\nSaved results to {out.resolve()}")
        return self

    def run(self):
        return self.load().check().backtest().forecast().save()

    def summary(self):
        s = self.scores
        b = s.loc[self.best]
        n = s.loc["Naive"]
        txt = (f"{self.report['series']} series, {self.report['periods']} {FREQ[self.freq]['label']}s "
               f"({self.report['first_period']} to {self.report['last_period']}).\n"
               f"Best method: {self.best} — WMAPE {b['WMAPE % (series level)']:.1f}% vs naive "
               f"{n['WMAPE % (series level)']:.1f}% ({b['Error cut vs naive %']:.0f}% less error), bias {b['Bias %']:+.1f}%.")
        if "Your current forecast" in s.index:
            c = s.loc["Your current forecast", "WMAPE % (series level)"]
            txt += f"\nForecast value added vs your current forecast: {c - b['WMAPE % (series level)']:+.1f} WMAPE points."
        print(txt)
        return txt


# --------------------------------------------------------------------------- command line
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python forecaster.py config.json")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Forecaster(**cfg).run().summary()
