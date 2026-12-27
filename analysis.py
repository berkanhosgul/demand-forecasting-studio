"""
analysis.py — business analysis on top of a Forecaster run (Section 2).

    from forecaster import Forecaster
    import analysis as A
    fc = Forecaster(...).run()
    A.report(fc)          # runs everything below, prints findings, saves charts

Every analysis only runs when the data has what it needs (promo, price, country, current forecast).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BLUE, LIGHT, ORANGE, GREY = "#b8740c", "#9dc3e6", "#555555", "#7f7f7f"


def _out(fc, name):
    p = Path(fc.output_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def _season(fc):
    return {"D": 7 * 13, "W": 52, "M": 12}[fc.freq]   # window used for "recent" statistics


# --------------------------------------------------------------------------- ABC / XYZ
def abc_xyz(fc, plot=True):
    """A = top 80% of volume, B = next 15%, C = last 5%.
    X = stable (CV < 0.5), Y = variable (0.5–1.0), Z = erratic (CV >= 1.0), on the last season."""
    p = fc.panel
    recent = p[p["period"] > p["period"].max() - fc._offset(_season(fc))]
    g = recent.groupby("series")["demand"]
    s = pd.DataFrame({"volume": g.sum(), "cv": g.std() / g.mean().replace(0, np.nan)}).fillna({"cv": 9})
    s = s.sort_values("volume", ascending=False)
    share = s["volume"].cumsum() / s["volume"].sum()
    s["ABC"] = np.where(share <= .80, "A", np.where(share <= .95, "B", "C"))
    s.loc[s.index[0], "ABC"] = "A"
    s["XYZ"] = np.where(s["cv"] < .5, "X", np.where(s["cv"] < 1.0, "Y", "Z"))
    s["class"] = s["ABC"] + s["XYZ"]
    cnt = s.pivot_table(index="ABC", columns="XYZ", values="volume", aggfunc="size").reindex(index=list("ABC"), columns=list("XYZ")).fillna(0)
    vol = s.pivot_table(index="ABC", columns="XYZ", values="volume", aggfunc="sum").reindex(index=list("ABC"), columns=list("XYZ")).fillna(0)
    vol = 100 * vol / vol.values.sum()
    if plot:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.imshow(vol.values, cmap="Blues", vmin=0, vmax=max(vol.values.max(), 1))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(cnt.iat[i, j])} series\n{vol.iat[i, j]:.0f}% of volume", ha="center", va="center",
                        color="white" if vol.iat[i, j] > vol.values.max() * .55 else "black", fontsize=9)
        ax.set_xticks(range(3), ["X  stable", "Y  variable", "Z  erratic"])
        ax.set_yticks(range(3), ["A  top 80%", "B  next 15%", "C  last 5%"])
        ax.set_title("ABC (volume) × XYZ (variability), last year")
        fig.tight_layout()
        fig.savefig(_out(fc, "analysis_abc_xyz.png"), dpi=150)
        plt.show()
    return s, cnt, vol


# --------------------------------------------------------------------------- promotions
def _baseline_nonpromo(p, window=8):
    """Each period's 'normal' demand = median of the previous `window` periods without promotion."""
    clean = p["demand"].where(p["promo"].fillna(0) == 0)
    return clean.groupby(p["series"]).transform(lambda x: x.shift(1).rolling(window, min_periods=3).median())


def promo_lift(fc, plot=True):
    """Median uplift vs. the non-promo baseline, by promotion depth, plus the dip in the period after."""
    p = fc.panel.copy()
    if "promo" not in p or p["promo"].fillna(0).eq(0).all():
        print("Promotion analysis: no promotion column in the data.")
        return None
    p["baseline"] = _baseline_nonpromo(p)
    p = p[p["baseline"] > 0]
    p["lift"] = p["demand"] / p["baseline"] - 1
    nz = p.loc[p["promo"] > 0, "promo"]
    if nz.nunique() <= 10:                     # discount % or a small set of mechanics
        p["depth"] = p["promo"].where(p["promo"] > 0, 0).map(lambda v: "none" if v == 0 else f"{v:g}")
        order = ["none"] + [f"{v:g}" for v in sorted(nz.unique())]
    else:                                      # counts / intensities -> quartiles
        q = nz.quantile([.25, .5, .75]).values
        labels = ["light", "medium", "strong", "very strong"]
        p["depth"] = "none"
        p.loc[p["promo"] > 0, "depth"] = pd.cut(nz, [-np.inf, *q, np.inf], labels=labels).astype(str)
        order = ["none"] + labels
    t = p.groupby("depth")["lift"].agg(median_uplift="median", periods="size").reindex(order).dropna()
    t["median_uplift"] = (100 * t["median_uplift"]).round(1)
    nxt = p.groupby("series")["promo"].shift(1)
    after = p[(nxt > 0) & (p["promo"] == 0)]["lift"].median()
    if plot:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        tt = t.drop(index="none", errors="ignore")
        ax.bar(tt.index.astype(str), tt["median_uplift"], color=BLUE)
        for i, v in enumerate(tt["median_uplift"]):
            ax.text(i, v, f"+{v:.0f}%" if v >= 0 else f"{v:.0f}%", ha="center", va="bottom")
        ax.axhline(0, color="black", lw=.8)
        ax.margins(y=.15)
        ax.set_xlabel(f"promotion depth ({fc.cols.get('promo', 'promo')})")
        ax.set_ylabel("median uplift vs. normal weeks (%)")
        ax.set_title(f"Promotion uplift  ·  period after a promotion: {100 * after:+.0f}%")
        ax.grid(axis="y", alpha=.3)
        fig.tight_layout()
        fig.savefig(_out(fc, "analysis_promo_uplift.png"), dpi=150)
        plt.show()
    return t, after


# --------------------------------------------------------------------------- price increases
def price_increase_effect(fc, threshold=0.01, plot=True):
    """Event study around list-price increases: demand vs. normal, 3 periods before to 3 after.
    Shows pre-buying (customers stock up before the increase) and the dip after."""
    p = fc.panel.copy()
    if "price" not in p or p["price"].isna().all():
        print("Price analysis: no price column in the data.")
        return None
    g = p.groupby("series")
    p["chg"] = p["price"] / g["price"].shift(1) - 1
    p["norm"] = g["demand"].transform(lambda x: x.shift(4).rolling(6, min_periods=3).median())
    p["i"] = g.cumcount()
    events = p[p["chg"] > threshold][["series", "i", "chg"]]
    if events.empty:
        print("Price analysis: no price increases found.")
        return None
    rows = []
    idx = p.set_index(["series", "i"])
    for s, i, c in events.itertuples(index=False):
        base = idx.loc[(s, i), "norm"] if (s, i) in idx.index else np.nan
        if not base or np.isnan(base) or base <= 0:
            continue
        for k in range(-3, 4):
            if (s, i + k) in idx.index:
                rows.append((k, idx.loc[(s, i + k), "demand"] / base - 1))
    ev = pd.DataFrame(rows, columns=["k", "effect"]).groupby("k")["effect"].median() * 100
    if plot:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(ev.index, ev.values, color=[ORANGE if k == -1 else (LIGHT if k >= 0 else GREY) for k in ev.index])
        for k, v in ev.items():
            ax.text(k, v, f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top")
        ax.axhline(0, color="black", lw=.8)
        ax.margins(y=.18)
        ax.set_xticks(range(-3, 4), [f"{k:+d}" if k else "increase" for k in range(-3, 4)])
        ax.set_xlabel(f"{ {'W': 'weeks', 'M': 'months', 'D': 'days'}[fc.freq]} relative to the price increase")
        ax.set_ylabel("demand vs. normal (%)")
        ax.set_title(f"Price increases: {len(events)} events, median increase {100 * events['chg'].median():.1f}%")
        ax.grid(axis="y", alpha=.3)
        fig.tight_layout()
        fig.savefig(_out(fc, "analysis_price_increase.png"), dpi=150)
        plt.show()
    return ev, len(events), float(events["chg"].median())


# --------------------------------------------------------------------------- holidays
def holiday_effect(fc, min_days=1):
    """Total demand in the period before and the period of each holiday, vs. normal."""
    if not fc.country:
        print("Holiday analysis: set country=... to use it.")
        return None
    import holidays as H
    tot = fc.panel.groupby("period")["demand"].sum()
    norm = tot.shift(1).rolling(8, min_periods=4).median()
    years = range(tot.index.min().year, tot.index.max().year + 1)
    hd = pd.Series(H.country_holidays(fc.country, years=years))
    hd.index = pd.to_datetime(hd.index)
    hd = hd.str.split("; ").explode()          # two holidays on one day -> count for both
    first = hd.groupby(hd.values).apply(lambda x: sorted(x.index))
    rows = []
    for name, dates in first.items():
        starts = [d for i, d in enumerate(dates) if i == 0 or (d - dates[i - 1]).days > 3]   # first day of each occurrence
        for d in starts:
            per = fc._period(pd.Series([d])).iloc[0]
            for k, label in [(-1, "period before"), (0, "holiday period")]:
                t = per + fc._offset(k) if k else per
                if t in tot.index and norm.get(t, np.nan) > 0:
                    rows.append((name, label, tot[t] / norm[t] - 1))
    if not rows:
        return None
    r = pd.DataFrame(rows, columns=["holiday", "when", "effect"])
    t = (100 * r.pivot_table(index="holiday", columns="when", values="effect", aggfunc="median")).round(1)
    t["times seen"] = r[r["when"] == "holiday period"].groupby("holiday").size()
    # normal week-to-week noise of total demand: effects smaller than this are not meaningful
    hol_periods = {fc._period(pd.Series([d])).iloc[0] for d in hd.index}
    mask = ~tot.index.isin(list(hol_periods) + [p + fc._offset(-1) for p in hol_periods])
    t.attrs["noise"] = float(100 * (tot[mask] / norm[mask] - 1).abs().median())
    return t.sort_values("period before", ascending=False)


# --------------------------------------------------------------------------- accuracy by class
def accuracy_by_class(fc, classes):
    te = fc.test.merge(classes[["ABC", "XYZ", "class"]], left_on="series", right_index=True, how="left")
    methods = [fc.best, "Naive"] + (["Your current forecast"] if "Your current forecast" in fc.methods else [])
    methods = list(dict.fromkeys(methods))
    out = te.groupby("ABC").apply(lambda x: pd.Series({m: fc.wmape(x["demand"], x[m]) for m in methods}
                                                      | {"share of volume %": 100 * x["demand"].sum() / te["demand"].sum()}))
    if "Your current forecast" in methods:
        out["FVA vs current forecast (pts)"] = out["Your current forecast"] - out[fc.best]
    return out.round(1)


# --------------------------------------------------------------------------- one call
def report(fc):
    findings = []
    print("=" * 70, "\n1. DATA CHECK")
    r = fc.report
    for k in ["series", "periods", "first_period", "last_period", "negative_quantities_set_to_0",
              "missing_periods_filled_with_0", "short_series_lt_2_seasons", "intermittent_series_gt_50pct_zero",
              "stopped_series_no_sales_last_season", "unusual_periods_check_for_events"]:
        print(f"   {k:40s} {r.get(k)}")
    if r.get("unusual_periods_check_for_events"):
        print("   -> Only ONE-OFF causes (strike, disaster, pipeline fill, system migration) go in events=[...].\n"
              "      Peaks that repeat every year (e.g. the week before Bayram) are real seasonality: leave them in.")

    print("=" * 70, "\n2. ABC / XYZ")
    cls, cnt, vol = abc_xyz(fc)
    a = cls[cls["ABC"] == "A"]
    findings.append(f"{len(a)} of {len(cls)} series ({100 * len(a) / len(cls):.0f}%) make 80% of volume; "
                    f"{(cls['XYZ'] == 'Z').sum()} series are erratic (Z).")

    print("=" * 70, "\n3. PROMOTIONS")
    pr = promo_lift(fc)
    if pr is not None:
        t, after = pr
        print(t.to_string())
        deep = t.drop(index="none", errors="ignore")
        findings.append(f"Promotions lift demand by a median {deep['median_uplift'].min():+.0f}% to {deep['median_uplift'].max():+.0f}% "
                        f"depending on depth; the period after a promotion is {100 * after:+.0f}% vs. normal.")

    print("=" * 70, "\n4. PRICE INCREASES")
    pe = price_increase_effect(fc)
    if pe is not None:
        ev, n, med = pe
        findings.append(f"Before a price increase ({n} events, median +{100 * med:.0f}%) demand is {ev.get(-1, np.nan):+.0f}% "
                        f"vs. normal (pre-buying); in the increase period it is {ev.get(0, np.nan):+.0f}%.")

    print("=" * 70, "\n5. HOLIDAYS (total demand vs. normal, %)")
    he = holiday_effect(fc)
    if he is not None:
        print(he.to_string())
        print(f"   Typical week-to-week noise: ±{he.attrs['noise']:.0f}%. Effects inside this band are not meaningful.")
        print("   Each holiday is seen only a few times, and seasonality can mix in (a summer holiday can look negative\n"
              "   because summer is low season). Treat the big, repeated effects (e.g. the Bayrams) as the reliable ones.")
        top = he["period before"].idxmax()
        findings.append(f"Strongest holiday effect: {top}, {he.loc[top, 'period before']:+.0f}% in the period before.")

    print("=" * 70, "\n6. FORECAST ACCURACY BY CLASS (WMAPE %)")
    acc = accuracy_by_class(fc, cls)
    print(acc.to_string())
    b = fc.scores.loc[fc.best]
    findings.append(f"Best method {fc.best}: WMAPE {b['WMAPE % (series level)']:.1f}% "
                    f"({b['Error cut vs naive %']:.0f}% less error than naive), bias {b['Bias %']:+.1f}%.")
    if "FVA vs current forecast (pts)" in acc:
        findings.append(f"Versus the current forecast: {acc.loc['A', 'FVA vs current forecast (pts)']:+.1f} WMAPE points on A items, "
                        f"{acc['FVA vs current forecast (pts)'].mean():+.1f} on average.")

    print("=" * 70, "\n7. FORECAST RANGES (P10-P90)")
    print("  ", fc.range_check)
    if fc.range_check.get("actual coverage %") is not None:
        findings.append(f"Forecast ranges: actual demand fell inside the P10-P90 range {fc.range_check['actual coverage %']:.0f}% "
                        f"of the time (target 80%).")

    print("=" * 70, "\n8. STOCK NEEDED FOR THE SAME SERVICE (98% fill rate, lead time 1 period)")
    inv = inventory_impact(fc)
    print(inv.to_string())
    ref = [c for c in inv.columns if c.startswith("stock vs")][0]
    findings.append(f"For the same 98% fill rate, {fc.best} needs {inv.loc[fc.best, ref]:+.0f}% stock {ref.replace('stock ', '').replace(' %', '')}.")

    print("=" * 70, "\nKEY FINDINGS")
    for i, f in enumerate(findings, 1):
        print(f" {i}. {f}")
    Path(_out(fc, "analysis_findings.txt")).write_text("\n".join(findings), encoding="utf-8")
    cls.to_csv(_out(fc, "analysis_abc_xyz.csv"))
    return findings


# --------------------------------------------------------------------------- how much history is needed?
def history_curve(fc, lengths=None, test_periods=None, plot=True):
    """Retrain with only the last N periods of history and score every run on the SAME final test
    periods. Shows how accuracy improves with more history (useful for deciding how much data to ask for)."""
    import copy
    season = {"D": 365, "W": 52, "M": 12}[fc.freq]
    tp = test_periods or fc._test_len(fc.panel["period"].nunique())
    periods = sorted(fc.panel["period"].unique())
    avail = len(periods) - tp
    lengths = lengths or sorted({int(season * k) for k in (1, 1.5, 2, 2.5, 3) if season * k < avail} | {avail})
    rows = []
    for L in lengths:
        c = copy.copy(fc)
        c.verbose, c.test_periods = False, tp
        c.panel = fc.panel[fc.panel["period"] >= periods[max(0, len(periods) - tp - L)]].copy()
        c.backtest()
        s = c.scores
        simple = s.drop(index=[i for i in ("LightGBM", "Your current forecast") if i in s.index])["WMAPE % (series level)"].min()
        rows.append({"history (periods)": L, "years": round(L / season, 1),
                     "LightGBM WMAPE %": s.loc["LightGBM", "WMAPE % (series level)"] if "LightGBM" in s.index else np.nan,
                     "LightGBM bias %": s.loc["LightGBM", "Bias %"] if "LightGBM" in s.index else np.nan,
                     "best simple method WMAPE %": simple, "method the tool picks": c.best})
    out = pd.DataFrame(rows).set_index("history (periods)")
    if plot:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(out["years"], out["LightGBM WMAPE %"], marker="o", color=BLUE, lw=2, label="LightGBM")
        ax.plot(out["years"], out["best simple method WMAPE %"], marker="s", color=GREY, ls="--", label="best simple method")
        for x, y in zip(out["years"], out["LightGBM WMAPE %"]):
            ax.text(x, y, f" {y:.1f}%", va="bottom", fontsize=9)
        ax.set_xlabel("years of history used for training")
        ax.set_ylabel("WMAPE % on the same test periods")
        ax.set_title("How much history does the model need?")
        ax.grid(alpha=.3); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(_out(fc, "history_curve.png"), dpi=150); plt.show()
    return out


# --------------------------------------------------------------------------- business impact: stock and service
def _simulate(dem, fc, k, sigma, L):
    """Periodic review, order-up-to policy, lost sales. dem, fc: (series x periods) arrays.
    Each period: receive orders, serve demand, then order up to forecast*(L+1) + k*sigma*sqrt(L+1)."""
    n, T = dem.shape
    ss = k * sigma * np.sqrt(L + 1)
    # forecast of demand over the next L+1 periods (uses forecasts already made, padded at the end)
    fpad = np.concatenate([fc, np.repeat(fc[:, -1:], L + 1, axis=1)], axis=1)
    cover = np.stack([fpad[:, t:t + L + 1].sum(1) for t in range(T)], axis=1)
    on_hand = cover[:, 0] + ss
    pipeline = np.zeros((n, L + 1))
    served = inv = 0.0
    for t in range(T):
        on_hand = on_hand + pipeline[:, 0]
        pipeline = np.roll(pipeline, -1, axis=1); pipeline[:, -1] = 0
        s = np.minimum(on_hand, dem[:, t]); served += s.sum(); on_hand -= s
        inv += on_hand.sum()
        order = np.maximum(0, cover[:, t] + ss - (on_hand + pipeline.sum(1)))
        pipeline[:, L] += order
    return served / max(dem.sum(), 1e-9), inv / T


def inventory_impact(fc, fill_target=0.98, lead_time=1, methods=None, plot=True):
    """What does better forecasting mean for stock? For each method, find the safety stock that reaches the
    same fill rate (share of demand served from stock) in a simulation of the test period, and compare the
    average stock needed. Forecast error spread (sigma) per series is measured on the test period for every
    method in the same way, so the comparison is fair between methods."""
    te = fc.test.copy()
    methods = methods or [m for m in [fc.best, "Naive", [x for x in fc.methods if x.startswith("Moving")][0],
                                      "Your current forecast"] if m in te.columns]
    methods = list(dict.fromkeys(methods))
    piv = lambda c: te.pivot_table(index="series", columns="period", values=c, aggfunc="sum").fillna(0).values
    dem = piv("demand")
    rows = []
    for m in methods:
        f = piv(m)
        sigma = (dem - f).std(axis=1)
        lo, hi = 0.0, 8.0
        for _ in range(40):                      # find k that just reaches the fill-rate target
            mid = (lo + hi) / 2
            fr, _ = _simulate(dem, f, mid, sigma, lead_time)
            lo, hi = (mid, hi) if fr < fill_target else (lo, mid)
        fr, inv = _simulate(dem, f, hi, sigma, lead_time)
        rows.append({"method": m, "fill rate %": 100 * fr, "average stock": inv,
                     "weeks of cover" if fc.freq == "W" else "periods of cover": inv / (dem.sum() / dem.shape[1]),
                     "safety stock": (hi * sigma * np.sqrt(lead_time + 1)).sum()})
    out = pd.DataFrame(rows).set_index("method")
    ref = "Your current forecast" if "Your current forecast" in out.index else "Naive"
    out[f"stock vs {ref} %"] = 100 * (out["average stock"] / out.loc[ref, "average stock"] - 1)
    if plot:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        colors = [BLUE if m == fc.best else (ORANGE if m == "Your current forecast" else "#bfbfbf") for m in out.index]
        ax.barh(out.index[::-1], out["average stock"][::-1], color=colors[::-1])
        for i, (m, r) in enumerate(out[::-1].iterrows()):
            ax.text(r["average stock"], i, f"  {r[f'stock vs {ref} %']:+.0f}%", va="center", fontsize=9)
        ax.set_xlabel("average stock needed")
        import matplotlib.ticker as mt
        ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(f"Stock needed for the same {100 * fill_target:.0f}% fill rate (lead time {lead_time} {'week' if fc.freq == 'W' else 'period'})")
        ax.margins(x=.15); ax.grid(axis="x", alpha=.3)
        fig.tight_layout(); fig.savefig(_out(fc, "inventory_impact.png"), dpi=150); plt.show()
    return out.round(2)


# --------------------------------------------------------------------------- new products
def launch_forecast(fc, like, scale=1.0, name="NEW PRODUCT"):
    """A new product has no history, so borrow the future forecast of a similar existing product
    (`like` = a series name or an item code) and scale it (e.g. 0.6 = expected at 60% of that product)."""
    f = fc.future
    m = f["series"].astype(str).eq(like)
    if not m.any():
        m = f[fc.keys[0]].astype(str).eq(like) if fc.keys else m
    if not m.any():
        raise ValueError(f"'{like}' not found; use a series name like {f['series'].iloc[0]!r}")
    cols = [c for c in f.columns if c == "forecast" or c.startswith("P")]
    out = f[m].groupby("period")[cols].sum() * scale
    out.insert(0, "series", name)
    out["method"] = f"analog of {like} x {scale:g}"
    return out.reset_index()


# --------------------------------------------------------------------------- store vs national consistency
def hierarchy_check(fc):
    """The tool forecasts each series and adds them up (bottom-up), so store/customer forecasts always add
    up to the national forecast. This checks whether forecasting the national total directly (and splitting
    it by recent shares: top-down) would be more accurate at either level."""
    from forecaster import Forecaster
    te = fc.test
    agg = {"demand": "sum"} | ({"promo": "sum"} if "promo" in fc.panel else {})
    tot = fc.panel.groupby("period", as_index=False).agg(agg).rename(columns={"period": "date"})
    cols = {"date": "date", "demand": "demand"} | ({"promo": "promo"} if "promo" in tot else {})
    d = Forecaster(data=tot, columns=cols, freq=fc.freq, horizon=fc.horizon, country=fc.country, events=fc.events,
                   test_periods=fc._tp, verbose=False).load().check().backtest()
    direct = d.test.set_index("period")[d.best]
    bu = te.groupby("period")[fc.best].sum()
    actual = te.groupby("period")["demand"].sum()
    share = te["base"] / te.groupby("period")["base"].transform("sum")
    td = share * te["period"].map(direct)
    # reconciled: keep the series' own pattern, scale them so they add up to the direct national forecast
    rec = te[fc.best] * te["period"].map(direct / bu)
    fc.test["reconciled"] = rec.values
    return pd.DataFrame({
        "national WMAPE %": {"bottom-up (sum of series forecasts)": fc.wmape(actual, bu),
                             f"direct national forecast ({d.best})": fc.wmape(actual, direct.reindex(actual.index))},
        "series WMAPE %": {"bottom-up (sum of series forecasts)": fc.wmape(te["demand"], te[fc.best]),
                           f"direct national forecast ({d.best})": fc.wmape(te["demand"], td)}}).round(2).assign(
        **{"note": ["each series forecast on its own", "split to series by recent shares (top-down)"]}).pipe(
        lambda t: pd.concat([t, pd.DataFrame({"national WMAPE %": [fc.wmape(actual, direct.reindex(actual.index))],
                                              "series WMAPE %": [fc.wmape(te["demand"], rec)],
                                              "note": ["series forecasts scaled to add up to the direct national forecast"]},
                                             index=["reconciled (both)"]).round(2)]))
