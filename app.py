"""
Demand Forecasting Studio: a point-and-click front end for forecaster.py
==========================================================================
Start it with:   streamlit run app.py      
When you run it on your own computer, uploaded files stay on that computer.
"""
from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
import ui
from forecaster import FREQ, Forecaster
from ui import kpi, nice_layout

HERE = Path(__file__).parent
DEMO_DATA, DEMO_PLAN = HERE / "demo_sales.csv", HERE / "demo_future_plan.csv"

INK, BLUE, ORANGE, GREY, BAND = "#000000", "#b8740c", "#555555", "#9a9a9a", "rgba(184,116,12,0.18)"
FEATURE_NAMES = {"period_of_year": "time of year", "month": "month", "price_increase_next": "price increase coming next",
                 "yoy_level": "same period last year", "series": "which product/place", "promo_rel": "promotion (vs usual)",
                 "price_vs_avg": "price vs usual", "seasonal_ratio": "seasonal pattern", "base": "recent average level",
                 "promo": "promotion", "holiday_days": "holiday days", "pre_holiday": "week before a holiday",
                 "has_month_start": "month start in period", "has_mid_month": "mid-month (payday)",
                 "has_month_end": "month end in period", "zero_share": "share of zero-sales periods"}
FEATURE_NAMES.update({"promo_on": "promotion running", "promo_rel_lag": "promotion last period",
                      "promo_rel_next": "promotion next period", "price_change_vs_lag": "recent price change",
                      "roll_max": "recent peak", "roll_std": "recent ups and downs", "trend_ratio": "recent trend",
                      "holidays": "holidays in period", "holidays_next": "holidays next period",
                      "day_of_week": "day of week", "day_of_month": "day of month", "event": "one-off event"})


def friendly(name, unit):
    import re as _re
    m = _re.match(r"^lag_(\d+)$", name)
    if m:
        return f"sales {m.group(1)} {unit}s before"
    m = _re.match(r"^roll_mean_()(\d+)$", name)
    if m:
        return f"average of last {m.group(2)} {unit}s"
    return FEATURE_NAMES.get(name, name.replace("_", " "))


FREQ_NAMES = {"W": "Week", "M": "Month", "D": "Day"}
COUNTRIES = {"Türkiye": "TR", "None (no holidays)": None, "Ecuador": "EC", "Germany": "DE", "United Kingdom": "GB",
             "United States": "US", "Netherlands": "NL", "France": "FR"}
ROLE_LABELS = {"date": "Date", "demand": "Sales quantity", "item": "Product column(s)", "location": "Place column(s)",
               "promo": "Promotion / discount", "price": "Price", "baseline_forecast": "Your current forecast"}

ui.setup("Demand Forecasting Studio")


# --------------------------------------------------------------------------- helpers
def save_upload(upload) -> str:
    d = Path(tempfile.gettempdir()) / "forecast_app"
    d.mkdir(exist_ok=True)
    p = d / upload.name
    p.write_bytes(upload.getbuffer())
    return str(p)


@st.cache_data(show_spinner=False)
def inspect_file(path: str):
    """Read the file once and guess which column is what."""
    probe = Forecaster(data_path=path, verbose=False)
    raw = probe._read(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    try:
        guessed = Forecaster(data=raw, verbose=False).load().cols
    except Exception:
        guessed = {}
    dates = pd.to_datetime(raw[guessed["date"]], errors="coerce", dayfirst=Forecaster._dayfirst(raw[guessed["date"]])) \
        if "date" in guessed else pd.Series(dtype="datetime64[ns]")
    step = pd.Series(sorted(dates.dropna().unique())).diff().dt.days.median() if dates.notna().any() else np.nan
    freq = "M" if step >= 27 else "W"
    return raw.head(200), list(raw.columns), len(raw), guessed, freq


def parse_events(text):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.replace(" to ", ",").split(",") if x.strip()]
        out.append(parts[0] if len(parts) == 1 else parts[:2])
    return out


def run_model(path, columns, freq, horizon, country, events, plan_path, fill, lead):
    fc = Forecaster(data_path=path, columns=columns, freq=freq, horizon=horizon, country=country, events=events,
                    future_plan_path=plan_path, output_dir=str(Path(tempfile.gettempdir()) / "forecast_app_out"))
    log = io.StringIO()
    with st.status("Running the forecast…", expanded=True) as status, contextlib.redirect_stdout(log):
        st.write("1/5  Reading and checking the data")
        fc.load().check()
        st.write(f"2/5  Testing every method (LightGBM and the simple ones) on the last {fc._test_len(fc.panel['period'].nunique())} "
                 f"{FREQ[freq]['label']}s (the model never sees them)")
        fc.backtest()
        st.write("3/5  Forecasting the future")
        fc.forecast()
        st.write("4/5  Measuring promotion, price and holiday effects")
        res = {"log": None}
        res["classes"] = A.abc_xyz(fc, plot=False)[0]
        res["by_class"] = A.accuracy_by_class(fc, res["classes"])
        res["promo"] = A.promo_lift(fc, plot=False) if "promo" in fc.panel else None
        res["price"] = A.price_increase_effect(fc, plot=False) if "price" in fc.panel else None
        res["holiday"] = A.holiday_effect(fc) if country else None
        st.write("5/5  Simulating stock needed for the target fill rate")
        res["stock"] = A.inventory_impact(fc, fill_target=fill, lead_time=lead, plot=False)
        status.update(label="Done", state="complete", expanded=False)
    res["log"] = log.getvalue()
    return fc, res


def to_excel(fc, res) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        fut = fc.future.copy()
        fut["period"] = fut["period"].dt.date
        fut.to_excel(xl, sheet_name="Future forecast", index=False)
        fc.scores.to_excel(xl, sheet_name="Accuracy by method")
        cols = ["period", "series"] + fc.keys + ["demand"] + fc.methods + ["P10", "P90"]
        bt = fc.test[cols].copy()
        bt["period"] = bt["period"].dt.date
        bt.to_excel(xl, sheet_name="Backtest detail", index=False)
        res["stock"].to_excel(xl, sheet_name="Stock impact")
        res["classes"].to_excel(xl, sheet_name="ABC-XYZ classes")
        pd.Series({k: str(v) for k, v in fc.report.items()}, name="value").to_excel(xl, sheet_name="Data check")
    return buf.getvalue()


# --------------------------------------------------------------------------- sidebar: inputs
st.sidebar.title("Demand Forecasting Studio")
page = st.sidebar.radio("Page", ["Forecast", "Evidence on real data"])
if page == "Evidence on real data":
    import evidence_page
    evidence_page.render()
    st.stop()

source = st.sidebar.radio("Data", ["Try the demo data", "Upload my sales file"], index=0)
plan_path = None
if source == "Upload my sales file":
    up = st.sidebar.file_uploader("Sales history (CSV or Excel)", type=["csv", "xlsx", "xls", "zip", "parquet"])
    data_path = save_upload(up) if up else None
    plan_up = st.sidebar.file_uploader("Optional: future promotion / price plan", type=["csv", "xlsx", "xls"])
    plan_path = save_upload(plan_up) if plan_up else None
else:
    data_path = str(DEMO_DATA)
    plan_path = str(DEMO_PLAN)
    st.sidebar.caption("Demo: 36 products × regions, 3.5 years of weekly sales. Made-up data.")

if not data_path:
    st.title("Demand Forecasting Studio")
    st.markdown("Upload a sales file on the left, or choose **Try the demo data**.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Upload**  \nOne row per product, place and date. Turkish or English column names, "
                "`;` or `,` files, Excel: all fine.")
    c2.markdown("**2. Check the columns**  \nThe tool guesses which column is what. Fix anything it got wrong.")
    c3.markdown("**3. Run**  \nGet the forecast, its accuracy against simple methods, the drivers and "
                "the stock you need.")
    tmpl = HERE / "data_template.csv"
    if tmpl.exists():
        st.download_button("Download the data template", tmpl.read_bytes(), "data_template.csv")
    st.stop()

try:
    preview, columns_in_file, n_rows, guessed, freq_guess = inspect_file(data_path)
except Exception as e:
    st.error(f"Could not read this file: {e}")
    st.stop()

with st.sidebar.expander("Columns", expanded=source != "Try the demo data"):
    none = "—"
    opts = [none] + columns_in_file

    def pick(role, required=False):
        g = guessed.get(role)
        g = g[0] if isinstance(g, list) else g
        return st.selectbox(ROLE_LABELS[role] + (" *" if required else ""), opts if not required else columns_in_file,
                            index=(opts if not required else columns_in_file).index(g) if g in columns_in_file else 0,
                            key=f"col_{role}_{data_path}")

    col_map = {"date": pick("date", True), "demand": pick("demand", True)}
    for role in ("item", "location"):
        sel = st.multiselect(ROLE_LABELS[role], columns_in_file, default=[c for c in guessed.get(role, []) if c in columns_in_file],
                             key=f"col_{role}_{data_path}")
        if sel:
            col_map[role] = sel
    for role in ("promo", "price", "baseline_forecast"):
        v = pick(role)
        if v != none:
            col_map[role] = v

with st.sidebar.expander("Settings", expanded=True):
    freq = st.selectbox("Forecast per", list(FREQ_NAMES), index=list(FREQ_NAMES).index(freq_guess),
                        format_func=FREQ_NAMES.get)
    horizon = st.slider(f"{FREQ_NAMES[freq]}s ahead", 1, 13 if freq != "D" else 28, 4 if freq == "W" else (2 if freq == "M" else 14))
    country = COUNTRIES[st.selectbox("Holiday calendar", list(COUNTRIES), index=0)]
    events_txt = st.text_area("One-off events to ignore (optional)", height=70,
                              placeholder="2023-02-06 to 2023-03-05\n2024-07-15",
                              help="Periods that won't repeat (earthquake, strike, stock-out). Don't list recurring "
                                   "peaks like Bayram: the model should learn those.")
with st.sidebar.expander("Stock settings"):
    fill = st.slider("Target fill rate", 0.90, 0.995, 0.98, 0.005, format="%.3f")
    lead = st.slider(f"Lead time ({FREQ_NAMES[freq].lower()}s)", 1, 6, 1)

if col_map["date"] == col_map["demand"]:
    st.sidebar.error("Date and sales quantity must be different columns.")
    st.stop()

run_key = str((data_path, sorted((k, str(v)) for k, v in col_map.items()), freq, horizon, country, events_txt, plan_path, fill, lead))
go_btn = st.sidebar.button("Run forecast", type="primary", width="stretch")

# --------------------------------------------------------------------------- main
st.title("Demand Forecasting Studio")
st.markdown(f'<span class="hint">File: <b>{Path(data_path).name}</b> · {n_rows:,} rows · '
            f'{len(columns_in_file)} columns</span>', unsafe_allow_html=True)

if go_btn:
    try:
        st.session_state["result"] = run_model(data_path, col_map, freq, horizon, country, parse_events(events_txt),
                                               plan_path, fill, lead)
        st.session_state["run_key"] = run_key
    except Exception as e:
        st.error(f"The run stopped: {e}")
        st.stop()

if "result" not in st.session_state:
    st.info("Check the columns and settings on the left, then press **Run forecast**.")
    st.subheader("First rows of the file")
    st.dataframe(preview.head(15), width="stretch", hide_index=True)
    st.stop()

if st.session_state.get("run_key") != run_key:
    st.warning("You changed the file or settings. Press **Run forecast** to update the results.")

fc, res = st.session_state["result"]
unit = FREQ[fc.freq]["label"]
s = fc.scores
best, b, naive = fc.best, fc.scores.loc[fc.best], fc.scores.loc["Naive"]
has_current = "Your current forecast" in s.index

tabs = st.tabs(["Overview", "Forecast by product", "Accuracy", "What drives demand", "Stock impact", "Data check"])

# ---------------------------------------------------------------- 1. overview
with tabs[0]:
    c = st.columns(5)
    kpi(c[0], "Forecast error", f"{b['WMAPE % (series level)']:.1f}%", f"{best}, on {fc._tp} unseen {unit}s")
    kpi(c[1], "Less error than naive", f"{b['Error cut vs naive %']:.0f}%",
        f"naive = last known value: {naive['WMAPE % (series level)']:.1f}%", good=b["Error cut vs naive %"] > 0)
    if has_current:
        fva = s.loc["Your current forecast", "WMAPE % (series level)"] - b["WMAPE % (series level)"]
        kpi(c[2], "Better than current forecast", f"{fva:+.1f} pts", f"current: {s.loc['Your current forecast', 'WMAPE % (series level)']:.1f}% error", good=fva > 0)
    else:
        kpi(c[2], "Bias", f"{b['Bias %']:+.1f}%", "+ = forecasts too high, − = too low")
    ref = "Your current forecast" if has_current else "Naive"
    st_row = res["stock"]
    if best in st_row.index:
        d = st_row.loc[best, f"stock vs {ref} %"]
        kpi(c[3], "Stock needed", f"{d:+.0f}%", f"vs {ref.lower()}, same {100*fill:.0f}% fill rate", good=d < 0)
    rc = fc.range_check
    kpi(c[4], "Range reliability", f"{rc['actual coverage %']:.0f}%" if rc["actual coverage %"] is not None else "–",
        f"of actuals inside P10–P90 (target {rc['target coverage %']}%)")

    hist = fc.panel.groupby("period")["demand"].sum()
    tot = fc.test.groupby("period")[["demand"] + fc.methods].sum()
    fut = fc.future.groupby("period")["forecast"].sum()
    show = hist[hist.index >= tot.index.min() - fc._offset(3 * len(tot))]
    fig = go.Figure()
    fig.add_vrect(x0=tot.index.min(), x1=tot.index.max(), fillcolor="#f3f3f3", line_width=0, layer="below",
                  annotation_text="test period (unseen)", annotation_position="top left")
    fig.add_scatter(x=show.index, y=show.values, name="Actual", line=dict(color=INK, width=2.2))
    for m in fc.methods:
        style = {best: dict(color=BLUE, width=2.6), "Naive": dict(color=GREY, width=1.4, dash="dot"),
                 "Your current forecast": dict(color=ORANGE, width=1.8, dash="dash")}.get(m)
        if style:
            fig.add_scatter(x=tot.index, y=tot[m], name=f"{m} ({s.loc[m, 'WMAPE % (total)']:.1f}% error)", line=style)
    fig.add_scatter(x=[hist.index[-1]] + list(fut.index), y=[hist.iloc[-1]] + list(fut.values), name="Future forecast",
                    mode="lines+markers", line=dict(color=BLUE, width=2.6, dash="dot"),
                    marker=dict(size=[0] + [8] * len(fut), color="white", line=dict(color=BLUE, width=2.5)))
    st.plotly_chart(nice_layout(fig, f"Total demand: how the methods did on unseen {unit}s, and the next {fc.horizon}",
                                440, f"units per {unit}"), width="stretch")

    if "promo" in fc.panel and not fc.future_plan_path:
        st.info("No future promotion plan was uploaded, so the forecast assumes **no promotions** in the coming "
                f"{unit}s. Upload a plan (left) to include planned promotions and prices.")
    st.markdown(f"**In plain words:** on the last {fc._tp} {unit}s, which the model never saw during training, "
                f"**{best}** missed by **{b['WMAPE % (series level)']:.1f}%** per product and place, versus "
                f"{naive['WMAPE % (series level)']:.1f}% for simply repeating the last known value. "
                + (f"That's **{fva:.1f} points better than your current forecast**. " if has_current and fva > 0 else "")
                + f"Each forecast was made {fc.horizon} {unit}s ahead, like in real planning.")

# ---------------------------------------------------------------- 2. by product
with tabs[1]:
    series = fc.panel.groupby("series")["demand"].sum().sort_values(ascending=False).index.tolist()
    left, right = st.columns([2, 1])
    pick_s = left.selectbox(f"Product / place  ({len(series)}, largest first)", series)
    p = fc.panel[fc.panel["series"] == pick_s].set_index("period")["demand"]
    t = fc.test[fc.test["series"] == pick_s].set_index("period")
    f = fc.future[fc.future["series"] == pick_s].set_index("period")
    lo_c, hi_c = [c for c in fc.future.columns if c.startswith("P") and c[1:].isdigit()]
    p = p[p.index >= t.index.min() - fc._offset(3 * len(t))] if len(t) else p
    e = fc.wmape(t["demand"], t[best]) if len(t) else np.nan
    en = fc.wmape(t["demand"], t["Naive"]) if len(t) else np.nan
    with right:
        cc = st.columns(2)
        kpi(cc[0], "Error here", f"{e:.1f}%", best)
        kpi(cc[1], "Naive here", f"{en:.1f}%", "last known value")
    fig = go.Figure()
    for idx, lo, hi in [(t.index, t["P10"], t["P90"]), (f.index, f[lo_c], f[hi_c])]:
        fig.add_scatter(x=list(idx) + list(idx[::-1]), y=list(hi) + list(lo[::-1]), fill="toself", fillcolor=BAND, mode="lines",
                        line=dict(width=0), hoverinfo="skip", showlegend=idx is f.index, name="Likely range (P10–P90)")
    fig.add_scatter(x=p.index, y=p.values, name="Actual", line=dict(color=INK, width=2))
    fig.add_scatter(x=t.index, y=t[best], name=f"{best} (test)", line=dict(color=BLUE, width=2.2))
    if "Your current forecast" in t:
        fig.add_scatter(x=t.index, y=t["Your current forecast"], name="Current forecast", line=dict(color=ORANGE, dash="dash"))
    if "promo" in fc.panel:
        pr = fc.panel[(fc.panel["series"] == pick_s) & (fc.panel["promo"] > 0) & (fc.panel["period"] >= p.index.min())]
        fig.add_scatter(x=pr["period"], y=pr["demand"], mode="markers", name="Promotion",
                        marker=dict(symbol="triangle-up", size=10, color=ORANGE))
    fig.add_scatter(x=[fc.panel.loc[fc.panel["series"] == pick_s, "period"].max()] + list(f.index),
                    y=[fc.panel[fc.panel["series"] == pick_s]["demand"].iloc[-1]] + list(f["forecast"]), name="Future forecast", mode="lines+markers",
                    line=dict(color=BLUE, width=2.6, dash="dot"),
                    marker=dict(size=[0] + [8] * len(f), color="white", line=dict(color=BLUE, width=2.5)))
    st.plotly_chart(nice_layout(fig, pick_s, 420, f"units per {unit}"), width="stretch")

    st.subheader(f"Forecast for the next {fc.horizon} {unit}s")
    table = fc.future.copy()
    table["period"] = table["period"].dt.date
    table = table.drop(columns=["series"]).rename(columns={"period": unit.capitalize(), "forecast": "Forecast",
                                                          lo_c: f"Low ({lo_c})", hi_c: f"High ({hi_c})", "method": "Method"})
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.0f") for c in ["Forecast", f"Low ({lo_c})", f"High ({hi_c})"]})
    d1, d2 = st.columns(2)
    d1.download_button("Forecast (CSV)", fc.future.to_csv(index=False).encode("utf-8-sig"), "future_forecast.csv",
                       width="stretch")
    d2.download_button("All results (Excel)", to_excel(fc, res), "forecast_results.xlsx", width="stretch")

# ---------------------------------------------------------------- 3. accuracy
with tabs[2]:
    l, r = st.columns([3, 2])
    order = s.sort_values("WMAPE % (series level)", ascending=False)
    colors = [BLUE if m == best else (ORANGE if m == "Your current forecast" else "#dcdcdc") for m in order.index]
    fig = go.Figure(go.Bar(x=order["WMAPE % (series level)"], y=order.index, orientation="h", marker_color=colors,
                           text=[f"{v:.1f}%" for v in order["WMAPE % (series level)"]], textposition="outside"))
    fig = nice_layout(fig, "Forecast error by method (lower is better)", 360)
    fig.update_layout(xaxis=dict(title="WMAPE % (product × place level)", ticksuffix="%"), yaxis=dict(title="", tickformat=None),
                      hovermode="closest")
    l.plotly_chart(fig, width="stretch")
    with r:
        st.markdown("**How to read this**")
        st.markdown(f"- **WMAPE**: total absolute error divided by total sales. 10% means the forecasts missed "
                    f"by 10 units for every 100 sold.\n- **Bias**: + means forecasting too high, − too low.\n"
                    f"- All methods forecast **{fc.horizon} {unit}s ahead** on the same {fc._tp} {unit}s, which "
                    f"none of them saw.\n- The best method is picked automatically; your current forecast is "
                    f"only compared, never picked.")
    st.dataframe(s, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in s.columns})
    st.subheader("Accuracy by product class")
    st.caption("A = products making up the top 80% of volume, B = next 15%, C = last 5%.")
    st.dataframe(res["by_class"], width="stretch")

# ---------------------------------------------------------------- 4. drivers
with tabs[3]:
    l, r = st.columns(2)
    if fc.model is not None:
        imp = pd.Series(fc.model.booster_.feature_importance("gain"), index=fc.model.features_)
        imp = (100 * imp / imp.sum()).sort_values().tail(12)
        imp.index = [friendly(i, unit) for i in imp.index]
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BLUE,
                               text=[f"{v:.0f}%" for v in imp.values], textposition="outside"))
        fig = nice_layout(fig, "What the model relies on most", 420)
        fig.update_layout(xaxis=dict(title="% of total importance", ticksuffix="%"), yaxis=dict(tickformat=None), hovermode="closest")
        l.plotly_chart(fig, width="stretch")
    else:
        l.info("The machine-learning model was not used on this data, so there is no driver chart.")
    with r:
        if res["promo"] is not None:
            t_, after = res["promo"]
            t_ = t_.drop(index="none", errors="ignore")
            fig = go.Figure(go.Bar(x=t_.index.astype(str), y=t_["median_uplift"], marker_color=ORANGE,
                                   text=[f"{v:+.0f}%" for v in t_["median_uplift"]], textposition="outside"))
            fig = nice_layout(fig, f"Promotion uplift · {unit} after a promotion: {100*after:+.0f}%", 420)
            fig.update_layout(xaxis_title=f"promotion depth ({fc.cols.get('promo', 'promo')})", yaxis=dict(title="sales vs normal", ticksuffix="%", tickformat=None),
                              hovermode="closest")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No promotion column: promotion effects can't be measured.")
    l2, r2 = st.columns(2)
    with l2:
        if res["price"] is not None:
            ev, n, med = res["price"]
            fig = go.Figure(go.Bar(x=[f"{k:+d}" if k else "increase" for k in ev.index], y=ev.values,
                                   marker_color=[ORANGE if k == -1 else (BLUE if k >= 0 else GREY) for k in ev.index],
                                   text=[f"{v:+.0f}%" for v in ev.values], textposition="outside"))
            fig = nice_layout(fig, f"Around price increases ({n} seen, median +{100*med:.1f}%)", 380)
            fig.update_layout(xaxis_title=f"{unit}s relative to the increase", hovermode="closest",
                              yaxis=dict(title="sales vs normal", ticksuffix="%", tickformat=None))
            st.plotly_chart(fig, width="stretch")
            st.caption("Orange = the period just before: customers stocking up before prices rise.")
        else:
            st.info("No price column, or no price increases found.")
    with r2:
        h = res["holiday"]
        if h is not None and len(h):
            st.markdown(f"**Holidays** (sales vs normal, %). Normal {unit}-to-{unit} noise is about "
                        f"±{h.attrs.get('noise', 0):.0f}%, so smaller effects may be chance.")
            st.dataframe(h, width="stretch", column_config={c: st.column_config.NumberColumn(format="%+.1f")
                                                                     for c in h.columns if c != "times seen"})
        else:
            st.info("Pick a holiday calendar on the left to measure holiday effects.")

# ---------------------------------------------------------------- 5. stock
with tabs[4]:
    stock = res["stock"]
    ref = "Your current forecast" if "Your current forecast" in stock.index else "Naive"
    l, r = st.columns([3, 2])
    order = stock.sort_values("average stock")
    fig = go.Figure(go.Bar(x=order["average stock"], y=order.index, orientation="h",
                           marker_color=[BLUE if m == best else (ORANGE if m == ref and ref != "Naive" else "#dcdcdc") for m in order.index],
                           text=[f"{v:+.0f}%" if m != ref else "reference" for m, v in order[f"stock vs {ref} %"].items()],
                           textposition="outside"))
    fig = nice_layout(fig, f"Average stock needed for a {100*fill:.1f}% fill rate", 340)
    fig.update_layout(yaxis=dict(autorange="reversed", tickformat=None), xaxis=dict(title="units in stock", tickformat=",.0f"),
                      hovermode="closest")
    l.plotly_chart(fig, width="stretch")
    with r:
        st.markdown("**What this means**")
        if best in stock.index:
            d = stock.loc[best, f"stock vs {ref} %"]
            st.markdown(f"To serve **{100*fill:.1f}%** of demand from stock, planning with **{best}** needs "
                        f"**{abs(d):.0f}% {'less' if d < 0 else 'more'} stock** than planning with "
                        f"{ref.lower()}.")
        st.markdown(f"How it's measured: each method's forecasts for the test {unit}s are run through the same "
                    f"ordering rule (order up to forecast + safety stock, lead time {lead} {unit}). The safety "
                    f"stock is raised until the fill rate is reached, then the average stock is compared. "
                    f"Change the target and lead time under **Stock settings**, then run again.")
    st.dataframe(stock, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in stock.columns})

# ---------------------------------------------------------------- 6. data check
with tabs[5]:
    r_ = fc.report
    c = st.columns(4)
    kpi(c[0], "Product × place series", f"{r_['series']:,}")
    kpi(c[1], f"{unit.capitalize()}s of history", f"{r_['periods']:,}", f"{r_['first_period']} to {r_['last_period']}")
    kpi(c[2], "Rows in file", f"{r_['rows_in_file']:,}")
    kpi(c[3], "Gaps filled with 0", f"{r_['missing_periods_filled_with_0']:,}", f"{unit}s with no sales row")
    st.write("")
    labels = {"bad_dates_dropped": "Rows with unreadable dates (dropped)",
              "bad_quantities_dropped": "Rows with unreadable quantities (dropped)",
              "negative_quantities_set_to_0": "Negative quantities (returns) set to 0",
              "rows_combined_into_periods": f"Rows added together into {unit}s",
              "short_series_lt_2_seasons": "Series with less than 2 years of history",
              "intermittent_series_gt_50pct_zero": f"Series with no sales in over half of the {unit}s",
              "stopped_series_no_sales_last_season": "Series with no sales in the last year"}
    st.dataframe(pd.DataFrame({"Check": [labels[k] for k in labels if k in r_], "Result": [r_[k] for k in labels if k in r_]}),
                 width="stretch", hide_index=True)
    odd = r_.get("unusual_periods_check_for_events", [])
    if odd:
        st.markdown(f"**Unusual {unit}s** (total sales far from normal): " + ", ".join(odd))
        st.caption("If one of these was a one-off event (earthquake, strike, stock-out), add it under 'One-off events "
                   "to ignore' and run again. If it repeats every year (Bayram, New Year), leave it: the model should learn it.")
    st.markdown("**Column mapping used**")
    st.json({ROLE_LABELS.get(k, k): v for k, v in fc.cols.items()})
    with st.expander("Technical log"):
        st.code(res["log"] or "(empty)")
