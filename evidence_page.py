"""Results on real data (evidence/results.json, produced by evidence/reproduce.py)."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import AMBER, GREY, INK, kpi, nice_layout


def _windows(rows, title):
    x = [f"{r['window'][:7]} to {r['window'][14:21]}" for r in rows]
    fig = go.Figure()
    fig.add_bar(x=x, y=[r["naive"] for r in rows], name="Naive (last known value)", marker_color=GREY, text=[f"{r['naive']:.1f}" for r in rows], textposition="outside")
    fig.add_bar(x=x, y=[r["lgbm"] for r in rows], name="LightGBM", marker_color=AMBER, text=[f"{r['lgbm']:.1f}" for r in rows], textposition="outside")
    fig = nice_layout(fig, title, 380)
    fig.update_layout(yaxis=dict(title="", ticksuffix="%", range=[0, 1.2 * max(r["naive"] for r in rows)]), hovermode="closest")
    return fig


def render():
    r = json.loads((Path(__file__).parent / "evidence/results.json").read_text())
    st.title("Results on real data")
    st.markdown("Each window is about six months the model never saw. Every forecast is made four weeks ahead. Lower error is better.")
    tr, fv = r["turkey"], r["favorita"]
    c = st.columns(3)
    kpi(c[0], "Türkiye card spending", f"{sum(x['lgbm'] < x['naive'] for x in tr)} of {len(tr)} windows won", f"{min(x['cut'] for x in tr):.0f}% to {max(x['cut'] for x in tr):.0f}% less error than naive", True)
    kpi(c[1], "Store sales, Ecuador", f"{sum(x['lgbm'] < x['naive'] for x in fv)} of {len(fv)} windows won", "lost the 2016 earthquake window by 4%")
    kpi(c[2], "Error measure", "WMAPE", "total absolute error divided by total sales")
    st.plotly_chart(_windows(tr, "Türkiye: weekly card spending in 18 sectors, inflation-adjusted"), width="stretch")
    s = r["turkey_series"]
    fig = go.Figure()
    fig.add_scatter(x=s["period"], y=s["demand"], name="Actual", line=dict(color=INK, width=2.4))
    fig.add_scatter(x=s["period"], y=s["LightGBM"], name="LightGBM, 4 weeks ahead", line=dict(color=AMBER, width=2.4))
    fig.add_scatter(x=s["period"], y=s["Naive"], name="Naive", line=dict(color=GREY, dash="dot"))
    fig = nice_layout(fig, "Latest window, all sectors together (TL million, latest prices)", 380)
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(_windows(fv, "Ecuador: 8 consumer goods families in 54 stores"), width="stretch")
    b = json.loads((Path(__file__).parent / "evidence/benchmark.json").read_text())
    st.markdown("### Against stronger simple methods")
    st.markdown("Repeating the last value is easy to beat. This table compares the model with methods a planner can build in a spreadsheet, on the same weeks. Bias shows whether a method forecasts too much (+) or too little (-).")
    for col, key, name in zip(st.columns(2), ("turkey", "ecuador"), ("Türkiye, card spending", "Ecuador, store sales")):
        d = pd.DataFrame(b[key]["methods"]).T.sort_values("error")
        g = b[key]["against_best_simple"]
        col.markdown(f"**{name}**, {b[key]['weeks']} weeks. {g[0]:.0f}% less error than the best simple method (90% range {g[1]:.0f}% to {g[2]:.0f}%).")
        col.dataframe(d.rename(columns={"error": "Error (WMAPE)", "bias": "Bias"}), width="stretch", column_config={"Error (WMAPE)": st.column_config.NumberColumn(format="%.1f%%"), "Bias": st.column_config.NumberColumn(format="%+.1f%%")})
    lost = sorted(k for k, v in b["turkey"]["by_group"].items() if v["LightGBM"]["error"] >= v[b["turkey"]["best_simple"]]["error"])
    st.markdown(f"The model is better in {b['turkey']['groups_better_than_best_simple']} of {len(b['turkey']['by_group'])} Turkish sectors. The simple method wins in: {', '.join(lost)}. These sectors follow the calendar closely.")
    st.caption("Sources: TCMB EVDS (weekly debit and credit card spending; consumer price index). Kaggle, Store Sales - Time Series Forecasting "
               "(Corporación Favorita). Raw data is not in the repository; evidence/reproduce.py rebuilds these numbers from your own download.")
