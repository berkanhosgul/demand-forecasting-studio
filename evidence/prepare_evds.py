"""
prepare_evds.py: turn two EVDS (TCMB) Excel downloads into a weekly, inflation-adjusted dataset.

Inputs (download from evds3.tcmb.gov.tr, no account needed):
  1. "Banka Kartı ve Kredi Kartı Harcama Tutarı (Akım)", weekly, all sectors (TP.KKHARTUT.*)
  2. "Tüketici Fiyat Endeksi (Genel) (2003=100)", monthly (TP.GENENDEKS.T1)

Output: one row per week x sector with nominal spending, CPI and real spending
(million TL at the latest week's prices). Source must be cited: TCMB EVDS.
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

NOT_CONSUMER = ["TOPLAM (*)", "Kamu/Vergi Ödemeleri", "Bireysel Emeklilik", "Sigorta", "Müteahhit İşleri", "Diğer",
                "Bilgi için: İnternet Üzerinden Yapılan Alışverişler", "Bilgi için: Mektupla/Telefonla Yapılan Alışverişler",
                "Kumarhane /İçkili Yerler", "Kulüp / Dernek /Sosyal Hizmetler", "Doğrudan Pazarlama"]

# one-off events in Turkish consumer data (not repeating every year)
TURKEY_EVENTS = [["2020-03-16", "2020-06-07"],   # COVID-19 first lockdown period
                 ["2021-04-29", "2021-05-23"],   # full lockdown (tam kapanma)
                 ["2023-02-06", "2023-03-05"]]   # Kahramanmaraş earthquakes


def load(card_xlsx, cpi_xlsx, keep_all_sectors=False):
    raw = pd.read_excel(card_xlsx, header=None)
    names = {}
    for r in raw.itertuples(index=False):           # series descriptions at the bottom of the sheet
        if str(r[0]).startswith("TP.KKHARTUT") and str(r[1]).endswith("-Düzey"):
            names.setdefault(r[0].replace(".", "_"), str(r[1]).replace("-Düzey", ""))
    d = raw.iloc[1:][raw.iloc[1:, 0].astype(str).str.match(r"\d{2}-\d{2}-\d{4}")].copy()
    d.columns = raw.iloc[0]
    d["date"] = pd.to_datetime(d["Tarih"], format="%d-%m-%Y")
    long = d.drop(columns="Tarih").melt(id_vars="date", var_name="code", value_name="nominal")
    long["sector"] = long["code"].map(names)
    long["nominal"] = pd.to_numeric(long["nominal"], errors="coerce")
    if not keep_all_sectors:
        long = long[~long["sector"].isin(NOT_CONSUMER)]

    # monthly CPI -> daily, log-linear between mid-months (no artificial jumps at month boundaries)
    c = pd.read_excel(cpi_xlsx, header=None).iloc[1:, :2]
    c = c[c[0].astype(str).str.match(r"\d{4}-\d{2}$")]
    c.columns = ["m", "cpi"]
    c["cpi"] = c["cpi"].astype(float)
    c["mid"] = pd.to_datetime(c["m"] + "-15")
    s = np.log(c.set_index("mid")["cpi"])
    days = pd.date_range(min(s.index.min(), long["date"].min()), long["date"].max() + pd.Timedelta(days=7), freq="D")
    s = s.reindex(s.index.union(days)).interpolate("time", limit_direction="both")
    last, prev = c["mid"].iloc[-1], c["mid"].iloc[-4]   # after the last CPI month: continue the 3-month trend
    slope = (s[last] - s[prev]) / (last - prev).days
    ext = s.index > last
    s[ext] = s[last] + slope * (s.index[ext] - last).days
    cpi = np.exp(s)
    long["cpi"] = long["date"].map(cpi)
    long["real_spending"] = long["nominal"] / long["cpi"] * cpi[long["date"].max()] / 1000
    return long.dropna(subset=["real_spending"])[["date", "sector", "nominal", "cpi", "real_spending"]].reset_index(drop=True)
