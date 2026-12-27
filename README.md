# Demand Forecasting Studio

Upload a sales file and get a forecast, a fair test of how accurate it is, and the stock it would save.

![Forecast on the demo data](screenshots/forecast.png)

## Results on real data

Forecasts four weeks ahead, tested on periods the model never saw. The comparison is a naive forecast that repeats the last known value. Error is WMAPE: total absolute error divided by total sales.

| Data | Windows won | Error, LightGBM against naive |
|---|---|---|
| Türkiye: weekly card spending, 18 sectors, inflation-adjusted, 2014 to 2026 | 5 of 5 | 13% to 29% less error |
| Ecuador: weekly sales, 8 consumer goods families in 54 stores | 2 of 3 | 32% and 14% less; 4% more in the window with the April 2016 earthquake |

The app shows every window on its **Evidence on real data** page.

## What it does

- Reads CSV or Excel with Turkish or English column names, dates and decimals
- Tests LightGBM and simple methods on unseen weeks, then picks the best one
- Compares with your current forecast if the file has one
- Gives a likely range (P10 to P90) for each forecast and checks how often it was right
- Measures the effect of promotions, price rises and holidays
- Simulates how much stock each method needs for the same fill rate

## Run it

```bash
git clone https://github.com/berkanhosgul/demand-forecasting-studio
cd demand-forecasting-studio
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest tests`

The demo opens with made-up sales of 12 products in 3 regions.

## Data

Raw data is not in this repository. `evidence/reproduce.py` rebuilds the results from your own downloads:

- TCMB EVDS (evds3.tcmb.gov.tr): weekly debit and credit card spending by sector, and the consumer price index
- Kaggle, *Store Sales - Time Series Forecasting* (Corporación Favorita)

## Limits

- Card spending measures money, not units sold, so it only shows that the method works on Turkish demand patterns.
- A shock that has never happened before cannot be forecast. The 2016 window shows this.
- Stock savings on the demo data are not a promise for a real company.

## How it was built

I chose the problems, the data and the tests. The code was written together with Claude (Anthropic) and checked with the automated tests in `tests/`.

Aziz Berkan Hoşgül, Industrial Engineering, Izmir University of Economics. [github.com/berkanhosgul](https://github.com/berkanhosgul)
