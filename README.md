# Demand Forecasting Studio

[![tests](https://github.com/berkanhosgul/demand-forecasting-studio/actions/workflows/tests.yml/badge.svg)](https://github.com/berkanhosgul/demand-forecasting-studio/actions/workflows/tests.yml)

Upload a sales file and get a forecast, a fair test of how accurate it is, and the stock it would save.

![Weekly card spending on health and cosmetics in Türkiye: actual, model and the best simple method](screenshots/turkey.png)

*Weekly card spending on health and cosmetics in Türkiye, inflation-adjusted. Every point was forecast four weeks earlier.*

## Results on real data

All forecasts are made four weeks ahead, for weeks the model never saw. Error is WMAPE: total absolute error divided by total sales. Bias shows whether a method forecasts too much (+) or too little (-).

![Forecast error of the model and five simple methods](screenshots/benchmark.png)

| Method | Türkiye, error | Bias | Ecuador, error | Bias |
|---|---|---|---|---|
| **LightGBM, one model for all series** | **6.9%** | +0.5% | **10.4%** | -0.6% |
| Last year adjusted for growth | 7.7% | +0.9% | 16.9% | +2.6% |
| Smoothing with half trend (Theta) | 8.2% | -0.1% | 12.8% | -0.4% |
| Four-week average | 8.6% | -0.5% | 13.1% | -0.7% |
| Last value (naive) | 8.8% | -0.3% | 13.3% | -0.5% |
| Same week last year | 14.4% | -8.8% | 16.9% | -9.4% |

Türkiye: weekly card spending in 18 sectors, inflation-adjusted, 128 test weeks. Ecuador: 8 consumer goods families in 54 stores, 77 test weeks.

- Against the **best** simple method the error is **11% lower in Türkiye** (90% range 3% to 18%) and **19% lower in Ecuador** (11% to 28%).
- The model wins in 13 of 18 Turkish sectors. Last year adjusted for growth is better for education, hotels, travel, airlines and restaurants, where the calendar decides.
- Averaging the model with Theta did not help.
- Against the last value alone, the model wins all five Turkish half years and two of three in Ecuador. It loses by 4% in the half year of the April 2016 earthquake.

**What is it worth?** In [inventory-network-optimizer](https://github.com/berkanhosgul/inventory-network-optimizer) the same forecasts steer the stock of 384 store and family pairs for a year. With 22% less error than the last value, the model needs 11% to 18% less stock for the same service.

## What it does

![The app with its demo data](screenshots/forecast.png)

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

Raw data is not in this repository. `evidence/reproduce.py` and `evidence/benchmark.py` rebuild the results from your own downloads:

- TCMB EVDS (evds3.tcmb.gov.tr): weekly debit and credit card spending by sector, and the consumer price index
- Kaggle, *Store Sales - Time Series Forecasting* (Corporación Favorita)

## Limits

- Card spending measures money, not units sold, so it only shows that the method works on Turkish demand patterns.
- Holidays and planned promotions are used as if they were known four weeks ahead.
- A shock that has never happened before cannot be forecast. The 2016 window shows this.
- Stock savings on the demo data are not a promise for a real company.

## How it was built

I chose the problems, the data and the tests. The code was written together with Claude (Anthropic) and checked with the automated tests in `tests/`, which GitHub runs after every change.

Part of a set of four planning projects: [forecast](https://github.com/berkanhosgul/demand-forecasting-studio), [stock](https://github.com/berkanhosgul/inventory-network-optimizer), [supply risk](https://github.com/berkanhosgul/supply-chain-resilience) and a [planning agent](https://github.com/berkanhosgul/agentic-fmcg).

Aziz Berkan Hoşgül, Industrial Engineering, Izmir University of Economics. [github.com/berkanhosgul](https://github.com/berkanhosgul)
