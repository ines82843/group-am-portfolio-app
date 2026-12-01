# Balanced 60/40 Portfolio with a Minimum-Volatility Tilt (Group AM)

Streamlit app for the 2270 Financial Modeling group assignment.
It backtests a 50% VTI / 40% BND / 10% USMV portfolio against a 60/40 VTI/BND
benchmark (daily data, 2016–2025, annual rebalancing, 10 bps costs) and lets
the user change the key assumptions:

- size of the USMV tilt (0–30%, taken from VTI, so the 60/40 equity/bond split is kept)
- transaction cost (bps of the amount traded)
- rebalancing frequency (annual, quarterly, monthly, never)
- start and end dates (2012–2025; USMV launched in late 2011)

With the default settings the app reproduces Table 2 of the prospectus and the
notebook, and shows a green tick when it does.

The app has three tabs:

- **Results**: key figures, growth of USD 1 (Figure 1), performance table (Table 2), drawdowns (Figure 2).
- **Why a 10% tilt?**: how much of the return gap comes from the lower beta vs alpha,
  and the metrics for tilts from 0% to 30%.
- **Strategy & method**: target allocation (Table 1), backtest assumptions, risks and conclusion.

**Live app:** https://group-am-portfolio-app.streamlit.app/

## Files

| File | Purpose |
|---|---|
| `strategy.py` | Data download, backtest and performance measures. Same code as the notebook. |
| `app.py` | Streamlit interface only (sliders, charts, table). |
| `requirements.txt` | Python packages needed. |
| `tests/test_strategy.py` | Checks of the calculations (`pytest`). |

## Data

- ETF prices: Yahoo Finance adjusted closes via `yfinance`.
- Risk-free rate: FRED series DGS3MO (3-month Treasury yield), previous trading day, divided by 100 × 252.

No data files are stored in the repository; everything is downloaded on start and cached for 24 hours.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

## Tests

```bash
pip install pytest
pytest                 # offline checks on synthetic data
RUN_ONLINE=1 pytest    # also checks that the defaults reproduce Table 2
```

## Deploy

1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repository, branch `main`, main file `app.py`, then **Deploy**.

## Disclaimer

Historical backtest for an academic assignment, not investment advice.
