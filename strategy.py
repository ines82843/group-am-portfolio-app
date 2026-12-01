"""
Shared calculation engine for the Group AM balanced-portfolio strategy.

The functions below reproduce the group notebook (sections 1-8) so that the
Streamlit app gives exactly the same numbers as the prospectus when the
default settings are used. Only one thing is added: `rebalance` lets the app
user choose a rebalancing frequency other than the notebook's "annual".
"""

import io
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------------------
# Default assumptions (identical to notebook section 1)
# ---------------------------------------------------------------------------
TICKERS = ["VTI", "BND", "USMV"]
PORTFOLIO_WEIGHTS = {"VTI": 0.50, "BND": 0.40, "USMV": 0.10}
BENCHMARK_WEIGHTS = {"VTI": 0.60, "BND": 0.40, "USMV": 0.00}
START_DATE = "2016-01-01"
END_DATE = "2025-12-31"
TRADING_DAYS = 252
TRANSACTION_COST = 0.001  # 10 bps on the amount traded
RISK_FREE_SERIES = "DGS3MO"  # FRED 3-month Treasury yield, % per year

# USMV launched in October 2011, so 2012 is the earliest full year available
EARLIEST_START = "2012-01-01"


# ---------------------------------------------------------------------------
# Data (notebook sections 2-3)
# ---------------------------------------------------------------------------
def load_prices(start_date, end_date, tickers=TICKERS):
    """Adjusted daily closes, keeping one pre-sample close for the first return."""
    start_date, end_date = pd.Timestamp(start_date), pd.Timestamp(end_date)
    download_start = start_date - pd.Timedelta(days=7)
    prices = None
    for attempt in range(3):  # Yahoo sometimes refuses a request: retry
        try:
            prices = yf.download(
                tickers,
                start=download_start,
                end=end_date + pd.Timedelta(days=1),
                interval="1d",
                auto_adjust=True,
                progress=False,
            )["Close"]
            if not prices.empty:
                break
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    if prices is None or prices.empty:
        raise RuntimeError("Yahoo Finance returned no prices")
    prices = prices[tickers].sort_index()
    starting_prices = prices.loc[prices.index < start_date].tail(1)
    backtest_prices = prices.loc[start_date:end_date]
    return pd.concat([starting_prices, backtest_prices])


def load_risk_free(start_date, end_date, series=RISK_FREE_SERIES):
    """FRED series read from FRED's public CSV endpoint (same data as
    pandas_datareader's 'fred' source, without the extra dependency)."""
    start_date, end_date = pd.Timestamp(start_date), pd.Timestamp(end_date)
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series}&cosd={(start_date - pd.Timedelta(days=7)).date()}"
        f"&coed={end_date.date()}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text), na_values=".")
    df.columns = ["Date", series]
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date")[series].astype(float)


def prepare_returns(prices, risk_free, start_date, end_date,
                    trading_days=TRADING_DAYS):
    """Daily ETF returns plus the previous trading day's daily risk-free rate."""
    asset_returns = prices.pct_change(fill_method=None)
    asset_returns = asset_returns.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]
    annual_rf_pct = risk_free.dropna().reindex(prices.index, method="ffill")
    daily_rf = annual_rf_pct.shift(1) / 100 / trading_days
    daily_rf = daily_rf.reindex(asset_returns.index)
    return asset_returns, daily_rf


# ---------------------------------------------------------------------------
# Backtest (notebook section 5, with a choice of rebalancing frequency)
# ---------------------------------------------------------------------------
def _period_key(date, rebalance):
    if rebalance == "annual":
        return date.year
    if rebalance == "quarterly":
        return (date.year, date.quarter)
    if rebalance == "monthly":
        return (date.year, date.month)
    if rebalance == "never":
        return 0
    raise ValueError(f"Unknown rebalancing frequency: {rebalance}")


def run_backtest(returns, target_weights, cost_rate, rebalance="annual"):
    """Start with $1 at target weights; let holdings drift; on the first
    trading day of each new period, rebalance to target and pay cost_rate
    on the absolute amount traded (same algorithm as the notebook)."""
    target_weights = pd.Series(target_weights).reindex(returns.columns).fillna(0.0)
    holdings = target_weights.astype(float).copy()
    previous_key = _period_key(returns.index[0], rebalance)
    records = []

    for date, daily_returns in returns.iterrows():
        opening_value = holdings.sum()
        trading_cost = 0.0
        key = _period_key(date, rebalance)
        if key != previous_key:
            # Solve for the value left to invest after paying trading costs
            investable_value = opening_value
            for _ in range(20):
                target_holdings = target_weights * investable_value
                amount_traded = (target_holdings - holdings).abs().sum()
                investable_value = opening_value - cost_rate * amount_traded
            holdings = target_weights * investable_value
            trading_cost = opening_value - investable_value

        holdings = holdings * (1 + daily_returns)
        closing_value = holdings.sum()
        records.append({
            "Date": date,
            "Return": closing_value / opening_value - 1,
            "Value": closing_value,
            "Trading_Cost": trading_cost,
        })
        previous_key = key

    return pd.DataFrame(records).set_index("Date")


# ---------------------------------------------------------------------------
# Performance measures (notebook sections 6 and 7.3)
# ---------------------------------------------------------------------------
def performance_metrics(returns, benchmark, risk_free_daily, periods=TRADING_DAYS):
    excess = returns - risk_free_daily
    benchmark_excess = benchmark - risk_free_daily
    active = returns - benchmark

    beta = excess.cov(benchmark_excess) / benchmark_excess.var()
    daily_alpha = excess.mean() - beta * benchmark_excess.mean()
    tracking_error = active.std() * np.sqrt(periods)
    information_ratio = np.nan
    if tracking_error > 1e-12:
        information_ratio = active.mean() * periods / tracking_error

    return pd.Series({
        "Annualized average return": returns.mean() * periods,
        "Annualized volatility": returns.std() * np.sqrt(periods),
        "Sharpe ratio": excess.mean() / excess.std() * np.sqrt(periods),
        "Alpha (annualized)": daily_alpha * periods,
        "Beta": beta,
        "Tracking error (annualized)": tracking_error,
        "Information ratio": information_ratio,
    })


def cumulative_series(portfolio_bt, benchmark_bt, initial_date):
    """Growth of $1, with both series starting at 1 on the pre-sample date."""
    cumulative = pd.DataFrame({
        "Portfolio": portfolio_bt["Value"],
        "Benchmark": benchmark_bt["Value"],
    })
    start = pd.DataFrame({"Portfolio": [1.0], "Benchmark": [1.0]},
                         index=[initial_date])
    return pd.concat([start, cumulative]).sort_index()


def drawdowns(cumulative):
    return cumulative / cumulative.cummax() - 1


# ---------------------------------------------------------------------------
# One-call helper used by the app
# ---------------------------------------------------------------------------
def tilt_weights(usmv_weight):
    """Move `usmv_weight` from VTI into USMV, keeping 60% equity / 40% bonds."""
    return {"VTI": 0.60 - usmv_weight, "BND": 0.40, "USMV": usmv_weight}


def run_strategy(asset_returns, daily_rf, initial_date,
                 portfolio_weights=PORTFOLIO_WEIGHTS,
                 benchmark_weights=BENCHMARK_WEIGHTS,
                 cost_rate=TRANSACTION_COST, rebalance="annual",
                 periods=TRADING_DAYS):
    portfolio_bt = run_backtest(asset_returns, portfolio_weights, cost_rate, rebalance)
    benchmark_bt = run_backtest(asset_returns, benchmark_weights, cost_rate, rebalance)

    results = pd.DataFrame({
        "Portfolio": portfolio_bt["Return"],
        "Benchmark": benchmark_bt["Return"],
        "Risk_Free_Daily": daily_rf,
    })
    summary = pd.DataFrame({
        name: performance_metrics(results[name], results["Benchmark"],
                                  results["Risk_Free_Daily"], periods)
        for name in ["Portfolio", "Benchmark"]
    })
    cumulative = cumulative_series(portfolio_bt, benchmark_bt, initial_date)
    dd = drawdowns(cumulative)
    summary.loc["Maximum drawdown"] = dd.min()
    summary.loc["Final value of $1"] = cumulative.iloc[-1]
    summary.loc["Total trading costs (per $1)"] = [
        portfolio_bt["Trading_Cost"].sum(), benchmark_bt["Trading_Cost"].sum()
    ]
    summary = summary.rename(index=METRIC_LABELS)
    return {"summary": summary, "cumulative": cumulative, "drawdowns": dd,
            "results": results,
            "attribution": return_attribution(results, summary)}


# ---------------------------------------------------------------------------
# Helpers added for the app (do not change the calculations above)
# ---------------------------------------------------------------------------
def load_data(start_date=START_DATE, end_date=END_DATE):
    """Prices + risk-free rate -> (asset_returns, daily_rf, initial_date)."""
    prices = load_prices(start_date, end_date)
    risk_free = load_risk_free(start_date, end_date)
    asset_returns, daily_rf = prepare_returns(prices, risk_free, start_date, end_date)
    return asset_returns, daily_rf, prices.index[0]


def demo_data(start_date=START_DATE, end_date=END_DATE, seed=0):
    """Synthetic returns with the same shape as load_data(), for offline
    testing only. The numbers mean nothing."""
    dates = pd.bdate_range(start_date, end_date)
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.011, len(dates))
    returns = pd.DataFrame({
        "VTI": market + rng.normal(0, 0.002, len(dates)),
        "BND": rng.normal(0.0001, 0.003, len(dates)) - 0.05 * market,
        "USMV": 0.75 * market + rng.normal(0.0001, 0.004, len(dates)),
    }, index=dates)
    daily_rf = pd.Series(0.02 / TRADING_DAYS, index=dates, name="DGS3MO")
    return returns, daily_rf, dates[0] - pd.offsets.BDay(1)


# Row labels in the order and spelling of Table 2 in the prospectus
METRIC_LABELS = {
    "Annualized average return": "Annualised average return",
    "Annualized volatility": "Annualised volatility",
    "Sharpe ratio": "Sharpe ratio",
    "Alpha (annualized)": "Alpha (annualised)",
    "Beta": "Beta",
    "Tracking error (annualized)": "Tracking error (annualised)",
    "Information ratio": "Information ratio",
    "Maximum drawdown": "Maximum drawdown",
    "Final value of $1": "Final value of USD 1",
    "Total trading costs (per $1)": "Total trading costs (per USD 1)",
}
PERCENT_ROWS = ["Annualised average return", "Annualised volatility",
                "Alpha (annualised)", "Tracking error (annualised)",
                "Maximum drawdown", "Total trading costs (per USD 1)"]

# Table 2 of the prospectus (portfolio, benchmark), as printed
PROSPECTUS_RESULTS = {
    "Annualised average return": (0.0933, 0.0973),
    "Annualised volatility": (0.1082, 0.1130),
    "Sharpe ratio": (0.6552, 0.6625),
    "Alpha (annualised)": (-0.0006, 0.0),
    "Beta": (0.9557, 1.0000),
    "Tracking error (annualised)": (0.0085, 0.0),
    "Information ratio": (-0.4671, None),
    "Maximum drawdown": (-0.2163, -0.2182),
    "Final value of USD 1": (2.3928, 2.4761),
}


def matches_prospectus(summary):
    """True when every Table 2 number is reproduced to the printed decimals."""
    for row, expected in PROSPECTUS_RESULTS.items():
        decimals = 4
        for value, target in zip(summary.loc[row], expected):
            if target is None:
                if not pd.isna(value):
                    return False
            elif pd.isna(value) or round(value - target, decimals) != 0:
                return False
    return True


def return_attribution(results, summary):
    """Split the annual return gap into a beta effect and alpha:
    active return = alpha + (beta - 1) x benchmark excess return (exact for
    the arithmetic averages used in the prospectus)."""
    bench_excess = (results["Benchmark"] - results["Risk_Free_Daily"]).mean() * TRADING_DAYS
    active = (results["Portfolio"] - results["Benchmark"]).mean() * TRADING_DAYS
    beta = summary.loc["Beta", "Portfolio"]
    return {
        "active": active,
        "beta_effect": (beta - 1) * bench_excess,
        "alpha": summary.loc["Alpha (annualised)", "Portfolio"],
        "benchmark_excess": bench_excess,
    }


def tilt_sweep(asset_returns, daily_rf, initial_date,
               tilts=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
               cost_rate=TRANSACTION_COST, rebalance="annual"):
    """Portfolio metrics for several USMV tilts (the benchmark stays 60/40)."""
    benchmark_bt = run_backtest(asset_returns, BENCHMARK_WEIGHTS, cost_rate, rebalance)
    rows = {}
    for tilt in tilts:
        portfolio_bt = run_backtest(asset_returns, tilt_weights(tilt), cost_rate, rebalance)
        metrics = performance_metrics(portfolio_bt["Return"], benchmark_bt["Return"],
                                      daily_rf)
        value = pd.concat([pd.Series([1.0]), portfolio_bt["Value"]])
        metrics["Maximum drawdown"] = (value / value.cummax() - 1).min()
        rows[round(tilt, 4)] = metrics.rename(METRIC_LABELS)
    out = pd.DataFrame(rows).T
    out.index.name = "USMV tilt"
    return out
