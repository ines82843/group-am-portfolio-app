"""
Streamlit app - Balanced 60/40 portfolio with a minimum-volatility equity tilt.
Group AM, 2270 Financial Modeling.

All calculations live in strategy.py (same code as the group notebook);
this file only handles inputs, layout and formatting.

Run locally:  streamlit run app.py
"""

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategy as s

st.set_page_config(page_title="Group AM - 60/40 + Min-Vol Tilt", layout="wide")

NAVY, GREY, TEAL, ORANGE = "#1f3b73", "#8a8a8a", "#2a9d8f", "#e76f51"
DEFAULTS = {"usmv_pct": 10, "cost_bps": 10, "rebalance": "annual",
            "start": dt.date(2016, 1, 1), "end": dt.date(2025, 12, 31)}
GITHUB_URL = "https://github.com/<your-account>/group-am-portfolio-app"  # TODO


# ---------------------------------------------------------------------------
# Data and calculations, cached so moving a slider stays fast
# ---------------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices and rates...")
def get_data(start, end):
    return s.load_data(start, end)


@st.cache_data(show_spinner="Running the backtest...")
def get_results(start, end, usmv, cost, rebalance):
    returns, rf, initial_date = get_data(start, end)
    return s.run_strategy(returns, rf, initial_date,
                          portfolio_weights=s.tilt_weights(usmv),
                          cost_rate=cost, rebalance=rebalance)


@st.cache_data(show_spinner="Testing tilts from 0% to 30%...")
def get_sweep(start, end, cost, rebalance):
    returns, rf, initial_date = get_data(start, end)
    return s.tilt_sweep(returns, rf, initial_date, cost_rate=cost, rebalance=rebalance)


def fmt(row, value):
    if pd.isna(value):
        return "N/A"
    if abs(value) < 1e-10:
        value = 0.0  # avoid "-0.00%"
    return f"{value:.2%}" if row in s.PERCENT_ROWS else f"{value:.4f}"


# ---------------------------------------------------------------------------
# Sidebar: the assumptions the user can change
# ---------------------------------------------------------------------------
def reset():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

st.sidebar.header("Assumptions")
st.sidebar.slider(
    "USMV tilt (% of portfolio, taken from VTI)", 0, 30, step=1, key="usmv_pct",
    help="Share of the portfolio moved from VTI to USMV. Equities stay at 60% "
         "and bonds at 40%. 0% is the benchmark itself; the prospectus uses 10%.")
st.sidebar.slider(
    "Transaction cost (bps of amount traded)", 0, 50, step=1, key="cost_bps",
    help="Charged on the absolute value traded at each rebalance, for both "
         "portfolios. The prospectus uses 10 bps.")
st.sidebar.selectbox(
    "Rebalancing frequency", ["annual", "quarterly", "monthly", "never"],
    key="rebalance", format_func=str.capitalize,
    help="Back to target weights on the first trading day of each period. "
         "The prospectus uses annual.")
st.sidebar.date_input(
    "Start date", key="start",
    min_value=dt.date.fromisoformat(s.EARLIEST_START), max_value=dt.date(2025, 1, 1),
    help="USMV launched in October 2011, so 2012 is the earliest full year.")
st.sidebar.date_input(
    "End date", key="end", min_value=dt.date(2013, 1, 1), max_value=dt.date(2025, 12, 31))
st.sidebar.button("Reset to prospectus settings", on_click=reset, width="stretch")

usmv_pct = st.session_state.usmv_pct
cost_bps = st.session_state.cost_bps
rebalance = st.session_state.rebalance
start, end = st.session_state.start, st.session_state.end

if end <= start:
    st.error("The end date must be after the start date.")
    st.stop()
if (end - start).days < 365:
    st.warning("The sample is shorter than one year, so annualised figures are unreliable.")

is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())

# ---------------------------------------------------------------------------
# Run the backtest
# ---------------------------------------------------------------------------
try:
    out = get_results(str(start), str(end), usmv_pct / 100, cost_bps / 10_000, rebalance)
except Exception as exc:  # network or API problem
    st.error(f"Could not download the data ({exc}). Please refresh in a minute.")
    st.stop()

weights = s.tilt_weights(usmv_pct / 100)
summary, cumulative, dd = out["summary"], out["cumulative"], out["drawdowns"]
attr = out["attribution"]
p, b = summary["Portfolio"], summary["Benchmark"]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Balanced 60/40 Portfolio with a Minimum-Volatility Equity Tilt")
st.caption(
    f"Portfolio: VTI {weights['VTI']:.0%} · BND {weights['BND']:.0%} · "
    f"USMV {weights['USMV']:.0%}   vs   Benchmark: VTI 60% · BND 40%.  "
    f"Daily data, {start:%d %b %Y} – {end:%d %b %Y}, {rebalance} rebalancing, "
    f"{cost_bps} bps costs on both portfolios.")

if is_default and s.matches_prospectus(summary):
    st.success("✓ Prospectus settings: these results reproduce Table 2 of the "
               "prospectus and the group notebook.")
elif is_default:
    st.warning("Prospectus settings, but the numbers differ slightly from Table 2 "
               "(the data provider may have revised past prices).")
else:
    st.info("You changed an assumption. Use **Reset to prospectus settings** in the "
            "sidebar to see the prospectus results again.")

tab_results, tab_tilt, tab_method = st.tabs(
    ["Results", "Why a 10% tilt?", "Strategy & method"])

# ---------------------------------------------------------------------------
# Tab 1 - Results (prospectus section 6)
# ---------------------------------------------------------------------------
with tab_results:
    gap = p["Annualised average return"] - b["Annualised average return"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annualised return", f"{p['Annualised average return']:.2%}",
              f"{gap * 100:+.2f} pp vs benchmark")
    c2.metric("Volatility", f"{p['Annualised volatility']:.2%}",
              f"{(p['Annualised volatility'] - b['Annualised volatility']) * 100:+.2f} pp",
              delta_color="inverse")
    c3.metric("Tracking error", f"{p['Tracking error (annualised)']:.2%}")
    c4.metric("Information ratio", fmt("Information ratio", p["Information ratio"]))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cumulative.index, y=cumulative["Portfolio"],
                             name="Portfolio (with USMV tilt)",
                             line=dict(color=NAVY, width=2)))
    fig.add_trace(go.Scatter(x=cumulative.index, y=cumulative["Benchmark"],
                             name="60/40 benchmark",
                             line=dict(color=GREY, width=2, dash="dash")))
    fig.update_layout(title="Figure 1. Growth of USD 1 invested",
                      yaxis_title="Value (USD)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Table 2. Performance measures")
        table = pd.DataFrame(
            {col: [fmt(row, summary.loc[row, col]) for row in summary.index]
             for col in ["Portfolio", "Benchmark"]}, index=summary.index)
        table.columns = ["Portfolio", "60/40 benchmark"]
        st.dataframe(table, width="stretch")
        st.caption("Returns and alpha are arithmetic annualisations (mean daily × 252). "
                   "Volatility and tracking error × √252. Beta is not annualised. "
                   "Benchmark information ratio is undefined (zero tracking error).")
    with right:
        st.subheader("Figure 2. Drawdown from previous peak")
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd["Portfolio"] * 100, name="Portfolio",
                                    line=dict(color=NAVY, width=1.5)))
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd["Benchmark"] * 100,
                                    name="60/40 benchmark",
                                    line=dict(color=GREY, width=1.5, dash="dash")))
        fig_dd.update_layout(yaxis_title="Drawdown (%)", hovermode="x unified",
                             legend=dict(orientation="h", y=-0.2),
                             margin=dict(t=10, b=10), height=400)
        st.plotly_chart(fig_dd, width="stretch")

    with st.expander("How to read these results"):
        st.markdown("""
- **Annualised return and volatility**: average yearly return and how much it fluctuates.
- **Sharpe ratio**: return above the risk-free rate per unit of risk. Higher is better.
- **Beta**: below 1 means the portfolio moves a little less than the 60/40 benchmark.
- **Alpha**: return left after adjusting for that lower exposure (beta).
- **Tracking error**: how far the portfolio strays from the benchmark each year. A wealth manager wants it small.
- **Information ratio**: extra return per unit of tracking error. Positive means the tilt added value for the active risk it took.
- **Maximum drawdown**: the largest fall from a previous peak.
""")

# ---------------------------------------------------------------------------
# Tab 2 - Why a 10% tilt? (prospectus sections 4 and 6)
# ---------------------------------------------------------------------------
with tab_tilt:
    st.subheader("Where the return gap comes from")
    st.markdown(
        f"The portfolio returned **{gap * 100:+.2f} pp** a year versus the benchmark. "
        f"Its lower beta ({p['Beta']:.2f}) accounts for **{attr['beta_effect'] * 100:+.2f} pp** "
        f"of that gap, leaving an alpha of **{attr['alpha'] * 100:+.2f} pp**. "
        "In a rising market, a more defensive portfolio is expected to lag slightly.")
    fig_attr = go.Figure(go.Bar(
        x=["Lower beta", "Alpha", "Total gap"],
        y=[attr["beta_effect"] * 100, attr["alpha"] * 100, attr["active"] * 100],
        marker_color=[TEAL, ORANGE, NAVY],
        text=[f"{v * 100:+.2f} pp" for v in
              (attr["beta_effect"], attr["alpha"], attr["active"])],
        textposition="outside"))
    fig_attr.update_layout(yaxis_title="pp per year", height=320,
                           margin=dict(t=20, b=10), showlegend=False)
    st.plotly_chart(fig_attr, width="stretch")
    st.caption("Active return = alpha + (beta − 1) × benchmark excess return "
               f"({attr['benchmark_excess']:.2%} a year over this sample).")

    st.subheader("What happens with a smaller or larger tilt")
    try:
        sweep = get_sweep(str(start), str(end), cost_bps / 10_000, rebalance)
    except Exception as exc:
        st.error(f"Could not run the comparison ({exc}).")
        sweep = None
    if sweep is not None:
        x = sweep.index * 100
        fig_te = go.Figure()
        fig_te.add_trace(go.Scatter(x=x, y=sweep["Tracking error (annualised)"] * 100,
                                    name="Tracking error (%)", mode="lines+markers",
                                    line=dict(color=NAVY, width=2)))
        fig_te.add_trace(go.Scatter(x=x, y=sweep["Annualised volatility"] * 100,
                                    name="Volatility (%)", mode="lines+markers",
                                    line=dict(color=TEAL, width=2), yaxis="y2"))
        fig_te.add_vline(x=10, line_dash="dot", line_color=GREY,
                         annotation_text="Prospectus: 10%")
        if usmv_pct != 10:
            fig_te.add_vline(x=usmv_pct, line_dash="dash", line_color=ORANGE,
                             annotation_text=f"Your choice: {usmv_pct}%",
                             annotation_position="bottom right")
        fig_te.update_layout(
            title="Active risk rises with the tilt, total risk falls",
            xaxis_title="USMV tilt (% of portfolio)",
            yaxis=dict(title="Tracking error (%)"),
            yaxis2=dict(title="Volatility (%)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=-0.25), height=380, margin=dict(t=50, b=10))
        st.plotly_chart(fig_te, width="stretch")

        cols = ["Annualised average return", "Annualised volatility", "Sharpe ratio",
                "Alpha (annualised)", "Tracking error (annualised)",
                "Information ratio", "Maximum drawdown"]
        sweep_table = pd.DataFrame(
            {c: [fmt(c, v) for v in sweep[c]] for c in cols},
            index=[f"{t:.0%}" for t in sweep.index])
        sweep_table.index.name = "USMV tilt"
        st.dataframe(sweep_table, width="stretch")
        st.caption("Same sample, costs and rebalancing as selected in the sidebar. "
                   "0% is the benchmark itself.")
    st.markdown(
        "A 10% tilt is large enough to have a measurable effect on risk, yet keeps "
        "tracking error low, in line with a mandate judged against a 60/40 benchmark. "
        "Larger tilts lower volatility further but take more active risk.")

# ---------------------------------------------------------------------------
# Tab 3 - Strategy & method (prospectus sections 3, 4, 5, 7, 8)
# ---------------------------------------------------------------------------
with tab_method:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Table 1. Target allocation")
        alloc = pd.DataFrame({
            "Investment exposure": ["Broad US equities", "US investment-grade bonds",
                                    "US minimum-volatility equities"],
            "Portfolio": [f"{weights[t]:.0%}" for t in s.TICKERS],
            "Benchmark": [f"{s.BENCHMARK_WEIGHTS[t]:.0%}" for t in s.TICKERS],
        }, index=s.TICKERS)
        st.dataframe(alloc, width="stretch")
        st.caption("Both hold 60% equities and 40% bonds; the only active decision is "
                   "moving part of VTI into USMV.")
    with right:
        st.subheader("Backtest assumptions")
        st.dataframe(pd.DataFrame({"Assumption": [
            f"{start:%d %B %Y} – {end:%d %B %Y}",
            "Daily adjusted prices (Yahoo Finance via yfinance); USD",
            "252 trading days",
            f"{rebalance.capitalize()}, first trading day of each new period",
            f"{cost_bps} bps on amounts traded (both portfolios)",
            "FRED DGS3MO, previous available trading day",
        ]}, index=["Backtest window", "Frequency and currency", "Annualisation",
                   "Rebalancing", "Trading cost", "Risk-free proxy"]), width="stretch")
        st.caption(f"Total trading costs over the sample: "
                   f"{p['Total trading costs (per USD 1)']:.4%} of the starting value "
                   f"(portfolio), {b['Total trading costs (per USD 1)']:.4%} (benchmark).")

    st.subheader("Key risks and limitations")
    st.markdown("""
- **US concentration**: all three ETFs are US funds, so there is no geographic diversification and non-USD clients bear currency risk.
- **Bonds do not always protect**: in 2022 stocks and bonds fell together.
- **The minimum-volatility factor** does not guarantee smaller losses or better risk-adjusted returns in every period.
- **Hindsight**: the ETFs and the strategy were chosen after observing the sample, so results may suffer from selection bias.
- **Simplified costs**: a fixed 10 bps; taxes, investor fees and other frictions are excluded.
""")
    st.subheader("Conclusion")
    st.markdown(
        "Over 2016–2025 the portfolio stayed close to the 60/40 benchmark and was slightly "
        "less volatile, but the minimum-volatility tilt did not improve the Sharpe ratio or "
        "benchmark-relative performance. The case for keeping it depends on how much clients "
        "value a modest reduction in volatility relative to the return given up.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "**Group AM** – Tecla Beltrami, Awa Djim, Manuel Correia, Inès Storchi, Adelaide Hogg, "
    "Manuel Soares · 2270 Financial Modeling, Nova SBE.  \n"
    f"Data: Yahoo Finance adjusted closes (yfinance); FRED DGS3MO. "
    f"[Source code on GitHub]({GITHUB_URL}).  \n"
    "Historical backtest for an academic assignment, not a forecast and not investment advice.")
