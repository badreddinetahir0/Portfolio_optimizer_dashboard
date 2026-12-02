"""
Portfolio Optimization Lab — interactive Streamlit dashboard
Master's in Portfolio Management

Run:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy import stats

import data_loader as dl
import optimizer as opt

st.set_page_config(page_title="Portfolio Optimization Lab", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {background: rgba(70,110,200,0.07); border: 1px solid rgba(70,110,200,0.25);
    border-radius: 10px; padding: 10px 14px;}
.hero {background: linear-gradient(90deg,#0f2b5b 0%,#1f5aa6 60%,#3a86d4 100%); color: white;
    padding: 18px 26px; border-radius: 14px; margin-bottom: 14px;}
.hero h1 {color: white; margin: 0; font-size: 1.9rem;}
.hero p {color: #dce8ff; margin: 4px 0 0 0;}
.small-note {color: #6b7280; font-size: 0.85rem;}
</style>
""", unsafe_allow_html=True)

TEMPLATE = "plotly_white"
PALETTE = px.colors.qualitative.Bold + px.colors.qualitative.Vivid + px.colors.qualitative.Pastel
PCT = lambda x, d=2: "–" if pd.isna(x) else f"{x * 100:.{d}f}%"  # noqa: E731


def color_map(names):
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def show(fig, h=None):
    fig.update_layout(template=TEMPLATE, margin=dict(l=10, r=10, t=50, b=10))
    if h:
        fig.update_layout(height=h)
    st.plotly_chart(fig, width="stretch")


# =======================================================================================
# SIDEBAR — data
# =======================================================================================
with st.sidebar:
    st.markdown("## 📈 Portfolio Optimization Lab")
    st.caption("Interactive teaching tool · Portfolio Management (MSc)")
    st.markdown("### 1 · Data")
    source = st.radio("Data source", ["Yahoo Finance (yfinance)", "Demo data (offline)", "Upload CSV"],
                      help="Yahoo Finance is accessed through the open-source `yfinance` library "
                           "(adjusted close = total-return proxy). Demo data is simulated and works offline.")
    uploaded, tickers = None, []
    if source == "Upload CSV":
        uploaded = st.file_uploader("Prices CSV (1st column = date, one column per asset)", type=["csv"])
    else:
        preset = st.selectbox("Universe preset", list(dl.UNIVERSES))
        opts = sorted(set(dl.all_tickers()) | set(dl.UNIVERSES[preset]))
        tickers = st.multiselect("Funds / ETFs", opts, default=list(dl.UNIVERSES[preset]),
                                 format_func=dl.label, key=f"ms_{preset}")
        custom = st.text_input("Add any Yahoo tickers (comma-separated)", placeholder="e.g. VOO, BND, VXUS, ACWI")
        for t in custom.split(","):
            t = t.strip().upper()
            if t and t not in tickers:
                tickers.append(t)
    c1, c2 = st.columns(2)
    start = c1.date_input("Start", dt.date(2016, 1, 1), min_value=dt.date(1990, 1, 1))
    end = c2.date_input("End", dt.date.today())
    min_hist_years = st.slider(
        "Min history per asset (years)", 0.0, 8.0, 3.0, 0.5,
        help="Automatically drop funds/ETFs with less than this many years of history.",
    )

    st.markdown("**Benchmark**")
    bench_mode = "Single ticker"
    bm_df = pd.DataFrame(dl.COMPOSITE_BENCHMARK_DEFAULT)
    bench_reb = "Monthly"
    if source != "Upload CSV":
        default_bm_idx = 0 if preset.startswith("SAA") else 1
        bench_mode = st.radio(
            "Benchmark type",
            ["Composite SAA (ETFs)", "Single ticker"],
            index=default_bm_idx,
            key=f"bmode_{preset}",
        )
    if bench_mode == "Composite SAA (ETFs)":
        with st.expander("Composite benchmark (50/30/6/14 · ETFs)", expanded=False):
            bm_df = st.data_editor(
                bm_df,
                key="bm_comp_editor",
                num_rows="dynamic",
                width="stretch",
                column_config={
                    "Ticker": st.column_config.TextColumn(required=True),
                    "Weight (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.1f"),
                    "Spread (% p.a.)": st.column_config.NumberColumn(min_value=-10.0, max_value=20.0, format="%.2f"),
                },
            )
            bench_reb = st.selectbox("Benchmark rebalancing", ["Monthly", "Quarterly", "Daily", "Buy & Hold"], index=0)
        benchmark = ""
    else:
        default_bench = "CSSPX.MI" if (source != "Upload CSV" and preset.startswith("SAA")) else "SPY"
        benchmark = st.text_input("Benchmark ticker", default_bench, key=f"bench_{default_bench}").strip().upper()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_yahoo(tks: tuple, s: str, e: str):
    return dl.download_prices(list(tks), s, e)


@st.cache_data(show_spinner=False)
def get_demo(tks: tuple, s: str, e: str):
    return dl.synthetic_prices(list(tks), s, e)


failed: list[str] = []
bm_components: list[dict] = []
bm_missing: list[str] = []
used_snapshot_fallback = False
snapshot_last_date = None
if source == "Upload CSV":
    if uploaded is None:
        st.markdown('<div class="hero"><h1>📈 Portfolio Optimization Lab</h1>'
                    '<p>Upload a CSV of prices in the sidebar to begin.</p></div>', unsafe_allow_html=True)
        st.stop()
    raw = dl.read_price_csv(uploaded)
    tickers = [c for c in raw.columns if c != benchmark] or list(raw.columns)
else:
    if len(tickers) < 2:
        st.warning("Select at least two funds / ETFs in the sidebar.")
        st.stop()
    if bench_mode == "Composite SAA (ETFs)":
        bm_components = bm_df.to_dict("records")
        bench_tickers = [str(c.get("Ticker", "")).strip().upper() for c in bm_components if str(c.get("Ticker", "")).strip()]
    else:
        bench_tickers = [benchmark] if benchmark else []
    all_t = tuple(dict.fromkeys(tickers + bench_tickers))
    if source.startswith("Yahoo"):
        with st.spinner("Downloading prices from Yahoo Finance…"):
            yahoo_err = None
            try:
                raw, failed = get_yahoo(all_t, str(start), str(end))
            except Exception as exc:  # network / API problems
                raw, failed, yahoo_err = pd.DataFrame(), list(all_t), exc
            if yahoo_err is not None or len([t for t in tickers if t in raw.columns]) < 2:
                if os.path.exists(dl.SNAPSHOT_PATH):
                    raw_snap, snap_failed = dl.load_snapshot_prices(list(all_t), str(start), str(end))
                    if len([t for t in tickers if t in raw_snap.columns]) >= 2:
                        raw, failed = raw_snap, snap_failed
                        used_snapshot_fallback = True
                        snapshot_last_date = raw_snap.index[-1]
                        yahoo_err = None
                if yahoo_err is not None:
                    st.error(f"Could not download data from Yahoo Finance: {yahoo_err}\n\n"
                             "Check your internet connection or switch to **Demo data (offline)** in the sidebar.")
                    st.stop()
    else:
        raw = get_demo(all_t, str(start), str(end))

asset_cols = [t for t in tickers if t in raw.columns]
if len(asset_cols) < 2:
    st.error("Fewer than two assets returned data. Check the tickers.")
    st.stop()
raw_assets, dropped_short = dl.filter_min_history(raw[asset_cols], min_years=min_hist_years)
if len(raw_assets.columns) < 2:
    st.error(
        f"Fewer than two assets have at least {min_hist_years:.1f} years of history. "
        "Lower 'Min history per asset' or widen the date range."
    )
    st.stop()
raw_assets, repaired_spikes = dl.sanitize_price_spikes(raw_assets)
prices_all, first_dates_all = dl.clean_prices(raw_assets)
if len(prices_all) < 60:
    st.error("Common price history is too short (< 60 days). Remove recently-launched funds or widen dates.")
    st.stop()
raw_bm, _ = dl.sanitize_price_spikes(raw)

# =======================================================================================
# SIDEBAR — estimation (before shortlisting so screening uses the chosen window & rf)
# =======================================================================================
with st.sidebar:
    st.markdown("### 2 · Estimation")
    freq = st.selectbox("Return frequency", ["Daily", "Weekly", "Monthly"], index=1)
    win = st.select_slider("Estimation window", ["1Y", "2Y", "3Y", "5Y", "10Y", "Full"], value="5Y")
    mu_method = st.selectbox("Expected-return estimator", opt.MU_METHODS)
    ewma_span, mrp, lam = 60, 0.05, 0.94
    if mu_method.startswith("EWMA"):
        ewma_span = st.slider("EWMA span (periods)", 5, 260, 52)
    if mu_method.startswith("CAPM"):
        mrp = st.slider("Market risk premium (% p.a.)", 0.0, 10.0, 5.0, 0.25) / 100
    cov_method = st.selectbox("Covariance estimator", opt.COV_METHODS, index=1)
    if cov_method.startswith("EWMA"):
        lam = st.slider("EWMA decay λ", 0.80, 0.995, 0.94, 0.005)
    rf = st.number_input("Risk-free rate (% p.a.)", 0.0, 20.0, 3.0, 0.25) / 100

hero_box = st.empty()
notices_box = st.container()

(tab_data, tab_screen, tab_assump, tab_cons, tab_opt, tab_ef,
 tab_risk, tab_bl, tab_sens, tab_bt, tab_meth) = st.tabs([
    "📊 Data Explorer", "🔍 Fund Shortlisting", "🧮 Assumptions", "🔒 Constraints",
    "🎯 Optimal Portfolios", "📈 Efficient Frontier", "⚖️ Risk Decomposition",
    "🔮 Black-Litterman", "🧪 Sensitivity", "⏱️ Backtest", "📚 Methodology",
])
ss = st.session_state

# =======================================================================================
# TAB 2 (inputs first) — Buy-List Pre-Screening / Fund Shortlisting
# =======================================================================================
if bench_mode == "Composite SAA (ETFs)":
    bench_px_all, bm_missing = dl.build_composite_benchmark(raw_bm, bm_components, prices_all.index, rebalance=bench_reb)
    w_tot_bm = sum(float(c.get("Weight (%)", 0) or 0) for c in bm_components)
    w_str = "/".join(f"{float(c.get('Weight (%)', 0) or 0):.0f}" for c in bm_components if float(c.get("Weight (%)", 0) or 0) > 0)
    bench_label = f"Composite SAA ({w_str})" if (w_tot_bm > 0 and w_str) else "Composite SAA"
else:
    bench_px_all = raw_bm[benchmark].reindex(prices_all.index).ffill() if benchmark in raw_bm.columns else None
    bench_label = benchmark or "—"

with tab_screen:
    st.subheader("Pre-Screening & Buy-List Shortlisting")
    st.markdown(
        "Feeding all 48 funds into **Equal Weight (1/N)** or **Risk Parity** causes over-fragmentation and "
        "**duplication bias** (e.g., 6 US Equity funds vs. 1 Private Equity ETF). Shortlist the buy-list to "
        "non-redundant leaders per `Sous-classe` **before** optimizing — or override any checkbox manually."
    )
    sc1, sc2, sc3 = st.columns([1.2, 2.3, 1.0])
    enable_screen = sc1.toggle(
        "Enable buy-list shortlisting",
        value=(len(prices_all.columns) > 18),
        key=f"en_scr_{len(prices_all.columns)}",
    )
    screen_rule = sc2.selectbox(
        "Shortlisting rule",
        [
            "Auto-Fit Mandate (Core-Satellite, min funds for Max 10%/fund)",
            "Top-K per Sous-classe (Sharpe)",
            "Top-K per Sous-classe (Info Ratio)",
            "Top-K per Sous-classe (Lowest Volatility)",
            "Core-Satellite (1 ETF + 1 Active Fund)",
        ],
        index=0,
        disabled=not enable_screen,
    )
    k_per_sub = sc3.slider(
        "Top-K / sub-class",
        1, 4, 1,
        disabled=(not enable_screen or not screen_rule.startswith("Top-K")),
    )

prices_all_est = prices_all if win == "Full" else prices_all.loc[prices_all.index[-1] - pd.DateOffset(years=int(win[:-1])):]
daily_all_est = prices_all_est.pct_change().dropna()
bench_daily_all = bench_px_all.pct_change().reindex(daily_all_est.index).dropna() if bench_px_all is not None else None
scr_df = dl.shortlist_funds(
    daily_all_est,
    bench_daily_all,
    rf,
    screen_rule,
    k_per_sub=k_per_sub,
    max_fund_weight=dl.MANDATE_CONSTRAINTS["max_fund"],
)
if not enable_screen:
    scr_df["Keep"] = True

scr_disp = pd.DataFrame({
    "Name": [dl.short_name(t) for t in scr_df.index],
    "Poche SAA": scr_df["Poche SAA"],
    "Sous-classe": scr_df["Sous-classe"],
    "Type": scr_df["Type"],
    "CAGR (%)": scr_df["CAGR"] * 100.0,
    "Vol (%)": scr_df["Volatility"] * 100.0,
    "Sharpe": scr_df["Sharpe"],
    "Info Ratio": scr_df["Info Ratio"],
    "Max DD (%)": scr_df["Max Drawdown"] * 100.0,
    "Rank in Sub": scr_df["Rank in Sub"],
    "Keep": scr_df["Keep"],
}, index=scr_df.index)
scr_sig = str(abs(hash((tuple(prices_all.columns), win, round(rf, 4), enable_screen, screen_rule, k_per_sub))))

with tab_screen:
    ed_scr = st.data_editor(
        scr_disp,
        key=f"scr_ed_{scr_sig}",
        width="stretch",
        disabled=["Name", "Poche SAA", "Sous-classe", "Type", "CAGR (%)", "Vol (%)", "Sharpe", "Info Ratio", "Max DD (%)", "Rank in Sub"],
        column_config={
            "CAGR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Vol (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Info Ratio": st.column_config.NumberColumn(format="%.2f"),
            "Max DD (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Rank in Sub": st.column_config.NumberColumn(format="%d"),
            "Keep": st.column_config.CheckboxColumn("Keep", default=True),
        },
    )

kept_tickers = [t for t, keep in zip(scr_df.index, ed_scr["Keep"]) if bool(keep)]
if len(kept_tickers) < 2:
    with tab_screen:
        st.error("Select at least 2 funds in the shortlist table above.")
    st.stop()

prices, first_dates = dl.clean_prices(raw_assets[kept_tickers])
if len(prices) < 60:
    st.error("Common price history of shortlisted funds is too short (< 60 days). Adjust dates or selection.")
    st.stop()
tickers = list(prices.columns)
n = len(tickers)
disp_map: dict[str, str] = {}
_used_sn: set[str] = set()
for _t in tickers:
    _sn = dl.short_name(_t)
    if _sn in _used_sn:
        _sn = f"{_sn} ({_t})"
    disp_map[_t] = _sn
    _used_sn.add(_sn)
disp_names = [disp_map[t] for t in tickers]

if bench_mode == "Composite SAA (ETFs)":
    bench_px, bm_missing = dl.build_composite_benchmark(raw_bm, bm_components, prices.index, rebalance=bench_reb)
else:
    bench_px = raw_bm[benchmark].reindex(prices.index).ffill() if benchmark in raw_bm.columns else None

with tab_screen:
    sk = st.columns(4)
    sk[0].metric("Shortlisted funds", f"{n} / {len(prices_all.columns)}")
    sk[1].metric("Sub-classes covered", len({dl.asset_sub(t) for t in tickers}))
    n_etf = sum(1 for t in tickers if dl.saa_type(t) == "ETF")
    sk[2].metric("ETFs / Active Funds", f"{n_etf} ETF · {n - n_etf} Fonds")
    sk[3].metric("Common history start", f"{prices.index[0]:%d %b %Y}")

prices_est = prices if win == "Full" else prices.loc[prices.index[-1] - pd.DateOffset(years=int(win[:-1])):]
cfg = dict(freq=freq, mu_method=mu_method, cov_method=cov_method, rf=rf, ewma_span=ewma_span,
           ewma_lambda=lam, mrp=mrp, bench_prices=bench_px)
periods = opt.PERIODS[freq]
try:
    mu_est, cov_est, rets = opt.estimate_inputs(prices_est, cfg)
except Exception as exc:
    st.error(f"Estimation failed: {exc}")
    st.stop()
if len(rets) < n + 2:
    st.error(f"Only {len(rets)} {freq.lower()} observations for {n} assets — use a higher frequency or longer window.")
    st.stop()

with st.sidebar:
    st.markdown("### 3 · Constraints")
    st.caption("Fully invested: Σw = 1")
    allow_short = st.toggle("Allow short selling", value=False, key="allow_short")
    if allow_short:
        lb = -st.slider("Max short per asset (%)", 0, 100, 30, 5) / 100
        ub = st.slider("Max long per asset (%)", math.ceil(100 / n), 150, 100, 1) / 100
    else:
        lb = st.slider("Min weight per asset (%)", 0.0, math.floor(100 / n * 2) / 2, 0.0, 0.5) / 100
        ub = st.slider("Max weight per asset (%)", math.ceil(100 / n), 100, max(40, math.ceil(100 / n)), 1) / 100
    if n * ub < 1 - 1e-9 or n * lb > 1 + 1e-9:
        st.error("Infeasible bounds: need N·min ≤ 1 ≤ N·max.")
        st.stop()

    st.markdown("### 4 · Methods")
    methods = st.multiselect("Optimization methods", opt.METHODS, default=opt.METHODS)
    with st.expander("Method parameters", expanded=False):
        lo_t, hi_t = float(mu_est.min() * 100), float(mu_est.max() * 100)
        if hi_t - lo_t < 0.1:
            hi_t = lo_t + 0.1
        target_ret = st.slider("Target return – MV target (% p.a.)", round(lo_t, 1), round(hi_t, 1) + 0.1,
                               round((lo_t + hi_t) / 2, 1), 0.1) / 100
        risk_aversion = st.slider("Risk aversion λ – MV utility", 0.5, 30.0, 4.0, 0.5)
        cvar_alpha = st.slider("CVaR confidence level α", 0.90, 0.99, 0.95, 0.01)
        n_sims = st.slider("Resampling simulations (Michaud)", 10, 300, 50, 10)
        hrp_link = st.selectbox("HRP linkage", ["single", "average", "complete", "ward"])

cfg.update(lb=lb, ub=ub, target_return=target_ret, risk_aversion=risk_aversion, cvar_alpha=cvar_alpha,
           n_sims=n_sims, hrp_linkage=hrp_link)

# =======================================================================================
# POPULATE HEADER & NOTICES
# =======================================================================================
asset_summary = f"{n} active funds (shortlisted from {len(prices_all.columns)})" if (enable_screen and n < len(prices_all.columns)) else f"{n} assets"
hero_box.markdown(f"""<div class="hero"><h1>📈 Portfolio Optimization Lab</h1>
<p>{asset_summary} · {prices.index[0]:%d %b %Y} → {prices.index[-1]:%d %b %Y} · source: {source}
 · estimation: {freq.lower()} returns, {win} window, {mu_method} / {cov_method}</p></div>""",
                  unsafe_allow_html=True)
with notices_box:
    if used_snapshot_fallback and snapshot_last_date is not None:
        st.info(
            f"Live Yahoo Finance was temporarily unavailable/rate-limited — using bundled real market snapshot "
            f"(data through **{snapshot_last_date:%d %b %Y}**)."
        )
    if failed:
        st.warning(f"No data returned for: {', '.join(failed)}")
    if dropped_short:
        d_list = ", ".join(f"{dl.short_name(t)} ({y:.1f}y)" for t, y in dropped_short.items())
        st.info(f"Excluded {len(dropped_short)} asset(s) with < {min_hist_years:.1f}y of history: {d_list}")
    if repaired_spikes:
        r_list = ", ".join(f"{dl.short_name(t)} on {d:%Y-%m-%d} ({old:,.2f} → {new:,.2f})" for t, d, old, new in repaired_spikes[:6])
        extra_r = f" (+{len(repaired_spikes) - 6} more)" if len(repaired_spikes) > 6 else ""
        st.info(f"Repaired {len(repaired_spikes)} bad price tick(s) from data feed: {r_list}{extra_r}")
    if bm_missing:
        st.warning(f"Composite benchmark components missing data (excluded & renormalized): {', '.join(bm_missing)}")
    late = {t: d for t, d in first_dates.items() if d is not None and d > pd.Timestamp(start) + pd.Timedelta(days=10)}
    if late:
        youngest = max(late, key=late.get)
        st.info(f"Common history starts **{prices.index[0]:%d %b %Y}** — limited by **{disp_map.get(youngest, youngest)}** "
                f"(first price {late[youngest]:%d %b %Y}).")

# =======================================================================================
# TAB 2 (inputs first) — Assumptions editor
# =======================================================================================
with tab_assump:
    st.subheader("Capital-market assumptions")
    st.markdown("The table is pre-filled with the statistical estimates. **Edit the 'Your μ' / 'Your σ' "
                "columns** to impose your own views — every optimizer, the frontier and the risk analysis "
                "are recomputed instantly. Correlations are kept from the estimator. Use *Custom weight* to "
                "add your own portfolio to all comparisons.")
    ss.setdefault("assump_ver", 0)
    if st.button("↺ Reset assumptions to estimates"):
        ss.assump_ver += 1
    sig_est = np.sqrt(np.diag(cov_est.values))
    years = len(rets) / periods
    base = pd.DataFrame({
        "Name": disp_names,
        "Estimated μ (%)": mu_est.values * 100,
        "Std. error of μ (%)": sig_est / np.sqrt(years) * 100,
        "Your μ (%)": mu_est.values * 100,
        "Estimated σ (%)": sig_est * 100,
        "Your σ (%)": sig_est * 100,
        "Custom weight (%)": 0.0,
    }, index=tickers).round(2)
    akey = "assump_" + str(abs(hash((tuple(tickers), freq, win, mu_method, cov_method, str(start), str(end),
                                     source, rf, ewma_span, lam, mrp)))) + f"_{ss.assump_ver}"
    edited = st.data_editor(
        base, key=akey, width="stretch",
        disabled=["Name", "Estimated μ (%)", "Std. error of μ (%)", "Estimated σ (%)"],
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in base.columns if c != "Name"})
    st.caption(f"Std. error of the mean ≈ σ/√T with T = {years:.1f} years — note how large it is relative "
               "to μ itself: expected returns are the hardest input to estimate (Merton, 1980).")

mu = edited["Your μ (%)"].fillna(base["Estimated μ (%)"]).astype(float) / 100
sig_user = np.clip(edited["Your σ (%)"].fillna(base["Estimated σ (%)"]).astype(float).values / 100, 1e-4, None)
corr_est = opt.cov_to_corr(cov_est)
cov = pd.DataFrame(opt.nearest_psd(np.outer(sig_user, sig_user) * corr_est.values), index=tickers, columns=tickers)
custom_w = edited["Custom weight (%)"].fillna(0).astype(float) / 100

# =======================================================================================
# TAB 3 (inputs first) — Multi-level Constraints
# =======================================================================================
poche_map = {t: dl.asset_poche(t) for t in tickers}
sub_map = {t: dl.asset_sub(t) for t in tickers}
_POCHE_ORDER = {"Equity": 0, "Fixed Income": 1, "Alternatives": 2}
unique_poches = sorted(set(poche_map.values()), key=lambda x: (_POCHE_ORDER.get(x, 99), x))
unique_subs: list[tuple[str, str]] = []
for p_name in unique_poches:
    subs_in_p = sorted({sub_map[t] for t in tickers if poche_map[t] == p_name})
    for s_name in subs_in_p:
        unique_subs.append((p_name, s_name))

with tab_cons:
    st.subheader("Multi-level portfolio constraints (SAA / TAA & €M)")
    st.markdown(
        "Set allocation limits in **€M (Millions)** or **% of AUM** across **Asset Classes (`Poche SAA`)**, "
        "**Sub-Asset Classes (`Sous-classe`)**, and **Individual Funds / ETFs**. Use **SAA Target ± TAA Band** "
        "to anchor the optimizer around your Strategic Asset Allocation and prevent excessive Tactical drift. "
        "All 9 constrained optimizers, the Efficient Frontier, and the Walk-Forward Backtest enforce these limits."
    )
    ss.setdefault("cons_ver", 0)
    ss.setdefault("cons_preset", None)

    top1, top2, top3 = st.columns([1.2, 1.4, 1.8])
    aum_m = top1.number_input("Total Portfolio AUM (€M)", min_value=1.0, max_value=100000.0, value=100.0, step=5.0, format="%.1f")
    cons_unit = top2.radio("Constraint unit", ["€M (Millions)", "% of AUM"], index=0, horizontal=True)
    cons_mode = top3.radio("Constraint style", ["SAA Target ± TAA Band", "Direct Min / Max"], index=0, horizontal=True)

    is_eur = cons_unit == "€M (Millions)"
    scale = float(aum_m) if is_eur else 100.0
    u_lbl = "€M" if is_eur else "%"
    u_fmt = "%.2f" if is_eur else "%.1f"
    u_step = round(max(scale * 0.01, 0.05), 2)

    b1, b2, b3 = st.columns([1.1, 2.1, 2.1])
    if b1.button("↺ Reset constraints"):
        ss.cons_preset = None
        ss.cons_ver += 1
    if {"Equity", "Fixed Income", "Alternatives"} <= set(unique_poches):
        if b2.button("🏛️ Load Mandate — SAA (50/30/20 · Max 10%/fund · 5–10% Vol)"):
            ss.cons_preset = "mandate_saa"
            ss.cons_ver += 1
        if b3.button("🎯 Load Mandate — TAA (56/24/20 · Max 10%/fund · 5–10% Vol)"):
            ss.cons_preset = "mandate_taa"
            ss.cons_ver += 1

    rg1, rg2, rg3 = st.columns([1.2, 1.5, 1.3])
    enforce_vol = rg1.toggle(
        "Enforce target volatility corridor",
        value=(ss.cons_preset in {"mandate_saa", "mandate_taa"}),
        key=f"enf_vol_{ss.cons_ver}",
    )
    vol_range = rg2.slider(
        "Target volatility corridor (% p.a.)",
        1.0, 25.0, (5.0, 10.0), 0.5,
        disabled=not enforce_vol,
    )
    max_dd_limit = rg3.slider(
        "Max Drawdown mandate limit (%)",
        5.0, 50.0, 20.0, 1.0,
        help="Evaluated on realized & backtest drawdowns in the Mandate Compliance Scorecard.",
    )

    base_lo = (-1.0 if allow_short else 0.0) * scale
    base_hi = (1.5 if allow_short else 1.0) * scale
    c_sig = str(abs(hash((tuple(tickers), allow_short, round(lb, 4), round(ub, 4), round(aum_m, 2), cons_unit, cons_mode, ss.cons_ver))))

    is_mandate = ss.cons_preset in {"mandate_saa", "mandate_taa"}
    is_taa = ss.cons_preset == "mandate_taa"
    poche_tgt_map = dl.MANDATE_POCHE_TAA if is_taa else dl.MANDATE_POCHE_SAA
    sub_tgt_map = dl.MANDATE_SUB_TAA if is_taa else dl.MANDATE_SUB_SAA
    poche_band_f = 0.05 if is_taa else 0.06
    sub_band_f = 0.02 if is_taa else 0.03

    saa_col, taa_col = f"SAA Target ({u_lbl})", f"TAA Band (±{u_lbl})"
    min_col, max_col = f"Min ({u_lbl})", f"Max ({u_lbl})"

    poche_rows = []
    for p_name in unique_poches:
        if cons_mode == "SAA Target ± TAA Band":
            tgt_v = round(poche_tgt_map[p_name] * scale, 2) if p_name in poche_tgt_map else np.nan
            band_v = round(poche_band_f * scale, 2) if (is_mandate and p_name in poche_tgt_map) else np.nan
            poche_rows.append({"Poche SAA": p_name, saa_col: tgt_v, taa_col: band_v})
        else:
            if is_mandate and p_name in poche_tgt_map:
                p_lo = round(max(base_lo, (poche_tgt_map[p_name] - poche_band_f) * scale), 2)
                p_hi = round(min(base_hi, (poche_tgt_map[p_name] + poche_band_f) * scale), 2)
            else:
                p_lo, p_hi = round(base_lo, 2), round(base_hi, 2)
            poche_rows.append({"Poche SAA": p_name, min_col: p_lo, max_col: p_hi})
    poche_base = pd.DataFrame(poche_rows)
    for col in [c for c in poche_base.columns if c != "Poche SAA"]:
        poche_base[col] = pd.to_numeric(poche_base[col], errors="coerce").astype(float)

    sub_rows = []
    for p_name, s_name in unique_subs:
        if cons_mode == "SAA Target ± TAA Band":
            if is_mandate and s_name in sub_tgt_map:
                s_tgt = round(sub_tgt_map[s_name] * scale, 2)
                s_band = round(sub_band_f * scale, 2)
            else:
                s_tgt, s_band = np.nan, np.nan
            sub_rows.append({"Poche SAA": p_name, "Sous-classe": s_name, saa_col: s_tgt, taa_col: s_band})
        else:
            if is_mandate and s_name in sub_tgt_map:
                s_lo = round(max(base_lo, (sub_tgt_map[s_name] - sub_band_f) * scale), 2)
                s_hi = round(min(base_hi, min(dl.MANDATE_CONSTRAINTS["max_sub"], sub_tgt_map[s_name] + sub_band_f) * scale), 2)
            else:
                s_lo, s_hi = round(base_lo, 2), round(base_hi, 2)
            sub_rows.append({"Poche SAA": p_name, "Sous-classe": s_name, min_col: s_lo, max_col: s_hi})
    sub_base = pd.DataFrame(sub_rows)
    for col in [c for c in sub_base.columns if c not in {"Poche SAA", "Sous-classe"}]:
        sub_base[col] = pd.to_numeric(sub_base[col], errors="coerce").astype(float)

    fund_max_def = min(ub, dl.MANDATE_CONSTRAINTS["max_fund"]) if is_mandate else ub
    fund_base = pd.DataFrame({
        "Name": disp_names,
        "Poche SAA": [poche_map[t] for t in tickers],
        "Sous-classe": [sub_map[t] for t in tickers],
        min_col: round(lb * scale, 2),
        max_col: round(fund_max_def * scale, 2),
    }, index=tickers)

    c_left, c_right = st.columns([1, 1.35])
    with c_left:
        st.markdown("#### 1 · Asset Class (`Poche SAA`)")
        if cons_mode == "SAA Target ± TAA Band":
            poche_cfg = {
                saa_col: st.column_config.NumberColumn(min_value=-2.0 * scale, max_value=2.0 * scale, step=u_step, format=u_fmt),
                taa_col: st.column_config.NumberColumn(min_value=0.0, max_value=2.0 * scale, step=u_step, format=u_fmt),
            }
        else:
            poche_cfg = {
                min_col: st.column_config.NumberColumn(min_value=-2.0 * scale, max_value=2.0 * scale, step=u_step, format=u_fmt),
                max_col: st.column_config.NumberColumn(min_value=-2.0 * scale, max_value=2.0 * scale, step=u_step, format=u_fmt),
            }
        ed_poche = st.data_editor(
            poche_base,
            key=f"cons_poche_{c_sig}",
            hide_index=True,
            width="stretch",
            disabled=["Poche SAA"],
            column_config=poche_cfg,
        )
        if cons_mode == "SAA Target ± TAA Band":
            st.caption(f"Leave **TAA Band** blank for no constraint on that pocket. Effective bounds = [max(0, SAA − TAA), min({scale:.0f}{u_lbl}, SAA + TAA)].")
    with c_right:
        st.markdown("#### 2 · Sub-Asset Class (`Sous-classe`)")
        ed_sub = st.data_editor(
            sub_base,
            key=f"cons_sub_{c_sig}",
            hide_index=True,
            width="stretch",
            disabled=["Poche SAA", "Sous-classe"],
            column_config=poche_cfg,
        )

    st.markdown("#### 3 · Individual Funds / ETFs")
    ed_fund = st.data_editor(
        fund_base,
        key=f"cons_fund_{c_sig}",
        width="stretch",
        disabled=["Name", "Poche SAA", "Sous-classe"],
        column_config={
            min_col: st.column_config.NumberColumn(min_value=-2.0 * scale, max_value=2.0 * scale, step=u_step, format=u_fmt),
            max_col: st.column_config.NumberColumn(min_value=-2.0 * scale, max_value=2.0 * scale, step=u_step, format=u_fmt),
        },
    )

asset_bounds = tuple(
    (
        float(lb * scale if pd.isna(r[min_col]) else r[min_col]) / scale,
        float(ub * scale if pd.isna(r[max_col]) else r[max_col]) / scale,
    )
    for _, r in ed_fund.iterrows()
)
groups: list[tuple[list[str], float, float]] = []
active_poche_cnt = 0
poche_eff_bounds: dict[str, tuple[float, float]] = {}
poche_saa_target: dict[str, float] = {}

for _, r in ed_poche.iterrows():
    p_name = r["Poche SAA"]
    if cons_mode == "SAA Target ± TAA Band":
        saa_v, taa_v = r[saa_col], r[taa_col]
        if pd.notna(saa_v):
            poche_saa_target[p_name] = float(saa_v) / scale
        if pd.notna(saa_v) and pd.notna(taa_v) and float(taa_v) >= 0:
            lo_f = max(base_lo / scale, (float(saa_v) - float(taa_v)) / scale)
            hi_f = min(base_hi / scale, (float(saa_v) + float(taa_v)) / scale)
            members = [t for t in tickers if poche_map[t] == p_name]
            groups.append((members, lo_f, hi_f))
            poche_eff_bounds[p_name] = (lo_f, hi_f)
            active_poche_cnt += 1
        else:
            poche_eff_bounds[p_name] = (base_lo / scale, base_hi / scale)
    else:
        lo_v = float(base_lo if pd.isna(r[min_col]) else r[min_col])
        hi_v = float(base_hi if pd.isna(r[max_col]) else r[max_col])
        lo_f, hi_f = lo_v / scale, hi_v / scale
        poche_eff_bounds[p_name] = (lo_f, hi_f)
        if lo_v > base_lo + 1e-9 or hi_v < base_hi - 1e-9:
            members = [t for t in tickers if poche_map[t] == p_name]
            groups.append((members, lo_f, hi_f))
            active_poche_cnt += 1

active_sub_cnt = 0
sub_eff_bounds: dict[tuple[str, str], tuple[float, float]] = {}
sub_saa_target: dict[tuple[str, str], float] = {}
for _, r in ed_sub.iterrows():
    p_name, s_name = r["Poche SAA"], r["Sous-classe"]
    if cons_mode == "SAA Target ± TAA Band":
        saa_v, taa_v = r[saa_col], r[taa_col]
        if pd.notna(saa_v):
            sub_saa_target[(p_name, s_name)] = float(saa_v) / scale
        if pd.notna(saa_v) and pd.notna(taa_v) and float(taa_v) >= 0:
            lo_f = max(base_lo / scale, (float(saa_v) - float(taa_v)) / scale)
            hi_f = min(base_hi / scale, (float(saa_v) + float(taa_v)) / scale)
            members = [t for t in tickers if poche_map[t] == p_name and sub_map[t] == s_name]
            groups.append((members, lo_f, hi_f))
            sub_eff_bounds[(p_name, s_name)] = (lo_f, hi_f)
            active_sub_cnt += 1
        else:
            sub_eff_bounds[(p_name, s_name)] = (base_lo / scale, base_hi / scale)
    else:
        lo_v = float(base_lo if pd.isna(r[min_col]) else r[min_col])
        hi_v = float(base_hi if pd.isna(r[max_col]) else r[max_col])
        lo_f, hi_f = lo_v / scale, hi_v / scale
        sub_eff_bounds[(p_name, s_name)] = (lo_f, hi_f)
        if lo_v > base_lo + 1e-9 or hi_v < base_hi - 1e-9:
            members = [t for t in tickers if poche_map[t] == p_name and sub_map[t] == s_name]
            groups.append((members, lo_f, hi_f))
            active_sub_cnt += 1

A_ub, b_ub = opt.build_group_constraints(tickers, groups)
is_feas, _ = opt.check_feasibility(n, list(asset_bounds), A_ub, b_ub)
custom_fund_cnt = sum(1 for lo_a, hi_a in asset_bounds if abs(lo_a - lb) > 1e-6 or abs(hi_a - ub) > 1e-6)

vol_min = vol_range[0] / 100.0 if enforce_vol else None
vol_max = vol_range[1] / 100.0 if enforce_vol else None
vol_max_eff = vol_max

with tab_cons:
    if cons_mode == "SAA Target ± TAA Band" and len(poche_saa_target) == len(unique_poches) and unique_poches:
        saa_sum = sum(poche_saa_target.values())
        if abs(saa_sum - 1.0) > 0.01:
            st.warning(
                f"Sum of Asset Class SAA Targets is **{saa_sum * scale:.1f}{u_lbl}** vs. total AUM "
                f"**{scale:.1f}{u_lbl}** — portfolios still sum to 100% ({scale:.1f}{u_lbl})."
            )
    if not is_feas:
        sum_p_lo = sum(v[0] for v in poche_eff_bounds.values()) * scale
        sum_p_hi = sum(v[1] for v in poche_eff_bounds.values()) * scale
        st.error(
            f"Infeasible constraints: no portfolio sums to {scale:.1f}{u_lbl} while satisfying all Asset Class "
            f"(sum of mins = {sum_p_lo:.1f}{u_lbl}, sum of maxs = {sum_p_hi:.1f}{u_lbl}), Sub-Asset Class, "
            f"and Individual Fund limits simultaneously. Check **🔍 Fund Shortlisting** (ensure enough funds "
            f"per sleeve when capping each fund at 10%) or relax one or more bounds above."
        )
        st.stop()
    if enforce_vol and vol_max is not None:
        w_gmv_chk = opt.min_variance(cov.values, list(asset_bounds), A_ub=A_ub, b_ub=b_ub)
        v_gmv_chk = float(np.sqrt(max(float(w_gmv_chk @ cov.values @ w_gmv_chk), 0.0)))
        if v_gmv_chk > vol_max + 1e-4:
            st.warning(
                f"Minimum achievable volatility under the weight constraints is **{v_gmv_chk:.2%}**, which exceeds "
                f"your upper volatility cap **{vol_max:.1%}** — upper volatility cap suspended."
            )
            vol_max_eff = None
    vol_txt = f" · target vol [{vol_min:.1%}, {vol_max_eff:.1%}]" if (enforce_vol and vol_max_eff is not None) else ""
    st.success(
        f"Constraints are feasible — active custom limits: **{active_poche_cnt}** Asset Class, "
        f"**{active_sub_cnt}** Sub-Asset Class, **{custom_fund_cnt}** Individual Fund overrides"
        f"{vol_txt} (global sidebar bounds: [{lb * scale:.2f}{u_lbl}, {ub * scale:.2f}{u_lbl}])."
    )

cfg.update(bounds=asset_bounds, lin_A=A_ub, lin_b=b_ub, vol_min=vol_min, vol_max=vol_max_eff)

# =======================================================================================
# TAB 7 (inputs first) — Black-Litterman inputs
# =======================================================================================
with tab_bl:
    st.subheader("Black-Litterman: equilibrium returns + investor views")
    b1, b2 = st.columns(2)
    bl_delta = b1.slider("Market risk aversion δ", 0.5, 10.0, 2.5, 0.1,
                         help="Scales the implied equilibrium returns π = δΣw_mkt")
    bl_tau = b2.slider("τ (uncertainty of the prior)", 0.005, 0.5, 0.05, 0.005)
    e1, e2 = st.columns([1, 2])
    with e1:
        st.markdown("**Market (prior) weights** — e.g. AUM / market-cap weights")
        mkt_df = st.data_editor(
            pd.DataFrame({"Name": disp_names, "Market weight (%)": np.round(np.full(n, 100 / n), 2)}, index=tickers),
            key="mkt_" + "_".join(tickers),
            disabled=["Name"],
            width="stretch",
        )
    with e2:
        st.markdown("**Investor views** (add / delete rows)")
        default_views = pd.DataFrame({
            "Type": ["Relative", "Absolute"], "Asset": [tickers[0], tickers[-1]], "Versus": [tickers[1], None],
            "View (% p.a.)": [2.0, 4.0], "Confidence (%)": [50.0, 30.0]})
        views_df = st.data_editor(
            default_views, key="views_" + "_".join(tickers), num_rows="dynamic", width="stretch",
            column_config={
                "Type": st.column_config.SelectboxColumn(options=["Absolute", "Relative"], required=True),
                "Asset": st.column_config.SelectboxColumn(options=tickers, required=True),
                "Versus": st.column_config.SelectboxColumn(options=tickers),
                "View (% p.a.)": st.column_config.NumberColumn(format="%.2f"),
                "Confidence (%)": st.column_config.NumberColumn(min_value=1, max_value=100, format="%.0f")})
        st.caption("Absolute: *asset returns X%*. Relative: *asset outperforms 'Versus' by X%*. "
                   "Confidence 100% ⇒ Ω→0 (view enforced); low confidence ⇒ posterior stays near π.")

w_mkt = np.clip(mkt_df["Market weight (%)"].fillna(0).astype(float).values, 0, None)
w_mkt = w_mkt / w_mkt.sum() if w_mkt.sum() > 0 else np.full(n, 1 / n)
P, Q, CONF, view_labels = [], [], [], []
pos = {t: i for i, t in enumerate(tickers)}
for _, row in views_df.iterrows():
    a, v = row.get("Asset"), row.get("View (% p.a.)")
    if a not in pos or pd.isna(v):
        continue
    p = np.zeros(n)
    p[pos[a]] = 1.0
    if row.get("Type") == "Relative":
        b = row.get("Versus")
        if b not in pos or b == a:
            continue
        p[pos[b]] = -1.0
        view_labels.append(f"{disp_map[a]} − {disp_map[b]} = {v:.2f}%")
    else:
        view_labels.append(f"{disp_map[a]} = {v:.2f}%")
    P.append(p)
    Q.append(float(v) / 100)
    c = row.get("Confidence (%)")
    CONF.append(float(np.clip((50 if pd.isna(c) else c) / 100, 0.01, 1.0)))
cfg.update(bl_delta=bl_delta, bl_tau=bl_tau, bl_w_mkt=w_mkt,
           bl_P=np.array(P) if P else None, bl_Q=np.array(Q) if Q else None, bl_conf=np.array(CONF) if CONF else None)

# =======================================================================================
# CORE COMPUTATION
# =======================================================================================
static_cfg = {k: v for k, v in cfg.items() if k != "bench_prices"}


@st.cache_data(show_spinner=False)
def run_all(methods_t: tuple, mu_s: pd.Series, cov_df: pd.DataFrame, rets_df: pd.DataFrame, c: dict):
    out, errs = {}, {}
    for m in methods_t:
        try:
            out[m] = opt.optimize(m, mu_s, cov_df, rets_df, c)
        except Exception as exc:
            errs[m] = str(exc)
    return out, errs


with st.spinner("Optimizing portfolios…"):
    res, errs = run_all(tuple(methods), mu, cov, rets, static_cfg)
for m, e in errs.items():
    st.warning(f"{m} failed: {e}")
if custom_w.abs().sum() > 0:
    res["Custom portfolio"] = custom_w / custom_w.sum()
if not res:
    st.warning("Select at least one optimization method.")
    st.stop()

W = pd.DataFrame(res)  # assets × portfolios
W_disp = W.rename(index=disp_map)
ports = list(W.columns)
CM = color_map(ports)
ACM = color_map(disp_names)
S, mu_v = cov.values, mu.values
daily = prices.pct_change().dropna()
daily_est = daily.loc[prices_est.index[1]:]
bench_daily = bench_px.pct_change().dropna() if bench_px is not None else None
bench_daily_est = bench_daily.reindex(daily_est.index).dropna() if bench_daily is not None else None

stats_rows, real_rows = {}, {}
for p in ports:
    w = W[p].values
    port_r = pd.Series(daily_est.values @ w, index=daily_est.index)
    stats_rows[p] = opt.portfolio_stats(w, mu_v, S, rf, rets, cvar_alpha)
    rm = opt.perf_metrics(port_r, 252, rf)
    if bench_daily_est is not None and len(bench_daily_est) >= 2:
        rm |= opt.relative_metrics(port_r, bench_daily_est, 252)
    real_rows[p] = rm
if bench_daily_est is not None and len(bench_daily_est) >= 2:
    bm_row = opt.perf_metrics(bench_daily_est, 252, rf)
    bm_row |= {"Active Return": 0.0, "Tracking Error": 0.0, "Info Ratio": np.nan}
    real_rows[f"{bench_label} (benchmark)"] = bm_row
stats_df = pd.DataFrame(stats_rows).T
real_df = pd.DataFrame(real_rows).T

# =======================================================================================
# TAB 3 (outputs) — Compliance audit & SAA/TAA Guardrail Diagnostics
# =======================================================================================
with tab_cons:
    st.markdown("---")
    st.markdown(f"#### Constraint compliance audit across portfolios ({u_lbl})")
    p_series = pd.Series(poche_map)
    s_series = pd.Series(sub_map)
    disp_fmt = "{:,.2f} €M" if is_eur else "{:.1%}"
    disp_mult = float(aum_m) if is_eur else 1.0

    W_poche_audit = W.groupby(p_series).sum().reindex(unique_poches).fillna(0.0)
    poche_lim_df = pd.DataFrame(
        {p_name: {"Min": poche_eff_bounds[p_name][0], "Max": poche_eff_bounds[p_name][1]} for p_name in unique_poches}
    ).T
    if cons_mode == "SAA Target ± TAA Band" and poche_saa_target:
        poche_lim_df.insert(0, "SAA Target", pd.Series(poche_saa_target))
    poche_audit = pd.concat([poche_lim_df, W_poche_audit], axis=1) * disp_mult
    st.markdown(f"**Asset Class Allocation vs. Constraints (`Poche SAA`, in {u_lbl})**")
    st.dataframe(poche_audit.style.format(disp_fmt, na_rep="—"), width="stretch")

    W_sub_audit = W.groupby([p_series, s_series]).sum()
    W_sub_audit.index = [f"{p} · {s}" for p, s in W_sub_audit.index]
    sub_keys = [f"{p} · {s}" for p, s in unique_subs]
    sub_lim_df = pd.DataFrame(
        {f"{p} · {s}": {"Min": sub_eff_bounds[(p, s)][0], "Max": sub_eff_bounds[(p, s)][1]} for p, s in unique_subs}
    ).T
    if cons_mode == "SAA Target ± TAA Band" and sub_saa_target:
        sub_lim_df.insert(0, "SAA Target", pd.Series({f"{p} · {s}": v for (p, s), v in sub_saa_target.items()}))
    sub_audit = pd.concat([sub_lim_df, W_sub_audit.reindex(sub_keys).fillna(0.0)], axis=1) * disp_mult
    st.markdown(f"**Sub-Asset Class Allocation vs. Constraints (`Sous-classe`, in {u_lbl})**")
    st.dataframe(sub_audit.style.format(disp_fmt, na_rep="—"), width="stretch")

    st.markdown("#### Mandate Compliance Scorecard")
    score_rows = {}
    v_lo_chk = vol_range[0] / 100.0
    v_hi_chk = vol_range[1] / 100.0
    dd_lim = max_dd_limit / 100.0
    for p in ports:
        ex_vol = float(stats_df.loc[p, "Volatility"])
        hist_dd = float(abs(real_df.loc[p, "Max Drawdown"])) if p in real_df.index else np.nan
        max_f_w = float(W[p].max())
        max_s_w = float(W_sub_audit[p].max()) if len(W_sub_audit) else 0.0
        n_lines = int((W[p] > 0.005).sum())

        ok_vol = (v_lo_chk - 1e-3) <= ex_vol <= (v_hi_chk + 1e-3)
        ok_dd = True if pd.isna(hist_dd) else (hist_dd <= dd_lim + 1e-3)
        ok_fund = max_f_w <= dl.MANDATE_CONSTRAINTS["max_fund"] + 1e-3
        ok_sub = max_s_w <= dl.MANDATE_CONSTRAINTS["max_sub"] + 1e-3
        ok_lines = n_lines >= 10
        all_ok = ok_vol and ok_dd and ok_fund and ok_sub and ok_lines

        score_rows[p] = {
            "Ex-Ante Vol": f"{ex_vol:.2%} {'✅' if ok_vol else '❌'}",
            "Hist. Max DD": f"{hist_dd:.1%} {'✅' if ok_dd else '❌'}" if pd.notna(hist_dd) else "—",
            "Max Fund": f"{max_f_w:.1%} {'✅' if ok_fund else '❌'}",
            "Max Sub-Class": f"{max_s_w:.1%} {'✅' if ok_sub else '❌'}",
            "# Lines (>0.5%)": f"{n_lines} {'✅' if ok_lines else '❌'}",
            "Mandate Status": "✅ PASS" if all_ok else "⚠️ CHECK",
        }
    st.dataframe(pd.DataFrame(score_rows).T, width="stretch")
    st.caption(
        f"Mandate rules checked: Vol ∈ [{v_lo_chk:.0%}, {v_hi_chk:.0%}] · Hist. Max DD ≤ {dd_lim:.0%} · "
        f"Max Fund ≤ {dl.MANDATE_CONSTRAINTS['max_fund']:.0%} (≥ 10 lines) · Max Sub-Class ≤ {dl.MANDATE_CONSTRAINTS['max_sub']:.0%}."
    )

    st.markdown("#### SAA / TAA Guardrail Diagnostics")
    saa_ref = poche_saa_target if len(poche_saa_target) == len(unique_poches) else {p: dl.MANDATE_POCHE_SAA[p] for p in unique_poches if p in dl.MANDATE_POCHE_SAA}
    diag_rows = {}
    for p in ports:
        w_p_col = W_poche_audit[p]
        if saa_ref and set(saa_ref) <= set(w_p_col.index):
            active_shift = 0.5 * sum(abs(float(w_p_col[k]) - saa_ref[k]) for k in saa_ref)
        else:
            active_shift = np.nan
        # Count binding limits hit (within 0.1% of active floor or ceiling)
        bind_cnt = 0
        for p_name, (lo_f, hi_f) in poche_eff_bounds.items():
            if lo_f > base_lo / scale + 1e-6 and abs(float(w_p_col.get(p_name, 0.0)) - lo_f) <= 1e-3:
                bind_cnt += 1
            if hi_f < base_hi / scale - 1e-6 and abs(float(w_p_col.get(p_name, 0.0)) - hi_f) <= 1e-3:
                bind_cnt += 1
        for (p_name, s_name), (lo_f, hi_f) in sub_eff_bounds.items():
            val_s = float(W_sub_audit[p].get(f"{p_name} · {s_name}", 0.0))
            if lo_f > base_lo / scale + 1e-6 and abs(val_s - lo_f) <= 1e-3:
                bind_cnt += 1
            if hi_f < base_hi / scale - 1e-6 and abs(val_s - hi_f) <= 1e-3:
                bind_cnt += 1
        for idx_f, (lo_f, hi_f) in enumerate(asset_bounds):
            val_f = float(W[p].iloc[idx_f])
            if lo_f > 1e-6 and abs(val_f - lo_f) <= 1e-3:
                bind_cnt += 1
            if hi_f < 1.0 - 1e-6 and abs(val_f - hi_f) <= 1e-3:
                bind_cnt += 1
        eq_tot = float(w_p_col.get("Equity", 0.0))
        eq_subs = [float(W_sub_audit[p].get(f"Equity · {s_name}", 0.0)) for p_name, s_name in unique_subs if p_name == "Equity"]
        max_eq_share = (max(eq_subs) / eq_tot) if (eq_tot > 1e-6 and eq_subs) else np.nan
        diag_rows[p] = {
            f"Active Shift vs. SAA (€M)": active_shift * aum_m if pd.notna(active_shift) else np.nan,
            "Active Shift vs. SAA (%)": active_shift,
            "Binding Limits Hit": int(bind_cnt),
            "Max Intra-Equity Sub-Class Share": max_eq_share,
        }
    diag_df = pd.DataFrame(diag_rows).T
    diag_df["Binding Limits Hit"] = diag_df["Binding Limits Hit"].astype(int)
    st.dataframe(
        diag_df.style.format({
            "Active Shift vs. SAA (€M)": "{:,.2f} €M",
            "Active Shift vs. SAA (%)": "{:.1%}",
            "Binding Limits Hit": "{:.0f}",
            "Max Intra-Equity Sub-Class Share": "{:.1%}",
        }, na_rep="—"),
        width="stretch",
    )
    st.caption(
        "Watch out for **Binding Limits Hit** (corner solutions where optimizers pin assets against your caps) "
        "and **Max Intra-Equity Sub-Class Share** (hidden concentration inside a wide Equity TAA band)."
    )

# =======================================================================================
# TAB 1 — Data explorer
# =======================================================================================
with tab_data:
    k = st.columns(5)
    k[0].metric("Assets", n)
    k[1].metric("Daily observations", f"{len(prices):,}")
    k[2].metric(f"{freq} obs. (estimation)", f"{len(rets):,}")
    k[3].metric("Years of history", f"{(prices.index[-1] - prices.index[0]).days / 365.25:.1f}")
    k[4].metric("Benchmark", bench_label if bench_px is not None else "—")

    if bench_mode == "Composite SAA (ETFs)" and bench_px is not None:
        with st.expander(f"Composite benchmark details — {bench_label} ({bench_reb} rebalancing)", expanded=False):
            bm_disp = bm_df.copy()
            bm_disp["Status"] = [
                "OK" if str(t).strip().upper() in raw.columns else "Missing"
                for t in bm_disp["Ticker"]
            ]
            c_b1, c_b2 = st.columns([2, 1])
            c_b1.dataframe(bm_disp, hide_index=True, width="stretch")
            bm_m = opt.perf_metrics(bench_px.pct_change().dropna(), 252, rf)
            with c_b2:
                m_row1 = st.columns(2)
                m_row1[0].metric("CAGR", PCT(bm_m["CAGR"]))
                m_row1[1].metric("Volatility", PCT(bm_m["Volatility"]))
                m_row2 = st.columns(2)
                m_row2[0].metric("Sharpe", f"{bm_m['Sharpe']:.2f}")
                m_row2[1].metric("Max Drawdown", PCT(bm_m["Max Drawdown"]))

    c1, c2 = st.columns([3, 1])
    logy = c2.toggle("Log scale", value=False)
    norm = prices / prices.iloc[0] * 100
    fig = px.line(norm.rename(columns=disp_map), labels={"value": "Growth of 100", "index": "", "variable": "Asset"},
                  title="Total-return growth of 100 (adjusted prices)", color_discrete_map=ACM, log_y=logy)
    if bench_px is not None and (bench_mode == "Composite SAA (ETFs)" or benchmark not in tickers):
        fig.add_scatter(x=bench_px.index, y=bench_px / bench_px.iloc[0] * 100, name=f"{bench_label} (bench)",
                        line=dict(color="black", dash="dot", width=2.5))
    show(fig, 460)

    st.markdown("#### Asset statistics (full common history, daily data)")
    a_stats = pd.DataFrame({t: opt.perf_metrics(daily[t], 252, rf) for t in tickers}).T
    if bench_px is not None:
        a_stats.insert(0, "Beta", opt.market_betas(daily, bench_px.pct_change().dropna()))
    if any(dl.saa_poche(t) for t in tickers):
        a_stats.insert(0, "Sous-classe", [dl.saa_sub(t) or "—" for t in tickers])
        a_stats.insert(0, "Poche SAA", [dl.saa_poche(t) or "—" for t in tickers])
    a_stats.index = disp_names
    pct_cols = ["CAGR", "Volatility", "Max Drawdown", "VaR 95%", "CVaR 95%"]
    st.dataframe(a_stats.style.format({**{c: "{:.2%}" for c in pct_cols},
                                       **{c: "{:.2f}" for c in ["Sharpe", "Sortino", "Calmar", "Skew",
                                                                 "Excess Kurtosis", "Beta"] if c in a_stats}}),
                 width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        corr_d = rets.corr().rename(index=disp_map, columns=disp_map)
        fig = px.imshow(corr_d, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title=f"Correlation matrix ({freq.lower()} returns, estimation window)", aspect="auto")
        show(fig, 480)
    with c2:
        rv_win = st.select_slider("Rolling-volatility window (days)", [21, 63, 126, 252], value=63)
        rv = daily.rolling(rv_win).std() * np.sqrt(252)
        fig = px.line(rv.rename(columns=disp_map), title=f"Rolling {rv_win}-day annualised volatility",
                      labels={"value": "Volatility", "index": "", "variable": "Asset"}, color_discrete_map=ACM)
        fig.update_yaxes(tickformat=".0%")
        show(fig, 430)

    c1, c2 = st.columns([1, 3])
    a_sel = c1.selectbox("Return distribution of", tickers, format_func=lambda t: disp_map[t])
    r_sel = rets[a_sel]
    jb = stats.jarque_bera(r_sel)
    c1.metric("Skewness", f"{r_sel.skew():.2f}")
    c1.metric("Excess kurtosis", f"{r_sel.kurt():.2f}")
    c1.metric("Jarque-Bera p-value", f"{jb.pvalue:.3g}", help="p < 0.05 ⇒ reject normality")
    with c2:
        fig = px.histogram(r_sel, nbins=80, histnorm="probability density", opacity=0.75,
                           title=f"{disp_map[a_sel]}: {freq.lower()} returns vs. fitted normal")
        xs = np.linspace(r_sel.min(), r_sel.max(), 300)
        fig.add_scatter(x=xs, y=stats.norm.pdf(xs, r_sel.mean(), r_sel.std()), name="Normal", line=dict(color="red"))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(tickformat=".1%")
        show(fig, 380)

# =======================================================================================
# TAB 2 — Assumptions (visuals)
# =======================================================================================
with tab_assump:
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_scatter(x=sig_est, y=mu_est.values, mode="markers+text", text=disp_names, name="Estimated",
                        textposition="top center", marker=dict(size=10, color="#9ca3af"))
        fig.add_scatter(x=sig_user, y=mu.values, mode="markers", name="Your assumptions",
                        marker=dict(size=12, color="#1f5aa6", symbol="diamond"))
        for i in range(n):
            if abs(sig_user[i] - sig_est[i]) > 1e-6 or abs(mu.values[i] - mu_est.values[i]) > 1e-6:
                fig.add_annotation(x=sig_user[i], y=mu.values[i], ax=sig_est[i], ay=mu_est.values[i],
                                   xref="x", yref="y", axref="x", ayref="y", arrowhead=2, arrowcolor="#1f5aa6")
        fig.update_layout(title="Risk / return assumptions", xaxis_title="Volatility (σ)",
                          yaxis_title="Expected return (μ)")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        show(fig, 450)
    with c2:
        fig = px.imshow(corr_est.rename(index=disp_map, columns=disp_map), text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, aspect="auto", title=f"Correlation implied by the {cov_method}")
        show(fig, 450)
    with st.expander("Annualised covariance matrix used by the optimizers"):
        st.dataframe(cov.rename(index=disp_map, columns=disp_map).style.format("{:.4f}"), width="stretch")
    if cov_method != "Sample covariance":
        samp = opt.estimate_cov(rets, "Sample covariance", periods)
        cn_s, cn_e = np.linalg.cond(samp.values), np.linalg.cond(cov_est.values)
        st.info(f"Condition number — sample covariance: **{cn_s:,.0f}** vs. {cov_method}: **{cn_e:,.0f}**. "
                "Lower = better-conditioned matrix = more stable optimal weights.")

# =======================================================================================
# TAB 4 — Optimal portfolios
# =======================================================================================
with tab_opt:
    hl = st.selectbox("Highlight portfolio", ports, index=ports.index(opt.M_MSR) if opt.M_MSR in ports else 0)
    s = stats_df.loc[hl]
    k = st.columns(6)
    k[0].metric("Expected return", PCT(s["Exp. Return"]))
    k[1].metric("Volatility", PCT(s["Volatility"]))
    k[2].metric("Sharpe ratio", f"{s['Sharpe']:.2f}")
    k[3].metric("Diversification ratio", f"{s['Div. Ratio']:.2f}")
    k[4].metric("Effective # assets", f"{s['Eff. N (1/HHI)']:.1f}")
    k[5].metric(f"CVaR {cvar_alpha:.0%} ({freq.lower()})", PCT(s["CVaR (period)"]))

    c1, c2 = st.columns([2, 1])
    with c1:
        long = W_disp.reset_index(names="Asset").melt(id_vars="Asset", var_name="Portfolio", value_name="Weight")
        fig = px.bar(long, x="Portfolio", y="Weight", color="Asset", color_discrete_map=ACM,
                     title="Portfolio composition by method")
        fig.update_layout(barmode="relative", xaxis_tickangle=-30)
        fig.update_yaxes(tickformat=".0%")
        show(fig, 500)
    with c2:
        wh = W_disp[hl]
        if (wh >= -1e-9).all():
            fig = px.pie(values=wh[wh > 1e-4], names=wh[wh > 1e-4].index, hole=0.5, title=hl,
                         color=wh[wh > 1e-4].index, color_discrete_map=ACM)
            fig.update_traces(textinfo="label+percent")
        else:
            fig = px.bar(wh.sort_values(), orientation="h", title=hl)
            fig.update_xaxes(tickformat=".0%")
            fig.update_layout(showlegend=False)
        show(fig, 500)

    fig = px.imshow(W_disp.T * 100, text_auto=".1f", aspect="auto", color_continuous_scale="Blues" if lb >= 0 else "RdBu",
                    labels=dict(color="Weight %"), title="Weights heat-map (%)")
    show(fig, 120 + 38 * len(ports))

    if any(dl.saa_poche(t) for t in tickers):
        poche_s = pd.Series({t: dl.saa_poche(t) or "Other" for t in tickers})
        W_poche = W.groupby(poche_s).sum()
        long_p = W_poche.reset_index(names="Poche SAA").melt(id_vars="Poche SAA", var_name="Portfolio", value_name="Weight")
        fig = px.bar(long_p, x="Portfolio", y="Weight", color="Poche SAA",
                     title="Allocation by Poche SAA (Equity / Fixed Income / Alternatives)")
        fig.update_layout(barmode="relative", xaxis_tickangle=-30)
        fig.update_yaxes(tickformat=".0%")
        show(fig, 420)

        with st.expander("Allocation by Sous-classe", expanded=False):
            sub_s = pd.Series({t: dl.asset_sub(t) for t in tickers})
            W_sub = W.groupby(sub_s).sum()
            long_s = W_sub.reset_index(names="Sous-classe").melt(id_vars="Sous-classe", var_name="Portfolio", value_name="Weight")
            fig = px.bar(long_s, x="Portfolio", y="Weight", color="Sous-classe",
                         title="Allocation by Sub-Asset Class (Sous-classe)")
            fig.update_layout(barmode="relative", xaxis_tickangle=-30)
            fig.update_yaxes(tickformat=".0%")
            show(fig, 440)

    st.markdown("#### Ex-ante characteristics (based on your μ, Σ)")
    fam = pd.Series({p: opt.METHOD_FAMILY.get(p, "User") for p in ports}, name="Family")
    st.dataframe(pd.concat([fam, stats_df], axis=1).style.format(
        {"Exp. Return": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}", "Div. Ratio": "{:.2f}",
         "Eff. N (1/HHI)": "{:.1f}", "Max Weight": "{:.1%}", "Gross Leverage": "{:.2f}",
         "VaR (period)": "{:.2%}", "CVaR (period)": "{:.2%}"}).highlight_max(
        subset=["Sharpe", "Div. Ratio", "Eff. N (1/HHI)"], color="#c7e9c0").highlight_min(
        subset=["Volatility", "CVaR (period)"], color="#c7e9c0"), width="stretch")

    st.markdown("#### In-sample historical performance (estimation window, daily rebalanced)")
    st.caption("⚠️ Look-ahead bias: weights were optimized on this same data. See the **Backtest** tab for "
               "honest out-of-sample results.")
    real_pct = [c for c in ["CAGR", "Volatility", "Max Drawdown", "VaR 95%", "CVaR 95%", "Active Return", "Tracking Error"] if c in real_df.columns]
    real_num = [c for c in ["Sharpe", "Sortino", "Calmar", "Info Ratio", "Skew", "Excess Kurtosis"] if c in real_df.columns]
    st.dataframe(real_df.style.format({c: "{:.2%}" for c in real_pct} | {c: "{:.2f}" for c in real_num}),
                 width="stretch")
    cum = pd.DataFrame({p: (1 + daily_est.values @ W[p].values).cumprod() for p in ports}, index=daily_est.index)
    fig = px.line(cum * 100, color_discrete_map=CM, title="In-sample growth of 100",
                  labels={"value": "Value", "index": "", "variable": "Portfolio"})
    if bench_daily_est is not None and len(bench_daily_est) >= 2:
        fig.add_scatter(x=bench_daily_est.index, y=(1 + bench_daily_est).cumprod() * 100,
                        name=f"{bench_label} (benchmark)", line=dict(color="black", dash="dot", width=2.5))
    show(fig, 420)

    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download weights (CSV)", W.to_csv().encode(), "optimal_weights.csv", "text/csv")
    d2.download_button("⬇️ Download statistics (CSV)", pd.concat([stats_df, real_df.add_prefix("Hist. ")], axis=1)
                       .to_csv().encode(), "portfolio_statistics.csv", "text/csv")

    with st.expander(f"💶 Portfolio allocations in €M (AUM = €{aum_m:,.1f}M)", expanded=False):
        W_eur = (W_disp * float(aum_m)).round(2)
        st.dataframe(W_eur.style.format("€{:,.2f}M"), width="stretch")
        st.download_button(
            "⬇️ Download allocations in €M (CSV)",
            W_eur.to_csv().encode(),
            "optimal_allocations_eur_m.csv",
            "text/csv",
        )

# =======================================================================================
# TAB 5 — Efficient frontier
# =======================================================================================


@st.cache_data(show_spinner=False)
def frontier_cached(mu_a: np.ndarray, S_a: np.ndarray, bounds_t: tuple, A_ub_a: np.ndarray | None,
                    b_ub_a: np.ndarray | None, npts: int):
    return opt.efficient_frontier(mu_a, S_a, list(bounds_t), npts, A_ub=A_ub_a, b_ub=b_ub_a)


with tab_ef:
    o = st.columns(5)
    show_rand = o[0].toggle("Random portfolios", True)
    show_cml = o[1].toggle("Capital Market Line", True)
    show_an = o[2].toggle("Unconstrained frontier", True, help="Closed-form Markowitz frontier, unlimited shorting")
    show_lo = o[3].toggle("Long-only frontier", allow_short, help="Compare with long-only (0–100%) constraint")
    npts = o[4].slider("Frontier points", 15, 80, 40, 5)

    with st.spinner("Tracing the efficient frontier…"):
        ef = frontier_cached(mu_v, S, asset_bounds, A_ub, b_ub, npts)
    w_tan = opt.max_sharpe(mu_v, S, rf, list(asset_bounds), A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max_eff)
    r_tan, v_tan = w_tan @ mu_v, np.sqrt(w_tan @ S @ w_tan)

    fig = go.Figure()
    if enforce_vol:
        fig.add_vrect(
            x0=vol_range[0] / 100.0,
            x1=vol_range[1] / 100.0,
            fillcolor="rgba(16, 185, 129, 0.10)",
            line_width=1,
            line_dash="dash",
            line_color="#10b981",
            annotation_text=f"Target Vol ({vol_range[0]:.0f}–{vol_range[1]:.0f}%)",
            annotation_position="top left",
        )
    if show_rand:
        rr, rv_ = opt.random_portfolios(mu_v, S)
        fig.add_scatter(x=rv_, y=rr, mode="markers", name="Random long-only portfolios",
                        marker=dict(size=4, color=(rr - rf) / rv_, colorscale="Viridis", opacity=0.45,
                                    colorbar=dict(title="Sharpe", x=1.02)), hoverinfo="skip")
    if show_an:
        rg = np.linspace(min(mu_v.min(), 0), mu_v.max() * 1.3, 200)
        fig.add_scatter(x=opt.analytic_frontier(mu_v, S, rg), y=rg, mode="lines", name="Unconstrained (analytic)",
                        line=dict(color="#9ca3af", dash="dash"))
    if show_lo:
        ef_lo = frontier_cached(mu_v, S, tuple([(0.0, 1.0)] * n), None, None, npts)
        fig.add_scatter(x=ef_lo.vol, y=ef_lo.ret, mode="lines", name="Long-only frontier",
                        line=dict(color="#f59e0b", width=2))
    fig.add_scatter(x=ef.vol, y=ef.ret, mode="lines", name="Efficient frontier (your constraints)",
                    line=dict(color="#0f2b5b", width=4))
    if show_cml and r_tan > rf:
        xs = np.linspace(0, max(ef.vol.max(), v_tan) * 1.15, 50)
        fig.add_scatter(x=xs, y=rf + (r_tan - rf) / v_tan * xs, mode="lines", name="Capital Market Line",
                        line=dict(color="#dc2626", dash="dot"))
    fig.add_scatter(x=np.sqrt(np.diag(S)), y=mu_v, mode="markers+text", text=disp_names, textposition="top center",
                    name="Individual assets", marker=dict(size=9, color="#374151", symbol="square"))
    for p in ports:
        st_ = stats_df.loc[p]
        fig.add_scatter(x=[st_["Volatility"]], y=[st_["Exp. Return"]], mode="markers", name=p,
                        marker=dict(size=16, color=CM[p], symbol="star", line=dict(width=1, color="black")))
    if bench_daily_est is not None and len(bench_daily_est) >= 2:
        bm_ef = opt.perf_metrics(bench_daily_est, 252, rf)
        fig.add_scatter(x=[bm_ef["Volatility"]], y=[bm_ef["CAGR"]], mode="markers", name=f"{bench_label} (hist.)",
                        marker=dict(size=15, color="black", symbol="diamond", line=dict(width=1.5, color="white")))
    fig.update_layout(title="Mean-variance space", xaxis_title="Volatility (σ, annualised)",
                      yaxis_title="Expected return (μ, annualised)", legend=dict(font=dict(size=10)))
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(tickformat=".0%")
    show(fig, 650)
    st.caption("Stars = portfolios from each method plotted with *your* μ and Σ. Only mean-variance methods sit on "
               "the frontier by construction; risk-based methods deliberately ignore μ and lie inside it.")

    wf = pd.DataFrame(np.vstack(ef.w.values), columns=disp_names)
    wf["Volatility"] = ef.vol.values
    fig = px.area(wf.melt(id_vars="Volatility", var_name="Asset", value_name="Weight"), x="Volatility", y="Weight",
                  color="Asset", color_discrete_map=ACM, title="Transition map — weights along the efficient frontier")
    fig.update_xaxes(tickformat=".1%")
    fig.update_yaxes(tickformat=".0%")
    show(fig, 420)

# =======================================================================================
# TAB 6 — Risk decomposition
# =======================================================================================
with tab_risk:
    rc_all = pd.DataFrame({p: opt.risk_contributions(W[p].values, S)["pct_RC"].values for p in ports}, index=disp_names)
    long = rc_all.reset_index(names="Asset").melt(id_vars="Asset", var_name="Portfolio", value_name="Risk share")
    fig = px.bar(long, x="Portfolio", y="Risk share", color="Asset", color_discrete_map=ACM,
                 title="Percentage contribution to portfolio volatility (Euler decomposition)")
    fig.update_layout(barmode="relative", xaxis_tickangle=-30)
    fig.update_yaxes(tickformat=".0%")
    show(fig, 480)

    c1, c2 = st.columns([1, 1])
    with c1:
        p_sel = st.selectbox("Portfolio to decompose", ports, index=ports.index(opt.M_ERC) if opt.M_ERC in ports else 0)
        rc = opt.risk_contributions(W[p_sel].values, S)
        rc.index = disp_names
        d = rc[["weight", "pct_RC"]].rename(columns={"weight": "Capital weight", "pct_RC": "Risk contribution"})
        fig = px.bar(d.reset_index(names="Asset").melt(id_vars="Asset"), x="Asset", y="value", color="variable",
                     barmode="group", title=f"{p_sel}: capital vs. risk allocation",
                     color_discrete_sequence=["#1f5aa6", "#dc2626"])
        fig.update_yaxes(tickformat=".0%", title="")
        show(fig, 420)
        st.dataframe(rc.rename(columns={"weight": "Weight", "MRC": "Marginal RC", "RC": "Risk contrib. (σ)",
                                        "pct_RC": "% of risk"}).style.format(
            {"Weight": "{:.2%}", "Marginal RC": "{:.4f}", "Risk contrib. (σ)": "{:.4f}", "% of risk": "{:.2%}"}),
            width="stretch")
    with c2:
        link, dist = opt.hrp_linkage(S, hrp_link)
        fig = ff.create_dendrogram(dist, labels=disp_names, distfun=lambda D: squareform(D, checks=False),
                                   linkagefun=lambda d: linkage(d, method=hrp_link))
        fig.update_layout(title=f"HRP hierarchical tree ({hrp_link} linkage, d = √(½(1−ρ)))", showlegend=False)
        show(fig, 380)
        order = [tickers[i] for i in leaves_list(link)]
        fig = px.imshow(corr_est.loc[order, order].rename(index=disp_map, columns=disp_map),
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                        title="Quasi-diagonalised correlation matrix (HRP order)")
        show(fig, 420)

# =======================================================================================
# TAB 7 — Black-Litterman (outputs)
# =======================================================================================
with tab_bl:
    pi, mu_bl, cov_bl = opt.black_litterman(S, w_mkt, bl_delta, bl_tau, cfg["bl_P"], cfg["bl_Q"], cfg["bl_conf"])
    w_bl = opt.max_utility(mu_bl, S, bl_delta, list(asset_bounds), A_ub=A_ub, b_ub=b_ub)
    st.markdown("**Active views:** " + (" · ".join(view_labels) if view_labels else "_none – posterior = prior π_"))
    c1, c2 = st.columns(2)
    with c1:
        rdf = pd.DataFrame({"Historical / your μ": mu_v, "Equilibrium π (prior)": pi, "BL posterior μ": mu_bl},
                           index=disp_names)
        fig = px.bar(rdf.reset_index(names="Asset").melt(id_vars="Asset"), x="Asset", y="value", color="variable",
                     barmode="group", title="Expected returns: sample vs. prior vs. posterior",
                     color_discrete_sequence=["#9ca3af", "#f59e0b", "#1f5aa6"])
        fig.update_yaxes(tickformat=".1%", title="")
        show(fig, 430)
    with c2:
        wdf = pd.DataFrame({"Market (prior) weights": w_mkt, "Black-Litterman weights": w_bl}, index=disp_names)
        if opt.M_MSR in W:
            wdf["Max Sharpe (sample μ)"] = W[opt.M_MSR].values
        fig = px.bar(wdf.reset_index(names="Asset").melt(id_vars="Asset"), x="Asset", y="value", color="variable",
                     barmode="group", title="Weights: prior vs. BL vs. classical Markowitz",
                     color_discrete_sequence=["#f59e0b", "#1f5aa6", "#9ca3af"])
        fig.update_yaxes(tickformat=".0%", title="")
        show(fig, 430)
    st.dataframe(pd.concat([rdf, wdf], axis=1).style.format("{:.2%}"), width="stretch")
    with st.expander("Black-Litterman formulas"):
        st.latex(r"\pi = \delta\,\Sigma\,w_{mkt}")
        st.latex(r"\mu_{BL} = \left[(\tau\Sigma)^{-1} + P^\top\Omega^{-1}P\right]^{-1}"
                 r"\left[(\tau\Sigma)^{-1}\pi + P^\top\Omega^{-1}Q\right]")
        st.latex(r"\Omega_{kk} = \left(\tfrac{1}{c_k}-1\right) p_k\,\tau\Sigma\,p_k^\top \quad (c_k = \text{confidence})")
        st.latex(r"w_{BL} = \arg\max_w \; w^\top\mu_{BL} - \tfrac{\delta}{2} w^\top\Sigma w \;\; \text{s.t. constraints}")
        st.markdown("With no views and no binding constraints, w_BL = w_mkt: the investor holds the market.")

# =======================================================================================
# TAB 8 — Sensitivity
# =======================================================================================
with tab_sens:
    st.subheader("How fragile are the optimal weights?")
    st.markdown("Mean-variance optimizers are *error maximizers* (Michaud, 1989): small changes in μ produce large "
                "changes in weights. Shock one asset's expected return and see how each method reacts.")
    c1, c2 = st.columns([1, 3])
    with c1:
        shock_asset = st.selectbox("Asset to shock", tickers, format_func=lambda t: disp_map[t])
        shock = st.slider("Shock to μ (percentage points)", -5.0, 5.0, 1.0, 0.25) / 100
        sens_method = st.selectbox("Method to inspect", [m for m in opt.METHODS if m in W.columns] or opt.METHODS,
                                   index=0)

    @st.cache_data(show_spinner=False)
    def shocked_weights(methods_t, mu_s, cov_df, rets_df, c, asset, dmu):
        m2 = mu_s.copy()
        m2[asset] += dmu
        return run_all(methods_t, m2, cov_df, rets_df, c)[0]

    with st.spinner("Re-optimizing with shocked μ…"):
        res_sh = shocked_weights(tuple(m for m in methods), mu, cov, rets, static_cfg, shock_asset, shock)
    turn = pd.Series({m: 0.5 * np.abs(res_sh[m].values - W[m].values).sum() for m in res_sh}).sort_values()
    with c2:
        if sens_method in res_sh:
            cmp_ = pd.DataFrame(
                {"Base": W_disp[sens_method], f"μ({disp_map[shock_asset]}) {shock * 100:+.2f}pp": res_sh[sens_method].rename(index=disp_map)}
            )
            fig = px.bar(cmp_.reset_index(names="Asset").melt(id_vars="Asset"), x="Asset", y="value",
                         color="variable", barmode="group", title=f"{sens_method}: base vs. shocked weights",
                         color_discrete_sequence=["#9ca3af", "#1f5aa6"])
            fig.update_yaxes(tickformat=".0%", title="")
            show(fig, 400)
    fig = px.bar(turn, orientation="h", title=f"One-way turnover caused by a {shock * 100:+.2f}pp shock to μ({disp_map[shock_asset]})",
                 color=turn.index, color_discrete_map=CM)
    fig.update_layout(showlegend=False, xaxis_title="Turnover", yaxis_title="")
    fig.update_xaxes(tickformat=".0%")
    show(fig, 120 + 32 * len(turn))

    st.markdown("#### Risk-aversion sweep (mean-variance utility)")
    lams = np.geomspace(0.5, 50, 30)
    sweep = pd.DataFrame([opt.max_utility(mu_v, S, l_, list(asset_bounds), A_ub=A_ub, b_ub=b_ub) for l_ in lams], columns=disp_names)
    sweep["λ"] = lams
    fig = px.area(sweep.melt(id_vars="λ", var_name="Asset", value_name="Weight"), x="λ", y="Weight", color="Asset",
                  color_discrete_map=ACM, log_x=True, title="Optimal weights as a function of risk aversion λ")
    fig.update_yaxes(tickformat=".0%")
    show(fig, 420)

# =======================================================================================
# TAB 9 — Backtest
# =======================================================================================


@st.cache_data(show_spinner=False)
def backtest_cached(prices_df, methods_t, c, lookback, reb, tc):
    return opt.walk_forward(prices_df, list(methods_t), c, lookback, reb, tc)


with tab_bt:
    st.subheader("Walk-forward (out-of-sample) backtest")
    st.markdown("At every rebalance date the estimators and optimizers are re-run using **only the trailing "
                "look-back window**, then the portfolio is held (weights drift) until the next rebalance. "
                "Transaction costs are charged on turnover. Uses the sidebar estimation settings and the "
                "**Constraints** tab limits (manual μ/σ overrides are *not* used — they are not known historically).")
    max_lb = max(7, int(len(daily) / 21) - 6)
    with st.form("bt_form"):
        f = st.columns(4)
        lb_m = f[0].slider("Look-back (months)", 6, min(120, max_lb), min(36, max_lb))
        reb = f[1].selectbox("Rebalancing", ["Monthly", "Quarterly", "Annually"], index=1)
        tc = f[2].number_input("Transaction cost (bps)", 0.0, 200.0, 10.0, 1.0)
        bt_methods = f[3].multiselect("Methods", opt.METHODS,
                                      default=[m for m in methods if m != opt.M_RES] or opt.METHODS[:4])
        go_bt = st.form_submit_button("▶ Run backtest", type="primary")
    bt_cfg = {**static_cfg, "bench_prices": bench_px}
    lin_sig = (A_ub.tobytes(), b_ub.tobytes()) if A_ub is not None else None
    sig_bt = (tuple(tickers), str(prices.index[0]), str(prices.index[-1]), tuple(bt_methods), lb_m, reb, tc,
              bench_label, lin_sig, str(sorted((k, str(v)) for k, v in static_cfg.items() if k not in {"lin_A", "lin_b"})))
    if go_bt:
        if not bt_methods:
            st.warning("Pick at least one method.")
        else:
            with st.spinner("Running walk-forward backtest (re-optimizing at every rebalance)…"):
                try:
                    ss.bt = (sig_bt, backtest_cached(prices, tuple(bt_methods), bt_cfg, lb_m * 21, reb, tc))
                except Exception as exc:
                    st.error(f"Backtest failed: {exc}")
    if "bt" in ss:
        sig_old, (bt_ret, bt_to, bt_w) = ss.bt
        if sig_old != sig_bt:
            st.info("Settings changed since the last run — click **Run backtest** to refresh.")
        cols_bt = list(bt_ret.columns)
        bcm = color_map(cols_bt)
        growth = (1 + bt_ret).cumprod() * 100
        ddf = pd.DataFrame({c: opt.drawdown(bt_ret[c]) for c in cols_bt})
        br = None
        if bench_px is not None:
            br = bench_px.pct_change().reindex(bt_ret.index).fillna(0)
            bm_bt_name = f"{bench_label} (benchmark)"
            growth[bm_bt_name] = (1 + br).cumprod() * 100
            ddf[bm_bt_name] = opt.drawdown(br)
            bcm[bm_bt_name] = "black"
        fig = px.line(growth, color_discrete_map=bcm, title="Out-of-sample growth of 100 (net of costs)",
                      labels={"value": "Value", "index": "", "variable": ""})
        show(fig, 480)
        fig = px.line(ddf, color_discrete_map=bcm, title="Drawdowns", labels={"value": "", "index": "", "variable": ""})
        fig.update_yaxes(tickformat=".0%")
        show(fig, 340)
        met_rows = {}
        for c in cols_bt:
            mr = opt.perf_metrics(bt_ret[c], 252, rf) | {"Avg. turnover / rebalance": bt_to[c]}
            if br is not None:
                mr |= opt.relative_metrics(bt_ret[c], br, 252)
            met_rows[c] = mr
        if br is not None:
            bm_met = opt.perf_metrics(br, 252, rf) | {"Avg. turnover / rebalance": 0.0}
            bm_met |= {"Active Return": 0.0, "Tracking Error": 0.0, "Info Ratio": np.nan}
            met_rows[bm_bt_name] = bm_met
        met = pd.DataFrame(met_rows).T
        bt_pct = [c for c in ["CAGR", "Volatility", "Max Drawdown", "VaR 95%", "CVaR 95%", "Avg. turnover / rebalance", "Active Return", "Tracking Error"] if c in met.columns]
        bt_num = [c for c in ["Sharpe", "Sortino", "Calmar", "Info Ratio", "Skew", "Excess Kurtosis"] if c in met.columns]
        st.dataframe(met.sort_values("Sharpe", ascending=False).style.format(
            {c: "{:.2%}" for c in bt_pct} | {c: "{:.2f}" for c in bt_num}).highlight_max(
            subset=["Sharpe", "Sortino", "Calmar"], color="#c7e9c0"), width="stretch")
        c1, c2 = st.columns([1, 3])
        wm = c1.selectbox("Weights history of", cols_bt)
        roll_win = c1.select_slider("Rolling Sharpe window (days)", [126, 252, 504], value=252)
        fig = px.area(bt_w[wm].rename(columns=disp_map), color_discrete_map=ACM, title=f"{wm}: weights at each rebalance",
                      labels={"value": "Weight", "index": "", "variable": "Asset"})
        fig.update_yaxes(tickformat=".0%")
        with c2:
            show(fig, 380)
        rs = (bt_ret.rolling(roll_win).mean() * 252 - rf) / (bt_ret.rolling(roll_win).std() * np.sqrt(252))
        fig = px.line(rs, color_discrete_map=bcm, title=f"Rolling {roll_win}-day Sharpe ratio",
                      labels={"value": "Sharpe", "index": "", "variable": ""})
        show(fig, 360)
        st.download_button("⬇️ Download backtest returns (CSV)", bt_ret.to_csv().encode(), "backtest_returns.csv")
    else:
        st.info("Configure the backtest and press **Run backtest**.")

# =======================================================================================
# TAB 10 — Methodology
# =======================================================================================
with tab_meth:
    st.subheader("Methodology & formulas")
    st.markdown(r"""
**Notation.** $w$ weights, $\mu$ expected returns, $\Sigma$ covariance, $r_f$ risk-free rate, $\sigma_i$ asset
volatility. All methods impose full investment $\mathbf 1^\top w = 1$ and box constraints $l \le w_i \le u$
(from the sidebar) unless stated otherwise.

---
### 1. Heuristic allocations
| Method | Rule | Uses μ? | Uses Σ? |
|---|---|---|---|
| **Equal weight (1/N)** | $w_i = 1/N$ — hard to beat out-of-sample (DeMiguel, Garlappi & Uppal, 2009) | ✗ | ✗ |
| **Inverse volatility** | $w_i \propto 1/\sigma_i$ — risk parity if all correlations are equal | ✗ | diag only |

### 2. Mean-variance (Markowitz, 1952)
* **Global Minimum Variance:** $\min_w w^\top\Sigma w$ — the only frontier portfolio independent of μ.
* **Maximum Sharpe (tangency):** $\max_w \dfrac{w^\top\mu - r_f}{\sqrt{w^\top\Sigma w}}$ — the risky portfolio on the CML (Tobin separation).
* **Target return:** $\min_w w^\top\Sigma w \;\text{s.t.}\; w^\top\mu = \mu^*$ — traces the efficient frontier.
* **Risk aversion (quadratic utility):** $\max_w w^\top\mu - \tfrac{\lambda}{2}w^\top\Sigma w$.
* **Unconstrained frontier (analytic):** $\sigma^2(\mu^*) = \dfrac{C\mu^{*2} - 2A\mu^* + B}{BC - A^2}$ with
  $A = \mathbf 1^\top\Sigma^{-1}\mu,\; B = \mu^\top\Sigma^{-1}\mu,\; C = \mathbf 1^\top\Sigma^{-1}\mathbf 1$.

### 3. Risk-based allocation
* **Risk parity / Equal Risk Contribution** (Maillard, Roncalli & Teïletche, 2010). Risk contribution
  $RC_i = w_i\,(\Sigma w)_i / \sigma_p$ (Euler: $\sum_i RC_i = \sigma_p$). ERC sets $RC_i = \sigma_p/N$,
  solved via Spinu (2013): $\min_y \tfrac12 y^\top\Sigma y - \sum_i b_i\ln y_i$, $w = y/\mathbf 1^\top y$.
* **Maximum diversification** (Choueifaty & Coignard, 2008): $\max_w \dfrac{w^\top\sigma}{\sqrt{w^\top\Sigma w}}$ (diversification ratio).
* **Hierarchical Risk Parity** (López de Prado, 2016): (i) cluster assets with distance
  $d_{ij}=\sqrt{\tfrac12(1-\rho_{ij})}$, (ii) quasi-diagonalise Σ, (iii) recursive bisection splitting capital
  $\alpha = 1 - \tfrac{V_1}{V_1+V_2}$ between sub-clusters. No matrix inversion ⇒ robust to ill-conditioned Σ.

### 4. Tail-risk optimization
* **Minimum CVaR** (Rockafellar & Uryasev, 2000), linear program on $T$ historical scenarios $r_t$:
  $\min_{w,\zeta,u}\; \zeta + \dfrac{1}{(1-\alpha)T}\sum_t u_t \;\; \text{s.t.}\; u_t \ge -r_t^\top w - \zeta,\; u_t\ge 0$.
  Scenarios are re-centred on your μ assumptions. Captures skewness and fat tails ignored by variance.

### 5. Bayesian — Black-Litterman (1992)
Combines market-implied equilibrium returns $\pi = \delta\Sigma w_{mkt}$ with investor views $Pμ = Q + \varepsilon$,
$\varepsilon\sim N(0,\Omega)$. Posterior mean shown in the Black-Litterman tab; weights from quadratic utility with δ.

### 6. Robust — Resampled efficiency (Michaud, 1998)
Simulate $K$ return samples of length $T$ from $N(\hat\mu,\hat\Sigma)$, re-estimate inputs, compute the max-Sharpe
portfolio for each, and average the weights. Averaging over estimation error produces smoother, more diversified portfolios.

---
### Estimators
* **Expected returns:** arithmetic mean, geometric (CAGR), EWMA, **James-Stein** shrinkage toward the grand mean
  (Jorion, 1986) with intensity $\min\!\big(1, \tfrac{N-2}{T\,(\hat\mu-\bar\mu)^\top\Sigma^{-1}(\hat\mu-\bar\mu)}\big)$,
  and **CAPM** $\mu_i = r_f + \beta_i\cdot MRP$.
* **Covariance:** sample, **Ledoit-Wolf** (2004) shrinkage $\hat\Sigma = \delta F + (1-\delta)S$, **OAS** (Chen et al., 2010),
  **EWMA** (RiskMetrics, $\lambda$=0.94), **semicovariance** (downside, below 0).

### Performance metrics
Sharpe $=\frac{\bar r - r_f}{\sigma}$, Sortino uses downside deviation, Calmar $=$ CAGR / |MaxDD|,
historical VaR/CVaR at 95%, diversification ratio, effective number of assets $1/\sum w_i^2$,
turnover $=\tfrac12\sum_i|w_{i,t}^{new}-w_{i,t}^{drift}|$.

### Data
Adjusted close prices (splits & distributions reinvested) from **Yahoo Finance** via the open-source
[`yfinance`](https://github.com/ranaroussi/yfinance) library. For research use only — not investment advice.
""")
