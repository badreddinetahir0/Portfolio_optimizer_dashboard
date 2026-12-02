"""
Data layer for the Portfolio Optimization Lab.

Primary source : Yahoo Finance through the open-source `yfinance` library
                 (adjusted close prices -> total-return proxy incl. dividends).
Fallbacks      : user CSV upload, or a synthetic (offline) demo data set.
"""
from __future__ import annotations

import io
import math
import os
import re
import zlib

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# User SAA Universe metadata: ticker -> (Poche SAA, Sous-classe, Instrument, Type, Proxy)
# All tickers verified on Yahoo Finance in EUR.
# --------------------------------------------------------------------------------------
SAA_CATALOG: dict[str, tuple[str, str, str, str, bool]] = {
    # Equity — US Equity
    "0P00000LUX.F": ("Equity", "US Equity", "Fidelity America A-Dis EUR", "Fonds", False),
    "0P00006B70.F": ("Equity", "US Equity", "Franklin US Opportunities A (acc) EUR", "Fonds", False),
    "0P00009UZB.F": ("Equity", "US Equity", "Edgewood L Select US Select Growth A EUR", "Fonds", False),
    "0P0000IVLV.F": ("Equity", "US Equity", "Lazard Actions Américaines RC EUR", "Fonds", False),
    "CSSPX.MI": ("Equity", "US Equity", "iShares Core S&P 500 UCITS ETF Acc (EUR)", "ETF", False),
    "PSP5.PA": ("Equity", "US Equity", "Amundi PEA S&P 500 UCITS ETF Acc", "ETF", False),
    # Equity — Europe Equity
    "0P00000PM8.F": ("Equity", "Europe Equity", "Comgest Renaissance Europe C", "Fonds", False),
    "EXSA.DE": ("Equity", "Europe Equity", "iShares STOXX Europe 600 UCITS ETF", "ETF", True),
    "0P0001JJ4W.F": ("Equity", "Europe Equity", "Echiquier Value Euro A", "Fonds", False),
    "0P00000N6A.F": ("Equity", "Europe Equity", "Carmignac Pf Grande Europe A EUR Acc", "Fonds", False),
    "PCEU.PA": ("Equity", "Europe Equity", "Amundi PEA MSCI Europe UCITS ETF Acc", "ETF", False),
    # Equity — Japan Equity
    "0P00019C2A.F": ("Equity", "Japan Equity", "Comgest Growth Japan EUR R Acc", "Fonds", False),
    "0P0000KQNE.F": ("Equity", "Japan Equity", "Lazard Japon RC EUR", "Fonds", False),
    "PTPXE.PA": ("Equity", "Japan Equity", "Amundi PEA Japon (TOPIX) UCITS ETF EUR Acc", "ETF", False),
    "TPXH.PA": ("Equity", "Japan Equity", "Amundi Japan Topix UCITS ETF Daily Hedged EUR", "ETF", False),
    # Equity — EM Equity
    "0P00000FAP.F": ("Equity", "EM Equity", "Carmignac Emergents A EUR Acc", "Fonds", False),
    "AEEM.PA": ("Equity", "EM Equity", "Amundi MSCI Emerging Markets UCITS ETF", "ETF", True),
    "0P0000WHLW.F": ("Equity", "EM Equity", "GemEquity R", "Fonds", False),
    "EMIM.AS": ("Equity", "EM Equity", "iShares Core MSCI EM IMI UCITS ETF Acc (EUR)", "ETF", False),
    "PAEEM.PA": ("Equity", "EM Equity", "Amundi PEA Emergent ESG UCITS ETF Acc", "ETF", False),
    # Fixed Income — Fonds en Euro / MM
    "XEON.DE": ("Fixed Income", "Fonds en Euro / MM", "Xtrackers EUR Overnight Rate Swap UCITS ETF", "ETF", True),
    # Fixed Income — Euro Fixed Income
    "IBGS.AS": ("Fixed Income", "Euro Fixed Income", "iShares € Govt Bond 1-3yr UCITS ETF", "ETF", True),
    "0P00000QEY.F": ("Fixed Income", "Euro Fixed Income", "Ostrum SRI Euro Sovereign Bonds R (C) EUR", "Fonds", False),
    "0P0000KM3H.F": ("Fixed Income", "Euro Fixed Income", "Lazard Euro Credit SRI RC EUR", "Fonds", False),
    "0P0001AC1I.F": ("Fixed Income", "Euro Fixed Income", "Sextant Bond Picking A", "Fonds", False),
    "XGLE.DE": ("Fixed Income", "Euro Fixed Income", "Xtrackers II Eurozone Gov Bond UCITS ETF 1C", "ETF", False),
    "IEAA.L": ("Fixed Income", "Euro Fixed Income", "iShares Core EUR Corporate Bond UCITS ETF Acc", "ETF", False),
    # Fixed Income — US Fixed Income
    "EUNA.DE": ("Fixed Income", "US Fixed Income", "iShares Core Global Aggregate Bond UCITS ETF EUR-H", "ETF", True),
    "0P0000CQPO.F": ("Fixed Income", "US Fixed Income", "Carmignac Pf Global Bond A EUR Acc", "Fonds", False),
    "IUSU.DE": ("Fixed Income", "US Fixed Income", "iShares $ Treasury Bond 1-3yr UCITS ETF", "ETF", True),
    "CLIM.PA": ("Fixed Income", "US Fixed Income", "Amundi Global Aggregate Green Bond UCITS ETF Acc", "ETF", False),
    # Fixed Income — EM Fixed Income
    "IEMB.MI": ("Fixed Income", "EM Fixed Income", "iShares JPM $ EM Bond UCITS ETF", "ETF", True),
    "SEML.MI": ("Fixed Income", "EM Fixed Income", "iShares JPM EM Local Govt Bond UCITS ETF", "ETF", True),
    "SLMG.DE": ("Fixed Income", "EM Fixed Income", "iShares JPM Adv USD EM Bond EUR-H UCITS ETF Acc", "ETF", False),
    # Alternatives — Hedge Funds
    "0P0000KOPQ.F": ("Alternatives", "Hedge Funds", "Moneta Long Short A", "Fonds", False),
    "0P00006A6D.F": ("Alternatives", "Hedge Funds", "Sycomore L/S Opportunities R", "Fonds", False),
    "0P0000M6PZ.F": ("Alternatives", "Hedge Funds", "BDL Rempart C", "Fonds", False),
    "0P0001OFTX.F": ("Alternatives", "Hedge Funds", "Varenne Global A EUR Acc", "Fonds", False),
    # Alternatives — Private Equity & Private Credit
    "IPRV.AS": ("Alternatives", "Private Equity", "iShares Listed Private Equity UCITS ETF", "ETF", True),
    "EUNW.DE": ("Alternatives", "Private Credit", "iShares € High Yield Corp Bond UCITS ETF", "ETF", True),
    # Alternatives — Real assets
    "0P00000GT9.F": ("Alternatives", "Real assets", "AXA Aedificandi AC", "Fonds", False),
    "0P00013DE0.F": ("Alternatives", "Real assets", "R-co Thematic Real Estate F", "Fonds", False),
    "EPRA.PA": ("Alternatives", "Real assets", "Amundi FTSE EPRA NAREIT Global UCITS ETF (EUR)", "ETF", False),
    # Alternatives — Commodities
    "0P000017E7.F": ("Alternatives", "Commodities", "JPM Global Natural Resources A (acc) EUR", "Fonds", False),
    "0P0000VOSS.F": ("Alternatives", "Commodities", "Ofi Invest Precious Metals R", "Fonds", False),
    "0P00000FNC.F": ("Alternatives", "Commodities", "CM-AM Global Gold RC", "Fonds", False),
    "COMO.PA": ("Alternatives", "Commodities", "Amundi Bloomberg Commodity ex-Agri UCITS ETF Acc", "ETF", False),
    "G2X.DE": ("Alternatives", "Commodities", "VanEck Gold Miners UCITS ETF EUR", "ETF", True),
}

_SAA_CORE_TICKERS = [
    "CSSPX.MI", "EXSA.DE", "TPXH.PA", "EMIM.AS",            # Equity: US, Europe, Japan, EM
    "XEON.DE", "XGLE.DE", "IEAA.L", "EUNA.DE", "IEMB.MI",   # Fixed Income: MM, Euro Gov, Euro Corp, US/Global, EM
    "0P0000KOPQ.F", "IPRV.AS", "EUNW.DE", "EPRA.PA", "COMO.PA",  # Alternatives: HF, PE, PC, Real Assets, Commodities
]

# --------------------------------------------------------------------------------------
# Curated universes of ETFs and mutual funds (all available on Yahoo Finance)
# --------------------------------------------------------------------------------------
UNIVERSES: dict[str, dict[str, str]] = {
    "SAA Full Universe (48 Funds & ETFs · EUR)": {t: v[2] for t, v in SAA_CATALOG.items()},
    "SAA Core (14 Sub-Asset Classes · EUR)": {t: SAA_CATALOG[t][2] for t in _SAA_CORE_TICKERS},
    "Global Multi-Asset ETFs": {
        "SPY": "SPDR S&P 500 ETF",
        "QQQ": "Invesco QQQ (Nasdaq-100)",
        "IWM": "iShares Russell 2000 (US Small Cap)",
        "EFA": "iShares MSCI EAFE (Developed ex-US)",
        "EEM": "iShares MSCI Emerging Markets",
        "AGG": "iShares Core US Aggregate Bond",
        "TLT": "iShares 20+ Year Treasury Bond",
        "LQD": "iShares iBoxx IG Corporate Bond",
        "HYG": "iShares iBoxx High Yield Corporate Bond",
        "GLD": "SPDR Gold Shares",
        "VNQ": "Vanguard Real Estate ETF",
        "DBC": "Invesco DB Commodity Index",
    },
    "US Sector ETFs (SPDR)": {
        "XLK": "Technology Select Sector SPDR",
        "XLF": "Financial Select Sector SPDR",
        "XLE": "Energy Select Sector SPDR",
        "XLV": "Health Care Select Sector SPDR",
        "XLY": "Consumer Discretionary Select Sector SPDR",
        "XLP": "Consumer Staples Select Sector SPDR",
        "XLI": "Industrial Select Sector SPDR",
        "XLU": "Utilities Select Sector SPDR",
        "XLB": "Materials Select Sector SPDR",
    },
    "Factor / Smart-Beta ETFs": {
        "MTUM": "iShares MSCI USA Momentum Factor",
        "QUAL": "iShares MSCI USA Quality Factor",
        "VLUE": "iShares MSCI USA Value Factor",
        "USMV": "iShares MSCI USA Min Vol Factor",
        "SPLV": "Invesco S&P 500 Low Volatility",
        "VIG": "Vanguard Dividend Appreciation",
        "SCHD": "Schwab US Dividend Equity",
        "RSP": "Invesco S&P 500 Equal Weight",
    },
    "Fixed Income ETFs": {
        "SHY": "iShares 1-3 Year Treasury Bond",
        "IEF": "iShares 7-10 Year Treasury Bond",
        "TLT": "iShares 20+ Year Treasury Bond",
        "TIP": "iShares TIPS Bond",
        "LQD": "iShares iBoxx IG Corporate Bond",
        "HYG": "iShares iBoxx High Yield Corporate Bond",
        "EMB": "iShares JP Morgan USD EM Bond",
        "MUB": "iShares National Muni Bond",
    },
    "Vanguard Mutual Funds": {
        "VFIAX": "Vanguard 500 Index Admiral",
        "VTSAX": "Vanguard Total Stock Market Index Admiral",
        "VTIAX": "Vanguard Total International Stock Index Admiral",
        "VIMAX": "Vanguard Mid-Cap Index Admiral",
        "VSMAX": "Vanguard Small-Cap Index Admiral",
        "VEMAX": "Vanguard Emerging Markets Stock Index Admiral",
        "VBTLX": "Vanguard Total Bond Market Index Admiral",
        "VGSLX": "Vanguard Real Estate Index Admiral",
        "VWELX": "Vanguard Wellington Fund",
        "VWINX": "Vanguard Wellesley Income Fund",
    },
    "Active & Index Mutual Funds (Multi-Family)": {
        "FXAIX": "Fidelity 500 Index Fund",
        "FCNTX": "Fidelity Contrafund",
        "FBALX": "Fidelity Balanced Fund",
        "PRWCX": "T. Rowe Price Capital Appreciation",
        "DODGX": "Dodge & Cox Stock Fund",
        "AGTHX": "American Funds Growth Fund of America",
        "PTTRX": "PIMCO Total Return Institutional",
        "FTBFX": "Fidelity Total Bond Fund",
    },
    "Country ETFs (iShares)": {
        "EWJ": "iShares MSCI Japan",
        "EWG": "iShares MSCI Germany",
        "EWU": "iShares MSCI United Kingdom",
        "EWQ": "iShares MSCI France",
        "EWC": "iShares MSCI Canada",
        "EWA": "iShares MSCI Australia",
        "EWZ": "iShares MSCI Brazil",
        "FXI": "iShares China Large-Cap",
        "EWY": "iShares MSCI South Korea",
    },
}

NAMES: dict[str, str] = {t: n for u in UNIVERSES.values() for t, n in u.items()}
NAMES.update({
    "VOO": "Vanguard S&P 500 ETF",
    "BND": "Vanguard Total Bond Market ETF",
    "VXUS": "Vanguard Total International Stock ETF",
    "VT": "Vanguard Total World Stock ETF",
    "ACWI": "iShares MSCI ACWI",
    "IUSQ.DE": "iShares MSCI ACWI UCITS ETF Acc (EUR)",
    "CMOD.MI": "Invesco Bloomberg Commodity UCITS ETF (EUR)",
})

COMPOSITE_BENCHMARK_DEFAULT: list[dict] = [
    {"Component": "Actions (MSCI AC World NTR EUR)", "Ticker": "IUSQ.DE", "Weight (%)": 50.0, "Spread (% p.a.)": 0.0},
    {"Component": "Obligations (Bloomberg Global Agg EUR-H)", "Ticker": "EUNA.DE", "Weight (%)": 30.0, "Spread (% p.a.)": 0.0},
    {"Component": "Matières premières (Bloomberg Commodity EUR)", "Ticker": "CMOD.MI", "Weight (%)": 6.0, "Spread (% p.a.)": 0.0},
    {"Component": "Alternatives non cotées (€STR + 3%)", "Ticker": "XEON.DE", "Weight (%)": 14.0, "Spread (% p.a.)": 3.0},
]

MANDATE_CONSTRAINTS: dict = {
    "aum_m": 100.0,
    "horizon_years": 5,
    "profile": "Équilibré",
    "vol_min": 0.05,
    "vol_max": 0.10,
    "max_dd": 0.20,
    "max_fund": 0.10,
    "max_sub": 0.30,
}
MANDATE_POCHE_SAA: dict[str, float] = {"Equity": 0.50, "Fixed Income": 0.30, "Alternatives": 0.20}
MANDATE_POCHE_TAA: dict[str, float] = {"Equity": 0.56, "Fixed Income": 0.24, "Alternatives": 0.20}
MANDATE_SUB_SAA: dict[str, float] = {
    "US Equity": 0.25, "Europe Equity": 0.15, "Japan Equity": 0.05, "EM Equity": 0.05,
    "Fonds en Euro / MM": 0.10, "Euro Fixed Income": 0.10, "US Fixed Income": 0.05, "EM Fixed Income": 0.05,
    "Hedge Funds": 0.04, "Private Equity": 0.03, "Private Credit": 0.03, "Real assets": 0.04, "Commodities": 0.06,
}
MANDATE_SUB_TAA: dict[str, float] = {
    "US Equity": 0.28, "Europe Equity": 0.15, "Japan Equity": 0.07, "EM Equity": 0.06,
    "Fonds en Euro / MM": 0.06, "Euro Fixed Income": 0.09, "US Fixed Income": 0.03, "EM Fixed Income": 0.06,
    "Hedge Funds": 0.04, "Private Equity": 0.03, "Private Credit": 0.03, "Real assets": 0.05, "Commodities": 0.05,
}

BOND_HINTS = {"AGG", "TLT", "LQD", "HYG", "SHY", "IEF", "TIP", "EMB", "MUB", "BND", "VBTLX",
              "PTTRX", "FTBFX", "BNDX", "XEON.DE", "IBGS.AS",
              "0P00000QEY.F", "0P0000KM3H.F", "0P0001AC1I.F", "XGLE.DE", "IEAA.L", "EUNA.DE",
              "0P0000CQPO.F", "IUSU.DE", "CLIM.PA", "IEMB.MI", "SEML.MI", "SLMG.DE", "EUNW.DE"}
GOLD_HINTS = {"GLD", "IAU", "DBC", "CMOD.MI", "COMO.PA", "0P0000VOSS.F", "0P00000FNC.F", "G2X.DE"}


def saa_poche(t: str) -> str | None:
    return SAA_CATALOG[t][0] if t in SAA_CATALOG else None


def saa_sub(t: str) -> str | None:
    return SAA_CATALOG[t][1] if t in SAA_CATALOG else None


def asset_poche(t: str) -> str:
    if t in SAA_CATALOG:
        return SAA_CATALOG[t][0]
    if t in BOND_HINTS:
        return "Fixed Income"
    if t in GOLD_HINTS:
        return "Alternatives"
    return "Equity"


def asset_sub(t: str) -> str:
    if t in SAA_CATALOG:
        return SAA_CATALOG[t][1]
    return asset_poche(t)


def saa_type(t: str) -> str:
    return SAA_CATALOG[t][3] if t in SAA_CATALOG else "ETF"


def shortlist_funds(
    daily: pd.DataFrame,
    bench_daily: pd.Series | None,
    rf: float,
    rule: str,
    k_per_sub: int = 1,
    max_fund_weight: float = 0.10,
) -> pd.DataFrame:
    """Rank funds within each Sous-classe and flag the non-redundant shortlist."""
    tickers = list(daily.columns)
    n_days = max(len(daily), 1)
    poches = {t: asset_poche(t) for t in tickers}
    subs = {t: asset_sub(t) for t in tickers}
    types = {t: saa_type(t) for t in tickers}

    # Sub-class equal-weight peer averages for Information Ratio
    sub_groups: dict[str, list[str]] = {}
    for t in tickers:
        sub_groups.setdefault(subs[t], []).append(t)

    rows = []
    for t in tickers:
        r = daily[t].dropna()
        cagr = float((1.0 + r).prod() ** (252.0 / max(len(r), 1)) - 1.0)
        vol = float(r.std() * np.sqrt(252.0))
        excess = r - rf / 252.0
        sharpe = float(excess.mean() * 252.0 / vol) if vol > 1e-12 else 0.0
        wealth = (1.0 + r).cumprod()
        mdd = float((wealth / wealth.cummax() - 1.0).min())

        peers = sub_groups[subs[t]]
        if len(peers) > 1:
            peer_r = daily[peers].mean(axis=1)
        elif bench_daily is not None:
            peer_r = bench_daily.reindex(r.index).dropna()
        else:
            peer_r = None
        if peer_r is not None and len(peer_r) > 5:
            diff = r.reindex(peer_r.index).dropna() - peer_r.reindex(r.index).dropna()
            te = float(diff.std() * np.sqrt(252.0))
            ir = float(diff.mean() * 252.0 / te) if te > 1e-12 else np.nan
        else:
            ir = np.nan

        rows.append({
            "Ticker": t,
            "Poche SAA": poches[t],
            "Sous-classe": subs[t],
            "Type": types[t],
            "CAGR": cagr,
            "Volatility": vol,
            "Sharpe": sharpe,
            "Info Ratio": ir,
            "Max Drawdown": mdd,
        })

    df = pd.DataFrame(rows).set_index("Ticker")
    df["Rank in Sub"] = 1
    df["Keep"] = False

    for sub_name, members in sub_groups.items():
        sub_df = df.loc[members].copy()
        if "Info Ratio" in rule:
            sub_df["_ir_sort"] = sub_df["Info Ratio"].fillna(sub_df["Sharpe"])
            ordered = sub_df.sort_values(["_ir_sort", "Sharpe"], ascending=[False, False]).index.tolist()
        elif "Lowest Volatility" in rule:
            ordered = sub_df.sort_values(["Volatility", "Sharpe"], ascending=[True, False]).index.tolist()
        else:
            ordered = sub_df.sort_values("Sharpe", ascending=False).index.tolist()

        for rnk, tk in enumerate(ordered, start=1):
            df.loc[tk, "Rank in Sub"] = rnk

        if rule.startswith("Auto-Fit Mandate"):
            max_sub_w = max(MANDATE_SUB_SAA.get(sub_name, 0.05), MANDATE_SUB_TAA.get(sub_name, 0.05))
            k_need = max(1, int(math.ceil(max_sub_w / max(max_fund_weight, 0.01) - 1e-9)))
            etfs = [tk for tk in ordered if df.loc[tk, "Type"] == "ETF"]
            fonds = [tk for tk in ordered if df.loc[tk, "Type"] != "ETF"]
            picks: list[str] = []
            if etfs:
                picks.append(etfs[0])
            for tk in fonds:
                if len(picks) >= k_need:
                    break
                picks.append(tk)
            for tk in ordered:
                if len(picks) >= k_need:
                    break
                if tk not in picks:
                    picks.append(tk)
        elif rule.startswith("Core-Satellite"):
            etfs = [tk for tk in ordered if df.loc[tk, "Type"] == "ETF"]
            fonds = [tk for tk in ordered if df.loc[tk, "Type"] != "ETF"]
            picks = []
            if etfs:
                picks.append(etfs[0])
            if fonds:
                picks.append(fonds[0])
            if not picks:
                picks = ordered[:1]
        else:
            picks = ordered[: max(1, int(k_per_sub))]

        df.loc[picks, "Keep"] = True

    df["Rank in Sub"] = df["Rank in Sub"].astype(int)
    return df


def build_composite_benchmark(
    raw_prices: pd.DataFrame,
    components: list[dict],
    index: pd.DatetimeIndex,
    rebalance: str = "Monthly",
) -> tuple[pd.Series | None, list[str]]:
    """Build a synthetic price index (base 100) from ETF components and optional annual spreads."""
    active = []
    for c in components:
        tk = str(c.get("Ticker", "")).strip().upper()
        w = c.get("Weight (%)", 0.0)
        sp = c.get("Spread (% p.a.)", 0.0)
        if tk and pd.notna(w) and float(w) > 0:
            active.append({
                "Ticker": tk,
                "Weight": float(w),
                "Spread": 0.0 if pd.isna(sp) else float(sp) / 100.0,
            })
    if not active or len(index) == 0:
        return None, []

    missing = [c["Ticker"] for c in active if c["Ticker"] not in raw_prices.columns]
    avail = [c for c in active if c["Ticker"] in raw_prices.columns]
    if not avail:
        return None, missing

    w_target = np.array([c["Weight"] for c in avail], dtype=float)
    w_target = w_target / w_target.sum()
    spreads = np.array([c["Spread"] for c in avail], dtype=float)

    px_comp = raw_prices[[c["Ticker"] for c in avail]].reindex(index).ffill(limit=5).bfill(limit=5)
    R_comp = px_comp.pct_change().fillna(0.0).values
    dt_years = (pd.Series(index, index=index).diff().dt.days.fillna(0).clip(lower=0) / 365.25).values

    R_adj = (1.0 + R_comp) * ((1.0 + spreads[None, :]) ** dt_years[:, None]) - 1.0

    T = len(index)
    wealth = np.empty(T, dtype=float)
    wealth[0] = 100.0
    w = w_target.copy()

    if rebalance == "Monthly":
        periods = index.to_period("M")
    elif rebalance == "Quarterly":
        periods = index.to_period("Q")
    else:
        periods = None

    for t in range(1, T):
        if rebalance == "Daily" or (periods is not None and periods[t] != periods[t - 1]):
            w = w_target.copy()
        rp = float(w @ R_adj[t])
        wealth[t] = wealth[t - 1] * (1.0 + rp)
        if 1.0 + rp > 1e-12:
            w = w * (1.0 + R_adj[t]) / (1.0 + rp)

    return pd.Series(wealth, index=index, name="Composite Benchmark"), missing


SHORT_NAMES: dict[str, str] = {
    "0P00000LUX.F": "Fidelity America",
    "0P00006B70.F": "Franklin US Opp.",
    "0P00009UZB.F": "Edgewood US Growth",
    "0P0000IVLV.F": "Lazard Actions US",
    "CSSPX.MI": "iShares Core S&P 500",
    "PSP5.PA": "Amundi PEA S&P 500",
    "0P00000PM8.F": "Comgest Europe",
    "EXSA.DE": "iShares STOXX Eur 600",
    "0P0001JJ4W.F": "Echiquier Value Euro",
    "0P00000N6A.F": "Carmignac Grande Eur",
    "PCEU.PA": "Amundi PEA MSCI Eur",
    "0P00019C2A.F": "Comgest Japan",
    "0P0000KQNE.F": "Lazard Japon",
    "PTPXE.PA": "Amundi PEA TOPIX",
    "TPXH.PA": "Amundi TOPIX Hedged",
    "0P00000FAP.F": "Carmignac Emergents",
    "AEEM.PA": "Amundi MSCI EM",
    "0P0000WHLW.F": "GemEquity R",
    "EMIM.AS": "iShares MSCI EM IMI",
    "PAEEM.PA": "Amundi PEA EM ESG",
    "XEON.DE": "Xtrackers €STR MM",
    "IBGS.AS": "iShares € Gov 1-3y",
    "0P00000QEY.F": "Ostrum € Sov Bonds",
    "0P0000KM3H.F": "Lazard € Credit SRI",
    "0P0001AC1I.F": "Sextant Bond Picking",
    "XGLE.DE": "Xtrackers € Gov Bond",
    "IEAA.L": "iShares € Corp Bond",
    "EUNA.DE": "iShares Global Agg €H",
    "0P0000CQPO.F": "Carmignac Global Bond",
    "IUSU.DE": "iShares $ Treas 1-3y",
    "CLIM.PA": "Amundi Global Green Bd",
    "IEMB.MI": "iShares JPM $ EM Bond",
    "SEML.MI": "iShares EM Local Bond",
    "SLMG.DE": "iShares $ EM Bond €H",
    "0P0000KOPQ.F": "Moneta Long Short",
    "0P00006A6D.F": "Sycomore L/S Opp.",
    "0P0000M6PZ.F": "BDL Rempart C",
    "0P0001OFTX.F": "Varenne Global",
    "IPRV.AS": "iShares Listed PE",
    "EUNW.DE": "iShares € High Yield",
    "0P00000GT9.F": "AXA Aedificandi",
    "0P00013DE0.F": "R-co Real Estate",
    "EPRA.PA": "Amundi EPRA Global",
    "0P000017E7.F": "JPM Nat. Resources",
    "0P0000VOSS.F": "Ofi Precious Metals",
    "0P00000FNC.F": "CM-AM Global Gold",
    "COMO.PA": "Amundi Commodity",
    "G2X.DE": "VanEck Gold Miners",
    "IUSQ.DE": "iShares MSCI ACWI",
    "CMOD.MI": "Invesco Bbg Commodity",
}


def all_tickers() -> list[str]:
    return sorted(NAMES)


def short_name(t: str) -> str:
    if t in SHORT_NAMES:
        return SHORT_NAMES[t]
    if t in NAMES:
        s = re.sub(r"\s*\[.*?\]", "", NAMES[t])
        for tok in (" UCITS ETF", " ETF", " Index Admiral", " Select Sector SPDR", " (Acc)", " (EUR)", " Acc"):
            s = s.replace(tok, "")
        s = " ".join(s.split())
        return s if len(s) <= 28 else s[:27].rstrip() + "…"
    return t


def label(t: str) -> str:
    return f"{short_name(t)} ({t})" if t in NAMES else t


def name_of(t: str) -> str:
    return NAMES.get(t, t)


# --------------------------------------------------------------------------------------
# Yahoo Finance (open source `yfinance`) + bundled real-market snapshot fallback
# --------------------------------------------------------------------------------------
SNAPSHOT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "saa_prices_snapshot.csv.gz")


def load_snapshot_prices(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, list[str]]:
    """Load bundled real historical prices when live Yahoo Finance is rate-limited/unavailable."""
    tickers = list(dict.fromkeys(t.upper() for t in tickers if t))
    df = pd.read_csv(SNAPSHOT_PATH, index_col=0, parse_dates=True)
    df.columns = [str(c).strip().upper() for c in df.columns]
    df = df.sort_index()
    sliced = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if sliced.empty:
        sliced = df
    avail = [t for t in tickers if t in sliced.columns]
    missing = [t for t in tickers if t not in sliced.columns]
    return sliced[avail].dropna(how="all"), missing


def download_prices(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, list[str]]:
    """Download split/dividend-adjusted close prices. Returns (prices, failed_tickers)."""
    import yfinance as yf

    tickers = list(dict.fromkeys(t.upper() for t in tickers if t))
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False,
                     group_by="column", threads=True)
    if df is None or df.empty:
        raise RuntimeError("Yahoo Finance returned no data (check tickers / internet connection).")
    if isinstance(df.columns, pd.MultiIndex):
        px = df["Close"].copy()
    else:  # single ticker, flat columns
        px = df[["Close"]].rename(columns={"Close": tickers[0]})
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.dropna(how="all", axis=1)
    px.index = pd.to_datetime(px.index)
    if getattr(px.index, "tz", None) is not None:
        px.index = px.index.tz_localize(None)
    px.columns = [str(c) for c in px.columns]
    failed = [t for t in tickers if t not in px.columns]
    return px.sort_index(), failed


# --------------------------------------------------------------------------------------
# CSV upload
# --------------------------------------------------------------------------------------
def read_price_csv(file) -> pd.DataFrame:
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    df = pd.read_csv(io.BytesIO(raw))
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all", axis=1)
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


# --------------------------------------------------------------------------------------
# Cleaning, history filtering & spike sanitization
# --------------------------------------------------------------------------------------
def filter_min_history(px: pd.DataFrame, min_years: float = 3.0) -> tuple[pd.DataFrame, dict[str, float]]:
    """Drop columns with fewer than `min_years` of history. Returns (kept_df, dropped_years)."""
    if min_years <= 0:
        return px, {}
    kept: list[str] = []
    dropped: dict[str, float] = {}
    for c in px.columns:
        s = px[c].dropna()
        if len(s) < 2:
            dropped[c] = 0.0
            continue
        span_yrs = (s.index[-1] - s.index[0]).days / 365.25
        med_gap = float(s.index.to_series().diff().dt.days.median())
        is_daily = med_gap <= 3.0
        if span_yrs < min_years or (is_daily and len(s) < int(min_years * 240)):
            eff_yrs = min(span_yrs, len(s) / 252.0) if is_daily else span_yrs
            dropped[c] = round(float(eff_yrs), 2)
        else:
            kept.append(c)
    return px[kept], dropped


def sanitize_price_spikes(
    px: pd.DataFrame,
    factor: float = 2.5,
) -> tuple[pd.DataFrame, list[tuple[str, pd.Timestamp, float, float]]]:
    """Repair isolated feed glitches (e.g. 100x decimal jumps) via centered rolling median."""
    out = px.copy()
    repairs: list[tuple[str, pd.Timestamp, float, float]] = []
    for c in out.columns:
        s = out[c].dropna()
        if len(s) < 7:
            continue
        med = s.rolling(7, center=True, min_periods=3).median()
        ratio = s / med
        bad_mask = (ratio > factor) | (ratio < 1.0 / factor)
        if bad_mask.any():
            s_clean = s.copy()
            s_clean[bad_mask] = np.nan
            s_clean = s_clean.interpolate(method="linear").ffill().bfill()
            for dt_idx in s.index[bad_mask]:
                repairs.append((c, dt_idx, float(s.loc[dt_idx]), float(s_clean.loc[dt_idx])))
            out.loc[s_clean.index, c] = s_clean
    return out, repairs


def clean_prices(px: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Timestamp]]:
    """Forward-fill short gaps and keep the common history of all assets."""
    px = px.dropna(how="all", axis=1).ffill(limit=5)
    first_dates = {c: px[c].first_valid_index() for c in px.columns}
    px = px.dropna()
    px = px[(px > 0).all(axis=1)]
    return px, first_dates


# --------------------------------------------------------------------------------------
# Synthetic demo data (offline)
# --------------------------------------------------------------------------------------
def synthetic_prices(tickers: list[str], start, end, seed: int = 7) -> pd.DataFrame:
    """Two-factor (equity + rates) simulated price paths with asset-class-like moments."""
    idx = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
    T = len(idx)
    rng = np.random.default_rng(seed)
    eq_f = rng.standard_t(df=5, size=T) * np.sqrt(3 / 5) * 0.16 / np.sqrt(252)
    rt_f = rng.normal(0, 0.07 / np.sqrt(252), T)
    out = {}
    for t in tickers:
        h = zlib.crc32(t.encode())
        r = np.random.default_rng(h)
        if t in BOND_HINTS:
            mu, b_eq, b_rt, idio = r.uniform(0.02, 0.045), r.uniform(-0.15, 0.25), r.uniform(0.4, 1.3), 0.02
        elif t in GOLD_HINTS:
            mu, b_eq, b_rt, idio = r.uniform(0.03, 0.07), r.uniform(0.0, 0.3), r.uniform(0.0, 0.5), 0.13
        else:
            mu, b_eq, b_rt, idio = r.uniform(0.05, 0.12), r.uniform(0.7, 1.3), r.uniform(-0.3, 0.2), 0.09
        eps = r.normal(0, idio / np.sqrt(252), T)
        ret = mu / 252 + b_eq * eq_f + b_rt * rt_f + eps
        out[t] = 100 * np.exp(np.cumsum(np.log1p(ret)))
    return pd.DataFrame(out, index=idx)
