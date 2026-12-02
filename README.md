# 📈 Portfolio Optimization Lab

Interactive Streamlit dashboard for an MSc Portfolio Management course. Built around a **48-fund EUR Strategic Asset Allocation (SAA) universe** (ETFs and mutual funds) sourced from **Yahoo Finance** via `yfinance`, with a bundled real-market snapshot fallback, offline demo mode, and custom CSV upload.

## Deploy on Streamlit Community Cloud
1. Fork or push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select the repository, branch `main`, and main file path **`app.py`**, then click **Deploy**.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Key Features & Tabs (11 Tabs)
| Tab | What it shows |
|---|---|
| **Data Explorer** | Growth of 100 vs. benchmark, asset statistics (CAGR, Sharpe, Sortino, MaxDD, VaR/CVaR, beta), correlations, rolling volatility, normality tests |
| **Fund Shortlisting** | Pre-screens the 48-fund buy-list before optimization (`Auto-Fit Mandate`, `Top-K` by Sharpe/Info Ratio/Low Vol, `Core-Satellite`) with manual checkbox overrides |
| **Assumptions** | Editable μ / σ views, standard error of μ, custom portfolio weights, covariance condition number |
| **Constraints** | Multi-level bounds in **€M** or **% of AUM** (`Asset Class`, `Sub-Asset Class`, `Individual Funds`), SAA Target ± TAA Band mode, one-click Mandate SAA/TAA presets, target volatility corridor (`5%–10%`), Mandate Compliance Scorecard, and SAA/TAA Guardrail Diagnostics |
| **Optimal Portfolios** | 12 portfolio-construction methods, Poche SAA & Sous-classe breakdowns, €M allocations, ex-ante & historical metrics, CSV exports |
| **Efficient Frontier** | Constrained vs. long-only vs. analytic unconstrained frontiers, Capital Market Line, shaded target volatility corridor, transition map |
| **Risk Decomposition** | Euler risk contributions, capital vs. risk allocation, HRP dendrogram and quasi-diagonalized correlation matrix |
| **Black-Litterman** | Equilibrium prior π, absolute & relative investor views with confidences, posterior μ and weights |
| **Sensitivity** | Weight turnover from shocking μ, plus risk-aversion sweep |
| **Backtest** | Walk-forward out-of-sample backtest with rebalancing, transaction costs, drawdowns, relative metrics vs. benchmark, rolling Sharpe, and weight history |
| **Methodology** | Mathematical formulations and academic references |

## Composite Benchmark (ETFs)
Default 50 / 30 / 6 / 14 EUR benchmark:
- **50%** MSCI AC World NTR EUR (`IUSQ.DE`)
- **30%** Bloomberg Global Aggregate EUR-Hedged (`EUNA.DE`)
- **6%** Bloomberg Commodity EUR (`CMOD.MI`)
- **14%** €STR capitalisé + 3% p.a. (`XEON.DE` + 3.0% annual spread)

## Files
- `app.py` — Streamlit UI
- `optimizer.py` — Optimization engine (`numpy` / `scipy` / `scikit-learn`)
- `data_loader.py` — Yahoo Finance loader, SAA catalog, shortlisting & composite benchmark
- `data/saa_prices_snapshot.csv.gz` — Bundled historical snapshot fallback
