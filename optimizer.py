"""
Portfolio optimization engine (numpy / scipy / scikit-learn only).

Contents
--------
* Return & covariance estimators
* 12 portfolio construction methods (heuristic, mean-variance, risk-based, tail-risk,
  Bayesian and robust)
* Efficient frontier (numerical constrained + analytical unconstrained)
* Risk decomposition and performance analytics
* Walk-forward (out-of-sample) backtester with transaction costs
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import OAS, LedoitWolf

PERIODS = {"Daily": 252, "Weekly": 52, "Monthly": 12}
_RULE = {"Daily": None, "Weekly": "W-FRI", "Monthly": "ME"}

# ---- method names ---------------------------------------------------------------------
M_EW = "Equal Weight (1/N)"
M_IV = "Inverse Volatility"
M_GMV = "Global Minimum Variance"
M_MSR = "Maximum Sharpe (Tangency)"
M_TGT = "Mean-Variance (Target Return)"
M_UTIL = "Mean-Variance (Risk Aversion)"
M_ERC = "Risk Parity (ERC)"
M_MDP = "Maximum Diversification"
M_HRP = "Hierarchical Risk Parity"
M_CVAR = "Minimum CVaR"
M_BL = "Black-Litterman"
M_RES = "Resampled Max Sharpe (Michaud)"

METHODS = [M_EW, M_IV, M_GMV, M_MSR, M_TGT, M_UTIL, M_ERC, M_MDP, M_HRP, M_CVAR, M_BL, M_RES]
CONSTRAINED_METHODS = {M_GMV, M_MSR, M_TGT, M_UTIL, M_ERC, M_MDP, M_CVAR, M_BL, M_RES}

METHOD_FAMILY = {
    M_EW: "Heuristic", M_IV: "Heuristic",
    M_GMV: "Mean-Variance", M_MSR: "Mean-Variance", M_TGT: "Mean-Variance", M_UTIL: "Mean-Variance",
    M_ERC: "Risk-Based", M_MDP: "Risk-Based", M_HRP: "Risk-Based / ML",
    M_CVAR: "Tail-Risk", M_BL: "Bayesian", M_RES: "Robust",
}
USES_MU = {M_MSR, M_TGT, M_UTIL, M_CVAR, M_RES}

MU_METHODS = ["Historical mean (arithmetic)", "Geometric mean (CAGR)", "EWMA mean",
              "James-Stein shrinkage", "CAPM (beta × MRP)"]
COV_METHODS = ["Sample covariance", "Ledoit-Wolf shrinkage", "Oracle Approximating Shrinkage (OAS)",
               "EWMA (RiskMetrics)", "Semicovariance (downside)"]


# =======================================================================================
# Estimation
# =======================================================================================
def to_returns(prices: pd.DataFrame, freq: str = "Daily") -> pd.DataFrame:
    p = prices
    rule = _RULE[freq]
    if rule:
        p = p.resample(rule).last()
    return p.pct_change().dropna()


def nearest_psd(S: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    S = 0.5 * (S + S.T)
    vals, vecs = np.linalg.eigh(S)
    if vals.min() > eps:
        return S
    return (vecs * np.clip(vals, eps, None)) @ vecs.T


def estimate_mu(rets: pd.DataFrame, method: str, periods: int, rf: float = 0.0, span: int = 60,
                market: pd.Series | None = None, mrp: float = 0.05) -> pd.Series:
    if method.startswith("Historical"):
        return rets.mean() * periods
    if method.startswith("Geometric"):
        return (1 + rets).prod() ** (periods / len(rets)) - 1
    if method.startswith("EWMA"):
        return rets.ewm(span=span).mean().iloc[-1] * periods
    if method.startswith("James"):
        m = rets.mean().values
        S = np.cov(rets.values, rowvar=False)
        T, N = rets.shape
        d = m - m.mean()
        try:
            q = float(d @ np.linalg.solve(S, d))
        except np.linalg.LinAlgError:
            q = float(d @ d) / np.trace(S) * N
        shrink = 1.0 if q <= 0 else float(np.clip((N - 2) / (T * q), 0, 1))
        return pd.Series(((1 - shrink) * m + shrink * m.mean()) * periods, index=rets.columns)
    if method.startswith("CAPM"):
        mkt = rets.mean(axis=1) if market is None else market.reindex(rets.index)
        mkt = mkt.dropna()
        r = rets.loc[mkt.index]
        betas = r.apply(lambda c: c.cov(mkt)) / mkt.var()
        return rf + betas * mrp
    raise ValueError(method)


def estimate_cov(rets: pd.DataFrame, method: str, periods: int, lam: float = 0.94) -> pd.DataFrame:
    X = rets.values
    if method.startswith("Sample"):
        S = np.cov(X, rowvar=False)
    elif method.startswith("Ledoit"):
        S = LedoitWolf().fit(X).covariance_
    elif method.startswith("Oracle"):
        S = OAS().fit(X).covariance_
    elif method.startswith("EWMA"):
        T = len(X)
        w = lam ** np.arange(T - 1, -1, -1)
        w /= w.sum()
        Xc = X - (w[:, None] * X).sum(0)
        S = (Xc * w[:, None]).T @ Xc
    elif method.startswith("Semi"):
        Xd = np.minimum(X, 0.0)
        S = Xd.T @ Xd / len(X)
    else:
        raise ValueError(method)
    S = nearest_psd(np.atleast_2d(S))
    return pd.DataFrame(S * periods, index=rets.columns, columns=rets.columns)


def cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
    s = np.sqrt(np.diag(cov.values))
    return pd.DataFrame(cov.values / np.outer(s, s), index=cov.index, columns=cov.columns)


def market_betas(rets: pd.DataFrame, market: pd.Series) -> pd.Series:
    mkt = market.reindex(rets.index).dropna()
    r = rets.loc[mkt.index]
    return r.apply(lambda c: c.cov(mkt)) / mkt.var()


# =======================================================================================
# Linear group constraints & Optimizers
# =======================================================================================
def build_group_constraints(
    tickers: list[str],
    groups: list[tuple[list[str], float, float]],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build A_ub @ w <= b_ub for linear group min/max weight constraints."""
    pos = {t: i for i, t in enumerate(tickers)}
    n = len(tickers)
    rows, rhs = [], []
    for members, lo, hi in groups:
        idxs = [pos[m] for m in members if m in pos]
        if not idxs:
            continue
        row = np.zeros(n, dtype=float)
        row[idxs] = 1.0
        rows.append(row)
        rhs.append(float(hi))
        rows.append(-row)
        rhs.append(-float(lo))
    if not rows:
        return None, None
    return np.vstack(rows), np.array(rhs, dtype=float)


def check_feasibility(
    n: int,
    bounds: list[tuple[float, float]],
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
) -> tuple[bool, np.ndarray | None]:
    """Check whether simplex + box bounds + linear inequalities have a feasible portfolio."""
    res = linprog(
        np.zeros(n),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=np.ones((1, n)),
        b_eq=[1.0],
        bounds=bounds,
        method="highs",
    )
    return bool(res.success), (np.asarray(res.x, float) if res.success else None)


def _is_feasible(
    w: np.ndarray,
    bounds: list[tuple[float, float]],
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    tol: float = 1e-4,
    S_vol: np.ndarray | None = None,
    vol_min: float | None = None,
    vol_max: float | None = None,
) -> bool:
    w = np.asarray(w, float)
    if abs(w.sum() - 1.0) > tol:
        return False
    lbs = np.array([lo for lo, _ in bounds], dtype=float)
    ubs = np.array([hi for _, hi in bounds], dtype=float)
    if np.any(w < lbs - tol) or np.any(w > ubs + tol):
        return False
    if A_ub is not None and len(A_ub) > 0:
        if np.any(A_ub @ w > b_ub + tol):
            return False
    if S_vol is not None and (vol_min is not None or vol_max is not None):
        v = float(np.sqrt(max(float(w @ S_vol @ w), 0.0)))
        v_tol = max(tol, 1e-3)
        if vol_min is not None and v < vol_min - v_tol:
            return False
        if vol_max is not None and v > vol_max + v_tol:
            return False
    return True


def _feasible_x0(
    n: int,
    bounds: list[tuple[float, float]],
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    if x0 is not None and _is_feasible(x0, bounds, A_ub, b_ub, tol=1e-5):
        return np.asarray(x0, float)
    ok, x_feas = check_feasibility(n, bounds, A_ub, b_ub)
    if ok and x_feas is not None:
        return x_feas
    lbs = np.array([lo for lo, _ in bounds], dtype=float)
    ubs = np.array([hi for _, hi in bounds], dtype=float)
    w = np.clip(np.full(n, 1.0 / n), lbs, ubs)
    s = w.sum()
    return w / s if abs(s) > 1e-12 else np.full(n, 1.0 / n)


def _clean(w: np.ndarray, bounds: list[tuple[float, float]] | None = None) -> np.ndarray:
    w = np.asarray(w, float).copy()
    if bounds is not None:
        lbs = np.array([lo for lo, _ in bounds], dtype=float)
        w = np.where((np.abs(w) < 1e-8) & (lbs <= 0.0), 0.0, w)
    else:
        w = np.where(np.abs(w) < 1e-8, 0.0, w)
    s = w.sum()
    if abs(s - 1.0) > 1e-9 and abs(s) > 1e-12:
        w = w / s
    return w


def _slsqp(
    obj,
    n,
    bounds,
    jac=None,
    extra=None,
    x0=None,
    A_ub=None,
    b_ub=None,
    S_vol=None,
    vol_min=None,
    vol_max=None,
):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}]
    if A_ub is not None and len(A_ub) > 0:
        cons.append({"type": "ineq", "fun": lambda w, A=A_ub, b=b_ub: b - A @ w, "jac": lambda w, A=A_ub: -A})
    if S_vol is not None:
        if vol_max is not None and vol_max > 0:
            cons.append({
                "type": "ineq",
                "fun": lambda w, Sv=S_vol, vm=vol_max: vm ** 2 - float(w @ Sv @ w),
                "jac": lambda w, Sv=S_vol: -2.0 * (Sv @ w),
            })
        if vol_min is not None and vol_min > 0:
            cons.append({
                "type": "ineq",
                "fun": lambda w, Sv=S_vol, vn=vol_min: float(w @ Sv @ w) - vn ** 2,
                "jac": lambda w, Sv=S_vol: 2.0 * (Sv @ w),
            })
    if extra:
        cons += extra
    x0 = _feasible_x0(n, bounds, A_ub, b_ub, x0)
    res = minimize(obj, x0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-12})
    return _clean(res.x, bounds), res


def _slsqp_vol(
    obj,
    S,
    bounds,
    jac=None,
    extra=None,
    x0=None,
    A_ub=None,
    b_ub=None,
    vol_min=None,
    vol_max=None,
):
    """Run SLSQP with multi-start when a non-convex vol_min floor is active."""
    n = len(S)
    starts = [_feasible_x0(n, bounds, A_ub, b_ub, x0)]
    if vol_min is not None and vol_min > 0:
        starts.append(max_return(np.sqrt(np.diag(S)), bounds, A_ub=A_ub, b_ub=b_ub))
    best, best_val, best_feas = None, np.inf, False
    for st0 in starts:
        w, _ = _slsqp(obj, n, bounds, jac=jac, extra=extra, x0=st0, A_ub=A_ub, b_ub=b_ub,
                      S_vol=S, vol_min=vol_min, vol_max=vol_max)
        val = float(obj(w))
        feas = _is_feasible(w, bounds, A_ub, b_ub, S_vol=S, vol_min=vol_min, vol_max=vol_max)
        if best is None or (feas and not best_feas) or (feas == best_feas and val < best_val):
            best, best_val, best_feas = w, val, feas
    return best


def equal_weight(n):
    return np.full(n, 1.0 / n)


def inverse_vol(S):
    iv = 1 / np.sqrt(np.diag(S))
    return iv / iv.sum()


def min_variance(S, bounds, A_ub=None, b_ub=None, vol_min=None, vol_max=None):
    return _slsqp_vol(lambda w: w @ S @ w, S, bounds, jac=lambda w: 2 * S @ w,
                      A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max)


def max_return(mu, bounds, A_ub=None, b_ub=None):
    n = len(mu)
    res = linprog(-mu, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=bounds, method="highs")
    return np.asarray(res.x, float) if res.success else _feasible_x0(n, bounds, A_ub, b_ub)


def max_sharpe(mu, S, rf, bounds, A_ub=None, b_ub=None, vol_min=None, vol_max=None):
    n = len(mu)

    def f(w):
        v = np.sqrt(w @ S @ w)
        return -(w @ mu - rf) / v

    def g(w):
        v = np.sqrt(w @ S @ w)
        a = w @ mu - rf
        return -(mu / v - a * (S @ w) / v ** 3)

    x_feas = _feasible_x0(n, bounds, A_ub, b_ub)
    w_gmv = min_variance(S, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max)
    w_maxr = max_return(mu, bounds, A_ub=A_ub, b_ub=b_ub)
    starts = [x_feas, w_gmv, 0.5 * x_feas + 0.5 * w_maxr]
    if vol_min is not None and vol_min > 0:
        starts.append(max_return(np.sqrt(np.diag(S)), bounds, A_ub=A_ub, b_ub=b_ub))
    best, best_val, best_feas = None, np.inf, False
    for x0 in starts:
        w, _ = _slsqp(f, n, bounds, jac=g, x0=x0, A_ub=A_ub, b_ub=b_ub,
                      S_vol=S, vol_min=vol_min, vol_max=vol_max)
        val = f(w)
        feas = _is_feasible(w, bounds, A_ub, b_ub, S_vol=S, vol_min=vol_min, vol_max=vol_max)
        if best is None or (feas and not best_feas) or (feas == best_feas and val < best_val):
            best, best_val, best_feas = w, val, feas
    return best


def target_return(mu, S, target, bounds, x0=None, A_ub=None, b_ub=None, vol_min=None, vol_max=None):
    return _slsqp_vol(
        lambda w: w @ S @ w, S, bounds, jac=lambda w: 2 * S @ w,
        extra=[{"type": "eq", "fun": lambda w: w @ mu - target, "jac": lambda w: mu}],
        x0=x0, A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max,
    )


def max_utility(mu, S, delta, bounds, A_ub=None, b_ub=None, vol_min=None, vol_max=None):
    return _slsqp_vol(
        lambda w: -(w @ mu - 0.5 * delta * w @ S @ w), S, bounds,
        jac=lambda w: -(mu - delta * S @ w), A_ub=A_ub, b_ub=b_ub,
        vol_min=vol_min, vol_max=vol_max,
    )


def risk_parity(S, bounds, budgets=None, A_ub=None, b_ub=None, vol_min=None, vol_max=None):
    n = len(S)
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets) / np.sum(budgets)
    # Spinu (2013) convex formulation:  min ½ y'Σy − Σ b_i ln y_i
    res = minimize(lambda y: 0.5 * y @ S @ y - b @ np.log(y), np.full(n, 1.0 / n),
                   jac=lambda y: S @ y - b / y, method="L-BFGS-B", bounds=[(1e-12, None)] * n)
    w = res.x / res.x.sum()
    lb = np.array([max(lo, 0.0) for lo, _ in bounds])
    ub = np.array([hi for _, hi in bounds])
    lo_pos = list(zip(lb, ub))
    if _is_feasible(w, lo_pos, A_ub, b_ub, tol=1e-6, S_vol=S, vol_min=vol_min, vol_max=vol_max):
        return w

    ok, x_feas = check_feasibility(n, lo_pos, A_ub, b_ub)
    if not ok:
        return _feasible_x0(n, bounds, A_ub, b_ub)

    def obj(w):  # constrained version: match risk budgets as closely as possible
        rc = w * (S @ w) / (w @ S @ w)
        return 1e3 * np.sum((rc - b) ** 2)

    return _slsqp_vol(obj, S, lo_pos, x0=x_feas, A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max)


def max_diversification(S, bounds, A_ub=None, b_ub=None, vol_min=None, vol_max=None):
    sig = np.sqrt(np.diag(S))

    def f(w):
        return -(w @ sig) / np.sqrt(w @ S @ w)

    x0 = _feasible_x0(len(S), bounds, A_ub, b_ub, x0=inverse_vol(S))
    return _slsqp_vol(f, S, bounds, x0=x0, A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max)


def hrp_linkage(S, method="single"):
    corr = cov_to_corr(pd.DataFrame(S)).values
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0.0)
    return linkage(squareform(dist, checks=False), method=method), dist


def hrp(S, method="single"):
    """López de Prado (2016): tree clustering → quasi-diagonalisation → recursive bisection."""
    link, _ = hrp_linkage(S, method)
    order = list(leaves_list(link))
    w = pd.Series(1.0, index=order)

    def cvar(items):
        sub = S[np.ix_(items, items)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return ivp @ sub @ ivp

    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) > 1:
                h = len(c) // 2
                c1, c2 = c[:h], c[h:]
                v1, v2 = cvar(c1), cvar(c2)
                a = 1 - v1 / (v1 + v2)
                w[c1] *= a
                w[c2] *= 1 - a
                nxt += [c1, c2]
        clusters = nxt
    return w.sort_index().values


def min_cvar(R: np.ndarray, alpha: float, bounds, A_ub=None, b_ub=None):
    """Rockafellar-Uryasev LP on historical scenarios R (T × n)."""
    T, n = R.shape
    c = np.concatenate([np.zeros(n), [1.0], np.full(T, 1.0 / ((1 - alpha) * T))])
    A_cvar = sparse.hstack([sparse.csr_matrix(-R), -np.ones((T, 1)), -sparse.identity(T)]).tocsr()
    b_cvar = np.zeros(T)
    if A_ub is not None and len(A_ub) > 0:
        A_lin = sparse.hstack([sparse.csr_matrix(A_ub), sparse.csr_matrix((len(A_ub), 1 + T))])
        A_cvar = sparse.vstack([A_cvar, A_lin]).tocsr()
        b_cvar = np.concatenate([b_cvar, b_ub])
    A_eq = np.concatenate([np.ones(n), [0.0], np.zeros(T)])[None, :]
    bnds = list(bounds) + [(None, None)] + [(0, None)] * T
    res = linprog(c, A_ub=A_cvar, b_ub=b_cvar, A_eq=A_eq, b_eq=[1.0], bounds=bnds, method="highs")
    if not res.success:
        return _feasible_x0(n, bounds, A_ub, b_ub)
    return _clean(res.x[:n], bounds)


def black_litterman(S, w_mkt, delta, tau, P=None, Q=None, conf=None):
    """Returns (π, μ_BL, Σ_BL). Ω_kk = (1/c − 1)·p_k τΣ p_k'  (confidence c ∈ (0,1])."""
    pi = delta * S @ w_mkt
    if P is None or len(P) == 0:
        return pi, pi.copy(), S + tau * S
    P, Q, conf = np.atleast_2d(P), np.asarray(Q, float), np.asarray(conf, float)
    tS = tau * S
    omega = np.diag([max(1 / c - 1, 1e-6) * (p @ tS @ p) for p, c in zip(P, conf)])
    inv_tS = np.linalg.inv(tS)
    inv_om = np.linalg.inv(omega)
    M = np.linalg.inv(inv_tS + P.T @ inv_om @ P)
    mu_bl = M @ (inv_tS @ pi + P.T @ inv_om @ Q)
    return pi, mu_bl, S + M


def resampled_max_sharpe(mu, S, T, periods, rf, bounds, n_sims=50, seed=42, A_ub=None, b_ub=None,
                         vol_min=None, vol_max=None):
    rng = np.random.default_rng(seed)
    ws = []
    for _ in range(int(n_sims)):
        X = rng.multivariate_normal(mu / periods, S / periods, size=max(int(T), len(mu) + 2))
        m = X.mean(0) * periods
        C = nearest_psd(np.cov(X, rowvar=False) * periods)
        ws.append(max_sharpe(m, C, rf, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vol_min, vol_max=vol_max))
    w = np.mean(ws, axis=0)
    return w / w.sum()


def optimize(method: str, mu: pd.Series, cov: pd.DataFrame, rets: pd.DataFrame, cfg: dict) -> pd.Series:
    """Dispatch one portfolio construction method. mu/cov are annualised."""
    tickers = list(cov.index)
    n = len(tickers)
    mu_v = np.asarray(mu.reindex(tickers), float)
    S = cov.values
    raw_bnds = cfg.get("bounds")
    bounds = list(raw_bnds) if raw_bnds is not None and len(raw_bnds) == n else [(cfg.get("lb", 0.0), cfg.get("ub", 1.0))] * n
    A_ub = cfg.get("lin_A")
    b_ub = cfg.get("lin_b")
    if A_ub is not None:
        A_ub = np.asarray(A_ub, float)
        b_ub = np.asarray(b_ub, float)
    vol_min = cfg.get("vol_min")
    vol_max = cfg.get("vol_max")
    rf = cfg.get("rf", 0.0)
    periods = PERIODS[cfg.get("freq", "Daily")]

    def _solve(vmin, vmax):
        if method == M_EW:
            return equal_weight(n)
        if method == M_IV:
            return inverse_vol(S)
        if method == M_GMV:
            return min_variance(S, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_MSR:
            return max_sharpe(mu_v, S, rf, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_TGT:
            lo = min_variance(S, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax) @ mu_v
            hi = max_return(mu_v, bounds, A_ub=A_ub, b_ub=b_ub) @ mu_v
            return target_return(mu_v, S, float(np.clip(cfg.get("target_return", lo), lo, hi)),
                                 bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_UTIL:
            return max_utility(mu_v, S, cfg.get("risk_aversion", 4.0), bounds,
                               A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_ERC:
            return risk_parity(S, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_MDP:
            return max_diversification(S, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_HRP:
            return hrp(S, cfg.get("hrp_linkage", "single"))
        if method == M_CVAR:
            R = rets[tickers].values
            R = R - R.mean(0) + mu_v / periods  # align scenario means with the μ assumptions
            return min_cvar(R, cfg.get("cvar_alpha", 0.95), bounds, A_ub=A_ub, b_ub=b_ub)
        if method == M_BL:
            w_mkt = np.asarray(cfg.get("bl_w_mkt", equal_weight(n)), float)
            delta = cfg.get("bl_delta", 2.5)
            _, mu_bl, _ = black_litterman(S, w_mkt, delta, cfg.get("bl_tau", 0.05),
                                          cfg.get("bl_P"), cfg.get("bl_Q"), cfg.get("bl_conf"))
            return max_utility(mu_bl, S, delta, bounds, A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        if method == M_RES:
            return resampled_max_sharpe(mu_v, S, len(rets), periods, rf, bounds, cfg.get("n_sims", 50),
                                        A_ub=A_ub, b_ub=b_ub, vol_min=vmin, vol_max=vmax)
        raise ValueError(method)

    w = _solve(vol_min, vol_max)
    if (vol_min is not None or vol_max is not None) and method in CONSTRAINED_METHODS and method != M_CVAR:
        if not _is_feasible(w, bounds, A_ub, b_ub, tol=2e-3, S_vol=S, vol_min=vol_min, vol_max=vol_max):
            w_fb = _solve(None, None)
            if _is_feasible(w_fb, bounds, A_ub, b_ub, tol=2e-3):
                w = w_fb
    return pd.Series(w, index=tickers)


# =======================================================================================
# Frontier & simulation
# =======================================================================================
def efficient_frontier(mu, S, bounds, n_points=40, A_ub=None, b_ub=None):
    w0 = min_variance(S, bounds, A_ub=A_ub, b_ub=b_ub)
    r_lo, r_hi = w0 @ mu, max_return(mu, bounds, A_ub=A_ub, b_ub=b_ub) @ mu
    rows, x0 = [], w0
    for t in np.linspace(r_lo, r_hi, n_points):
        w = target_return(mu, S, t, bounds, x0=x0, A_ub=A_ub, b_ub=b_ub)
        x0 = w
        rows.append((w @ mu, np.sqrt(w @ S @ w), w))
    return pd.DataFrame(rows, columns=["ret", "vol", "w"])


def analytic_frontier(mu, S, r_grid):
    """Closed-form Markowitz frontier (budget constraint only, unlimited shorting)."""
    Si = np.linalg.inv(S)
    one = np.ones(len(mu))
    A, B, C = one @ Si @ mu, mu @ Si @ mu, one @ Si @ one
    D = B * C - A * A
    return np.sqrt(np.clip((C * r_grid ** 2 - 2 * A * r_grid + B) / D, 0, None))


def random_portfolios(mu, S, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    k = len(mu)
    W = np.vstack([rng.dirichlet(np.ones(k), n // 2), rng.dirichlet(np.full(k, 0.25), n - n // 2)])
    ret = W @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    return ret, vol


# =======================================================================================
# Analytics
# =======================================================================================
def risk_contributions(w, S) -> pd.DataFrame:
    w = np.asarray(w, float)
    var = w @ S @ w
    vol = np.sqrt(var)
    mrc = S @ w / vol
    rc = w * mrc
    return pd.DataFrame({"weight": w, "MRC": mrc, "RC": rc, "pct_RC": rc / vol})


def portfolio_stats(w, mu, S, rf, rets=None, alpha=0.95) -> dict:
    w = np.asarray(w, float)
    ret, vol = float(w @ mu), float(np.sqrt(w @ S @ w))
    sig = np.sqrt(np.diag(S))
    d = {"Exp. Return": ret, "Volatility": vol, "Sharpe": (ret - rf) / vol,
         "Div. Ratio": float(np.abs(w) @ sig / vol), "Eff. N (1/HHI)": float(1 / np.sum(w ** 2)),
         "Max Weight": float(w.max()), "Gross Leverage": float(np.abs(w).sum())}
    if rets is not None:
        pr = rets.values @ w
        var = -np.quantile(pr, 1 - alpha)
        d["VaR (period)"] = float(var)
        d["CVaR (period)"] = float(-pr[pr <= -var].mean())
    return d


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def perf_metrics(r: pd.Series, periods: int = 252, rf: float = 0.0) -> dict:
    r = r.dropna()
    n = len(r)
    ann_ret = (1 + r).prod() ** (periods / n) - 1
    vol = r.std() * np.sqrt(periods)
    excess = r - rf / periods
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * np.sqrt(periods)
    mdd = drawdown(r).min()
    var95 = -np.quantile(r, 0.05)
    return {"CAGR": ann_ret, "Volatility": vol,
            "Sharpe": excess.mean() * periods / vol if vol > 0 else np.nan,
            "Sortino": excess.mean() * periods / downside if downside > 0 else np.nan,
            "Max Drawdown": mdd, "Calmar": ann_ret / abs(mdd) if mdd < 0 else np.nan,
            "VaR 95%": var95, "CVaR 95%": -r[r <= -var95].mean(),
            "Skew": r.skew(), "Excess Kurtosis": r.kurt()}


def relative_metrics(r: pd.Series, bench_r: pd.Series, periods: int = 252) -> dict:
    """Compute Active Return, Tracking Error, and Information Ratio vs. benchmark."""
    aligned = pd.concat([r.rename("p"), bench_r.rename("b")], axis=1).dropna()
    if len(aligned) < 2:
        return {"Active Return": np.nan, "Tracking Error": np.nan, "Info Ratio": np.nan}
    diff = aligned["p"] - aligned["b"]
    te = float(diff.std() * np.sqrt(periods))
    active_ret = float(diff.mean() * periods)
    ir = active_ret / te if te > 1e-12 else np.nan
    return {"Active Return": active_ret, "Tracking Error": te, "Info Ratio": ir}


# =======================================================================================
# Walk-forward backtest
# =======================================================================================
def estimate_inputs(prices: pd.DataFrame, cfg: dict):
    freq = cfg["freq"]
    periods = PERIODS[freq]
    rets = to_returns(prices, freq)
    market = None
    bp = cfg.get("bench_prices")
    if bp is not None:
        market = to_returns(bp.loc[prices.index[0]:prices.index[-1]].to_frame(), freq).iloc[:, 0]
    mu = estimate_mu(rets, cfg["mu_method"], periods, cfg.get("rf", 0.0), cfg.get("ewma_span", 60),
                     market, cfg.get("mrp", 0.05))
    cov = estimate_cov(rets, cfg["cov_method"], periods, cfg.get("ewma_lambda", 0.94))
    return mu, cov, rets


def walk_forward(prices: pd.DataFrame, methods: list[str], cfg: dict, lookback_days: int = 756,
                 rebalance: str = "Quarterly", tc_bps: float = 10.0, progress=None):
    """Rolling-window, out-of-sample backtest. Weights at each rebalance use only past data."""
    daily = prices.pct_change().dropna()
    idx = daily.index
    start = lookback_days
    if start >= len(idx) - 21:
        raise ValueError("Not enough history for this look-back window.")
    key = idx.to_period({"Monthly": "M", "Quarterly": "Q", "Annually": "Y"}[rebalance])
    rebal = [start] + [i for i in range(start + 1, len(idx)) if key[i] != key[i - 1]]

    # 1) weights at every rebalance date (estimation done once per date)
    W = {m: {} for m in methods}
    for j, i in enumerate(rebal):
        window = prices.iloc[max(0, i - lookback_days): i + 1]  # up to the close BEFORE day idx[i]
        mu, cov, rets = estimate_inputs(window, cfg)
        for m in methods:
            try:
                W[m][idx[i]] = optimize(m, mu, cov, rets, cfg).values
            except Exception:
                W[m][idx[i]] = equal_weight(len(cov))
        if progress:
            progress((j + 1) / len(rebal))

    # 2) daily simulation with drifting weights and turnover costs
    R = daily.values
    rebal_set = set(rebal)
    out, turnover, weights = {}, {}, {}
    for m in methods:
        pr = np.zeros(len(idx) - start)
        w, tos = None, []
        for k, i in enumerate(range(start, len(idx))):
            cost = 0.0
            if i in rebal_set:
                w_new = W[m][idx[i]]
                to = np.abs(w_new - (0 if w is None else w)).sum()
                if w is not None:
                    tos.append(to / 2)
                cost = to * tc_bps / 1e4
                w = w_new
            rp = w @ R[i]
            pr[k] = rp - cost
            w = w * (1 + R[i]) / (1 + rp)
        out[m] = pd.Series(pr, index=idx[start:])
        turnover[m] = float(np.mean(tos)) if tos else 0.0
        weights[m] = pd.DataFrame(W[m], index=prices.columns).T
    return pd.DataFrame(out), turnover, weights
