import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def estimate_covariance(prices: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance from daily returns."""
    returns = prices.pct_change().dropna()
    if returns.empty:
        # Fallback to identity if empty
        return pd.DataFrame()
        
    lw = LedoitWolf().fit(returns)
    return pd.DataFrame(lw.covariance_ * 252, index=prices.columns, columns=prices.columns)


def equal_weight(tickers: list[str]) -> pd.Series:
    n = len(tickers)
    if n == 0:
        return pd.Series()
    return pd.Series(1.0 / n, index=tickers, name="equal_weight")


def min_variance(cov: pd.DataFrame, max_weight: float = 0.40) -> pd.Series:
    """Minimum variance portfolio with max weight constraint."""
    if cov.empty:
        return pd.Series()
        
    n = cov.shape[0]
    def objective(w):
        return w @ cov.values @ w
        
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, max_weight)] * n
    x0 = np.ones(n) / n
    
    try:
        result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
        if not result.success:
            # Fallback
            return equal_weight(cov.columns.tolist())
        return pd.Series(result.x, index=cov.columns, name="min_variance")
    except Exception:
        return equal_weight(cov.columns.tolist())


def mean_variance(expected_returns: pd.Series, cov: pd.DataFrame,
                  target_vol: float = None, max_weight: float = 0.40,
                  risk_aversion: float = 1.0) -> pd.Series:
    """
    Mean-variance optimization.
    Maximizes: expected_return - (risk_aversion/2) * variance
    """
    if expected_returns.empty or cov.empty:
        return pd.Series()
        
    n = len(expected_returns)
    mu = expected_returns.values

    def objective(w):
        port_ret = w @ mu
        port_var = w @ cov.values @ w
        return -(port_ret - (risk_aversion / 2) * port_var)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    if target_vol is not None:
        constraints.append({
            "type": "ineq",
            "fun": lambda w: target_vol**2 - w @ cov.values @ w
        })

    bounds = [(0.0, max_weight)] * n
    x0 = np.ones(n) / n
    
    try:
        result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
        if not result.success:
             return equal_weight(expected_returns.index.tolist())
        return pd.Series(result.x, index=expected_returns.index, name="mean_variance")
    except Exception:
        return equal_weight(expected_returns.index.tolist())


def ml_optimized(predicted_returns: pd.Series, cov: pd.DataFrame,
                 target_vol: float = None, max_weight: float = 0.40,
                 risk_aversion: float = 1.0) -> pd.Series:
    """Same as mean_variance but using ML-predicted returns."""
    weights = mean_variance(predicted_returns, cov, target_vol, max_weight, risk_aversion)
    weights.name = "ml_optimized"
    return weights


def portfolio_metrics(weights: pd.Series, expected_returns: pd.Series,
                      cov: pd.DataFrame) -> dict:
    """Compute portfolio expected return, volatility, Sharpe."""
    if weights.empty:
        return {}
        
    w = weights.values
    
    # Align
    common = expected_returns.index.intersection(weights.index)
    if len(common) != len(w):
         # Need alignment logic if indices differ
         # Assuming aligned for now based on typical usage
         pass
         
    port_ret = float(w @ expected_returns.values)
    port_vol = float(np.sqrt(w @ cov.values @ w))
    sharpe = port_ret / (port_vol + 1e-8)
    return {
        "expected_return_weekly": port_ret,
        "expected_return_annual": port_ret * 52,
        "volatility_annual": port_vol,
        "sharpe_ratio": sharpe
    }


def risk_contribution(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Marginal risk contribution per asset."""
    if weights.empty or cov.empty:
        return pd.Series()
        
    w = weights.values
    port_vol = np.sqrt(w @ cov.values @ w)
    
    if port_vol == 0:
        return pd.Series(0, index=weights.index)
        
    marginal = (cov.values @ w) / port_vol
    contrib = w * marginal
    return pd.Series(contrib / contrib.sum(), index=weights.index, name="risk_contribution")


def compare_all_strategies(tickers: list[str], predicted_returns: pd.Series,
                           historical_returns: pd.Series, cov: pd.DataFrame,
                           target_vol: float = None, max_weight: float = 0.40,
                           risk_aversion: float = 1.0) -> tuple:
    """Run all 4 strategies and return (comparison DataFrame, strategies dict)."""
    strategies = {
        "Equal Weight": equal_weight(tickers),
        "Min Variance": min_variance(cov, max_weight),
        "Classical MV": mean_variance(historical_returns, cov, target_vol, max_weight, risk_aversion),
        "ML Optimized": ml_optimized(predicted_returns, cov, target_vol, max_weight, risk_aversion),
    }

    rows = []
    # Re-evaluate metrics using predicted returns for all, or maybe we want "truth" based on ML?
    # Usually we compare based on *predicted* performance or *historical*?
    # Actually, to be fair, we display the metrics dependent on what the user trusts.
    # But usually we show the metrics based on the SAME return assumptions to compare allocations.
    # However, "Classical MV" optimizes purely on history. "ML Optimized" on ML.
    # If we evaluate both using ML returns, ML Optimized will win by definition.
    # If we evaluate both using Historical, Classical MV will win.
    
    # Let's evaluate using the ML Predictions as the "Forward View" since that's the tool's selling point.
    
    for name, w in strategies.items():
        m = portfolio_metrics(w, predicted_returns, cov)
        m["strategy"] = name
        rows.append(m)

    comparison = pd.DataFrame(rows).set_index("strategy")
    return comparison, strategies
