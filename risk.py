import numpy as np
import pandas as pd
from scipy.stats import norm


# --- Historical crisis periods (approximate) ---
CRISIS_SCENARIOS = {
    "2008 Financial Crisis": ("2008-09-01", "2009-03-09"),
    "COVID Crash (2020)": ("2020-02-19", "2020-03-23"),
    "2022 Rate Shock": ("2022-01-03", "2022-10-12"),
    "Dot-com Bust": ("2000-03-24", "2002-10-09"),
    "Euro Debt Crisis": ("2011-07-01", "2011-11-25"),
}


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical VaR at given confidence level (negative number = loss)."""
    if returns.empty:
        return 0.0
    return float(np.percentile(returns, (1 - confidence) * 100))


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Parametric (Gaussian) VaR."""
    if returns.empty:
        return 0.0
    mu = returns.mean()
    sigma = returns.std()
    return float(mu + sigma * norm.ppf(1 - confidence))


def monte_carlo_var(returns: pd.Series, confidence: float = 0.95,
                    n_sims: int = 10000) -> float:
    """Monte Carlo VaR using bootstrap."""
    if returns.empty:
        return 0.0
    mu = returns.mean()
    sigma = returns.std()
    simulated = np.random.normal(mu, sigma, n_sims)
    return float(np.percentile(simulated, (1 - confidence) * 100))


def compute_portfolio_returns(prices: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Compute weighted portfolio daily returns."""
    common = prices.columns.intersection(weights.index)
    if common.empty:
        return pd.Series()
    
    daily_ret = prices[common].pct_change().dropna()
    w = weights[common].values
    
    # alignment check
    if daily_ret.shape[1] != len(w):
         # Should not happen due to intersection logic, but safety first
         return pd.Series()
         
    return daily_ret @ w


def compute_var(portfolio_returns: pd.Series, confidence: float = 0.95) -> dict:
    """Compute all 3 VaR methods."""
    return {
        "Historical VaR": historical_var(portfolio_returns, confidence),
        "Parametric VaR": parametric_var(portfolio_returns, confidence),
        "Monte Carlo VaR": monte_carlo_var(portfolio_returns, confidence),
    }


def stress_test(prices: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """
    Apply historical crisis scenarios.
    Returns DataFrame: scenario → portfolio return during that period.
    """
    results = []
    for scenario, (start, end) in CRISIS_SCENARIOS.items():
        try:
            # Slicing with strings works if index is DatetimeIndex
            period_prices = prices.loc[start:end]
            if len(period_prices) < 5:
                continue
                
            common = period_prices.columns.intersection(weights.index)
            if len(common) == 0:
                continue
                
            # Total return over the period = (End Price / Start Price) - 1
            # We calculate this per asset then weight it
            period_returns = period_prices[common].iloc[-1] / period_prices[common].iloc[0] - 1
            portfolio_return = float((period_returns * weights[common]).sum())
            
            results.append({
                "scenario": scenario,
                "period": f"{start} to {end}",
                "portfolio_return": portfolio_return,
            })
        except (KeyError, IndexError):
            continue
            
    return pd.DataFrame(results)


def custom_stress_test(prices: pd.DataFrame, weights: pd.Series,
                       shocks: dict[str, float]) -> float:
    """
    Apply custom shocks: {ticker: pct_change}.
    Returns portfolio return under shock.
    """
    common = set(weights.index) & set(shocks.keys())
    portfolio_return = sum(weights[t] * shocks[t] for t in common)
    return float(portfolio_return)


def max_drawdown(portfolio_returns: pd.Series) -> float:
    """Compute maximum drawdown from daily returns."""
    if portfolio_returns.empty:
        return 0.0
    cumulative = (1 + portfolio_returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return float(drawdown.min())
