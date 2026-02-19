import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st

@st.cache_data(ttl=3600, show_spinner="Downloading market data...")
def download_prices(tickers: list[str], period: str = "max") -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers."""
    if not tickers:
        return pd.DataFrame()
    data = yf.download(tickers, period=period, auto_adjust=True)
    if data.empty:
        return pd.DataFrame()
        
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.levels[0]:
             prices = data["Close"]
        else:
             # Fallback if structure is different
             try:
                 prices = data.xs('Close', level=0, axis=1)
             except KeyError:
                 # If only one ticker and strict structure isn't there or yfinance changed
                 # Try to just get the 'Close' column if simple index
                 if "Close" in data.columns:
                     prices = data[["Close"]]
                 else:
                     return data # Return as is if confusing, but validation usually catches
                     
        # Ensure we have a dataframe with tickers as columns
        if len(tickers) == 1 and isinstance(prices, pd.Series):
             prices = prices.to_frame(name=tickers[0])
        elif len(tickers) == 1 and isinstance(prices, pd.DataFrame) and prices.shape[1] == 1:
             prices.columns = tickers

    else:
        # Simple dataframe (1 ticker)
        if "Close" in data.columns:
            prices = data[["Close"]]
            prices.columns = tickers
        else:
            prices = data

    return prices.dropna(how="all")


def compute_features(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute ML features per ticker from price history.
    Returns dict: {ticker: DataFrame of features with DatetimeIndex}
    """
    feature_dict = {}
    for ticker in prices.columns:
        s = prices[ticker].dropna()
        if len(s) < 260:  # need at least 1 year
            continue

        df = pd.DataFrame(index=s.index)

        # Returns at multiple horizons
        for w in [5, 21, 63, 126, 252]:
            df[f"ret_{w}d"] = s.pct_change(w)

        # Rolling volatility
        for w in [21, 63, 126]:
            df[f"vol_{w}d"] = s.pct_change().rolling(w).std() * np.sqrt(252)

        # Rolling Sharpe (annualized)
        ret_daily = s.pct_change()
        for w in [63, 126]:
            roll_mean = ret_daily.rolling(w).mean() * 252
            roll_std = ret_daily.rolling(w).std() * np.sqrt(252)
            df[f"sharpe_{w}d"] = roll_mean / (roll_std + 1e-8)

        # RSI (14-day)
        delta = s.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-8)
        df["rsi_14"] = 100 - (100 / (1 + rs))

        # Target: 1-week forward return
        df["target_1w"] = s.pct_change(5).shift(-5)

        df["ticker"] = ticker
        feature_dict[ticker] = df.dropna()

    return feature_dict


def get_latest_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Get the most recent feature row per ticker (for live prediction).
    Returns DataFrame with tickers as index, features as columns.
    """
    feature_dict = compute_features(prices)
    rows = []
    for ticker, df in feature_dict.items():
        # Drop target column — we're predicting, not training
        if df.empty:
            continue
        cols = [c for c in df.columns if c not in ["target_1w", "ticker"]]
        latest = df[cols].iloc[-1]
        latest.name = ticker
        rows.append(latest)
    return pd.DataFrame(rows) if rows else pd.DataFrame()
