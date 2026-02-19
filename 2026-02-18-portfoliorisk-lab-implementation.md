# PortfolioRisk Lab — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an ML-powered portfolio construction and risk analysis Streamlit prototype with a goal-oriented user flow (goals → recommendation → stress test → transparency).

**Architecture:** Streamlit app with modular Python backend. Offline model training (XGBoost for 1-week return prediction) produces joblib artifacts loaded at runtime. Separate modules for features, prediction, optimization, and risk. yfinance for real market data with aggressive caching.

**Tech Stack:** Streamlit, yfinance, XGBoost, scikit-learn, SHAP, Plotly, scipy.optimize, pandas, numpy, joblib

---

## Build Order Strategy

We build **vertically** — a working end-to-end slice first, then add depth:

1. **Tasks 1-2:** Project setup + data pipeline (yfinance + feature engineering)
2. **Task 3:** Model training (offline XGBoost + SHAP explainer export)
3. **Task 4:** Portfolio optimizer (scipy)
4. **Task 5:** Risk engine (VaR + stress tests)
5. **Tasks 6-9:** Streamlit UI (Step 1 → Step 2 → Step 3 → Step 4)
6. **Task 10:** Simple/Advanced toggle wiring
7. **Task 11:** Polish, README, final verification

**MVP checkpoint after Task 7:** Steps 1-2 of the user flow working = a submittable prototype. Steps 3-4 and the toggle are stretch.

---

### Task 1: Project Scaffolding

**Files:**
- Create: `portfoliorisk-lab/requirements.txt`
- Create: `portfoliorisk-lab/app.py` (skeleton)
- Create: `portfoliorisk-lab/.gitignore`

**Step 1: Create project directory and requirements**

```
portfoliorisk-lab/
├── app.py
├── requirements.txt
├── .gitignore
├── features.py
├── predict.py
├── optimize.py
├── risk.py
├── train_model.py
└── models/
```

`requirements.txt`:
```
streamlit>=1.30.0
yfinance>=0.2.30
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
shap>=0.43.0
plotly>=5.18.0
scipy>=1.11.0
joblib>=1.3.0
```

`.gitignore`:
```
__pycache__/
*.pyc
.DS_Store
data/raw/
*.csv
.env
```

**Step 2: Create minimal app.py skeleton**

```python
import streamlit as st

st.set_page_config(
    page_title="PortfolioRisk Lab",
    page_icon="📊",
    layout="wide"
)

st.title("📊 PortfolioRisk Lab")
st.write("ML-powered portfolio construction & risk analysis")
```

**Step 3: Verify it runs**

```bash
cd portfoliorisk-lab
pip install -r requirements.txt
streamlit run app.py
```

Expected: App loads with title in browser.

**Step 4: Commit**

```bash
git init
git add .
git commit -m "feat: project scaffolding"
```

---

### Task 2: Data Pipeline & Feature Engineering

**Files:**
- Create: `features.py`

**Purpose:** Download price data from yfinance, compute ML features (momentum, volatility, RSI, volume trends), return a clean feature DataFrame.

**Step 1: Implement `features.py`**

```python
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st

@st.cache_data(ttl=3600, show_spinner="Downloading market data...")
def download_prices(tickers: list[str], period: str = "max") -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers."""
    data = yf.download(tickers, period=period, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = tickers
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

        # Volume momentum (if available — may need separate download)
        # We'll add this if volume data is available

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
        latest = df.drop(columns=["target_1w", "ticker"]).iloc[-1]
        latest.name = ticker
        rows.append(latest)
    return pd.DataFrame(rows) if rows else pd.DataFrame()
```

**Step 2: Quick verification**

```python
# test in a python shell or notebook
from features import download_prices, compute_features, get_latest_features
prices = download_prices(["AAPL", "MSFT", "GOOGL"])
print(prices.shape)  # should be (5000+, 3)
feats = compute_features(prices)
print(feats["AAPL"].shape)  # should be (4000+, 14+)
latest = get_latest_features(prices)
print(latest)  # 3 rows, ~12 feature columns
```

**Step 3: Commit**

```bash
git add features.py
git commit -m "feat: data pipeline and feature engineering"
```

---

### Task 3: Model Training (Offline)

**Files:**
- Create: `train_model.py`
- Output: `models/xgb_return_model.joblib`, `models/feature_columns.joblib`

**Purpose:** Train XGBoost on historical features from a broad universe of tickers. Export model + SHAP explainer.

**Step 1: Implement `train_model.py`**

```python
"""
Offline training script. Run once to produce model artifacts.
Usage: python train_model.py
"""
import os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
import shap
import joblib

from features import download_prices, compute_features

# --- Config ---
TRAIN_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM",
    "JNJ", "V", "PG", "UNH", "HD", "MA", "DIS", "BAC", "XOM", "PFE",
    "KO", "PEP", "CSCO", "INTC", "WMT", "ABT", "MRK", "CVX", "ORCL",
    "TMO", "COST", "NKE", "LLY", "AMD", "QCOM", "TXN", "LOW", "UPS",
    "GS", "MS", "BLK", "SCHW", "AXP", "C", "USB", "WFC",
    "SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "VNQ"
]
MODEL_DIR = "models"

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Download and compute features
    print("Downloading price data...")
    prices = download_prices(TRAIN_TICKERS, period="max")
    print(f"Prices shape: {prices.shape}")

    print("Computing features...")
    feature_dict = compute_features(prices)

    # Combine all tickers into one training DataFrame
    all_data = []
    for ticker, df in feature_dict.items():
        all_data.append(df)
    combined = pd.concat(all_data, ignore_index=False)

    # Separate features and target
    feature_cols = [c for c in combined.columns if c not in ["target_1w", "ticker"]]
    X = combined[feature_cols].values
    y = combined["target_1w"].values

    # Remove any remaining NaN/inf
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]
    print(f"Training samples: {X.shape[0]}, Features: {X.shape[1]}")

    # Time-series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    mae_scores = []
    r2_scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42
        )
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        preds = model.predict(X_val)
        mae_scores.append(mean_absolute_error(y_val, preds))
        r2_scores.append(r2_score(y_val, preds))

    print(f"CV MAE: {np.mean(mae_scores):.6f} (+/- {np.std(mae_scores):.6f})")
    print(f"CV R²:  {np.mean(r2_scores):.4f} (+/- {np.std(r2_scores):.4f})")

    # Train final model on all data
    final_model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )
    final_model.fit(X, y, verbose=False)

    # SHAP explainer
    print("Computing SHAP explainer...")
    explainer = shap.TreeExplainer(final_model)

    # Save artifacts
    joblib.dump(final_model, os.path.join(MODEL_DIR, "xgb_return_model.joblib"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_columns.joblib"))
    joblib.dump(explainer, os.path.join(MODEL_DIR, "shap_explainer.joblib"))

    # Save CV metrics for display in app
    metrics = {
        "cv_mae_mean": float(np.mean(mae_scores)),
        "cv_mae_std": float(np.std(mae_scores)),
        "cv_r2_mean": float(np.mean(r2_scores)),
        "cv_r2_std": float(np.std(r2_scores)),
        "n_train_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": feature_cols,
        "train_tickers": TRAIN_TICKERS
    }
    joblib.dump(metrics, os.path.join(MODEL_DIR, "training_metrics.joblib"))

    print("Done! Artifacts saved to models/")

if __name__ == "__main__":
    main()
```

**Step 2: Run training**

```bash
python train_model.py
```

Expected: prints CV metrics, saves 4 files in `models/`.

**Step 3: Commit**

```bash
git add train_model.py models/
git commit -m "feat: offline model training with XGBoost + SHAP"
```

---

### Task 4: Prediction Module

**Files:**
- Create: `predict.py`

**Purpose:** Load trained model, predict 1-week returns from live features, generate SHAP explanations.

**Step 1: Implement `predict.py`**

```python
import numpy as np
import pandas as pd
import joblib
import shap

MODEL_PATH = "models/xgb_return_model.joblib"
FEATURES_PATH = "models/feature_columns.joblib"
SHAP_PATH = "models/shap_explainer.joblib"
METRICS_PATH = "models/training_metrics.joblib"


def load_model():
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURES_PATH)
    explainer = joblib.load(SHAP_PATH)
    metrics = joblib.load(METRICS_PATH)
    return model, feature_cols, explainer, metrics


def predict_returns(model, feature_cols, latest_features: pd.DataFrame) -> pd.Series:
    """Predict 1-week forward returns for each ticker."""
    X = latest_features[feature_cols].values
    preds = model.predict(X)
    return pd.Series(preds, index=latest_features.index, name="predicted_1w_return")


def explain_predictions(explainer, feature_cols, latest_features: pd.DataFrame) -> dict:
    """
    Generate SHAP values for each ticker's prediction.
    Returns dict: {ticker: shap.Explanation}
    """
    X = latest_features[feature_cols].values
    shap_values = explainer.shap_values(X)

    explanations = {}
    for i, ticker in enumerate(latest_features.index):
        exp = shap.Explanation(
            values=shap_values[i],
            base_values=explainer.expected_value,
            data=X[i],
            feature_names=feature_cols
        )
        explanations[ticker] = exp
    return explanations
```

**Step 2: Quick verification**

```python
from predict import load_model, predict_returns, explain_predictions
from features import download_prices, get_latest_features

model, feature_cols, explainer, metrics = load_model()
prices = download_prices(["AAPL", "MSFT"])
latest = get_latest_features(prices)
preds = predict_returns(model, feature_cols, latest)
print(preds)  # should show predicted returns per ticker
expl = explain_predictions(explainer, feature_cols, latest)
print(expl["AAPL"])  # should show SHAP explanation object
```

**Step 3: Commit**

```bash
git add predict.py
git commit -m "feat: prediction module with SHAP explanations"
```

---

### Task 5: Portfolio Optimizer

**Files:**
- Create: `optimize.py`

**Purpose:** Given expected returns and a covariance matrix, compute optimal portfolio weights under constraints. Also provide baselines (equal-weight, min-variance, classical MV).

**Step 1: Implement `optimize.py`**

```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def estimate_covariance(prices: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance from daily returns."""
    returns = prices.pct_change().dropna()
    lw = LedoitWolf().fit(returns)
    return pd.DataFrame(lw.covariance_ * 252, index=prices.columns, columns=prices.columns)


def equal_weight(tickers: list[str]) -> pd.Series:
    n = len(tickers)
    return pd.Series(1.0 / n, index=tickers, name="equal_weight")


def min_variance(cov: pd.DataFrame, max_weight: float = 0.40) -> pd.Series:
    """Minimum variance portfolio with max weight constraint."""
    n = cov.shape[0]
    def objective(w):
        return w @ cov.values @ w
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, max_weight)] * n
    x0 = np.ones(n) / n
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    return pd.Series(result.x, index=cov.columns, name="min_variance")


def mean_variance(expected_returns: pd.Series, cov: pd.DataFrame,
                  target_vol: float = None, max_weight: float = 0.40,
                  risk_aversion: float = 1.0) -> pd.Series:
    """
    Mean-variance optimization.
    Maximizes: expected_return - (risk_aversion/2) * variance
    """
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
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    return pd.Series(result.x, index=expected_returns.index, name="mean_variance")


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
    w = weights.values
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
    w = weights.values
    port_vol = np.sqrt(w @ cov.values @ w)
    marginal = (cov.values @ w) / port_vol
    contrib = w * marginal
    return pd.Series(contrib / contrib.sum(), index=weights.index, name="risk_contribution")


def compare_all_strategies(tickers: list[str], predicted_returns: pd.Series,
                           historical_returns: pd.Series, cov: pd.DataFrame,
                           target_vol: float = None, max_weight: float = 0.40,
                           risk_aversion: float = 1.0) -> pd.DataFrame:
    """Run all 4 strategies and return comparison DataFrame."""
    strategies = {
        "Equal Weight": equal_weight(tickers),
        "Min Variance": min_variance(cov, max_weight),
        "Classical MV": mean_variance(historical_returns, cov, target_vol, max_weight, risk_aversion),
        "ML Optimized": ml_optimized(predicted_returns, cov, target_vol, max_weight, risk_aversion),
    }

    rows = []
    for name, w in strategies.items():
        m = portfolio_metrics(w, predicted_returns, cov)
        m["strategy"] = name
        rows.append(m)

    comparison = pd.DataFrame(rows).set_index("strategy")
    return comparison, strategies
```

**Step 2: Quick verification**

```python
from optimize import *
import pandas as pd
import numpy as np

# Fake data for quick test
tickers = ["A", "B", "C"]
cov = pd.DataFrame(np.eye(3) * 0.04, index=tickers, columns=tickers)
pred_ret = pd.Series([0.01, 0.02, -0.005], index=tickers)
hist_ret = pd.Series([0.008, 0.015, 0.003], index=tickers)

comp, strats = compare_all_strategies(tickers, pred_ret, hist_ret, cov)
print(comp)  # 4 rows, metrics columns
print(strats["ML Optimized"])  # weights summing to 1.0
```

**Step 3: Commit**

```bash
git add optimize.py
git commit -m "feat: portfolio optimizer with 4 strategies"
```

---

### Task 6: Risk Engine

**Files:**
- Create: `risk.py`

**Purpose:** VaR (3 methods), stress testing with historical crises, risk decomposition.

**Step 1: Implement `risk.py`**

```python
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
    return float(np.percentile(returns, (1 - confidence) * 100))


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Parametric (Gaussian) VaR."""
    mu = returns.mean()
    sigma = returns.std()
    return float(mu + sigma * norm.ppf(1 - confidence))


def monte_carlo_var(returns: pd.Series, confidence: float = 0.95,
                    n_sims: int = 10000) -> float:
    """Monte Carlo VaR using bootstrap."""
    mu = returns.mean()
    sigma = returns.std()
    simulated = np.random.normal(mu, sigma, n_sims)
    return float(np.percentile(simulated, (1 - confidence) * 100))


def compute_portfolio_returns(prices: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Compute weighted portfolio daily returns."""
    common = prices.columns.intersection(weights.index)
    daily_ret = prices[common].pct_change().dropna()
    w = weights[common].values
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
            period_prices = prices.loc[start:end]
            if len(period_prices) < 5:
                continue
            common = period_prices.columns.intersection(weights.index)
            if len(common) == 0:
                continue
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
    cumulative = (1 + portfolio_returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return float(drawdown.min())
```

**Step 2: Quick verification**

```python
from risk import *
from features import download_prices
import pandas as pd

prices = download_prices(["AAPL", "MSFT", "GOOGL"])
weights = pd.Series([0.4, 0.3, 0.3], index=["AAPL", "MSFT", "GOOGL"])
port_ret = compute_portfolio_returns(prices, weights)
print(compute_var(port_ret))
print(stress_test(prices, weights))
print(max_drawdown(port_ret))
```

**Step 3: Commit**

```bash
git add risk.py
git commit -m "feat: risk engine with VaR, stress tests, drawdown"
```

---

### Task 7: Streamlit UI — Step 1 (Set Your Goals) + Step 2 (Recommendation)

**Files:**
- Modify: `app.py` (replace skeleton with full UI)

**This is the MVP task.** After this, the app is functional end-to-end.

**Step 1: Implement the full `app.py`**

This is the largest task. The app should:

1. Sidebar: mode toggle, portfolio summary
2. Step 1: goal input form (investment amount, risk tolerance, tickers, time horizon, constraints)
3. On "Build My Portfolio" click: run features → predict → optimize → display recommendation
4. Step 2: show recommended weights, comparison table, SHAP explanations, what-if sliders

Key implementation notes:
- Use `st.session_state` to persist portfolio between steps
- Use `st.form` for Step 1 inputs (submit triggers all computation)
- Use `st.tabs` for the step navigation
- Use `st.toggle` for Simple/Advanced
- Risk tolerance maps to `risk_aversion` parameter: Conservative=3.0, Moderate=1.0, Aggressive=0.3
- Risk tolerance also maps to `target_vol`: Conservative=0.10, Moderate=0.18, Aggressive=None (unconstrained)

The complete app.py code should follow the design document screen spec. Given the size, implement it iteratively:
- First get Step 1 form + Step 2 basic recommendation working
- Then add what-if sliders
- Then add comparison table and SHAP

**Step 2: Run and verify**

```bash
streamlit run app.py
```

Expected: Full user flow from goal setting to recommendation display.

**Step 3: Commit**

```bash
git add app.py
git commit -m "feat: core UI with goal-setting and ML recommendation"
```

---

### Task 8: Streamlit UI — Step 3 (Stress Testing)

**Files:**
- Modify: `app.py` (add stress test tab)

**Step 1: Add stress test tab content**

- Use `risk.stress_test()` and `risk.compute_var()` with the user's portfolio weights
- Simple mode: 3 scenario cards with personalized loss amounts (investment_amount × portfolio_return)
- Advanced mode: full table + VaR numbers + Monte Carlo distribution histogram + custom scenario builder

**Step 2: Verify stress test tab works**

```bash
streamlit run app.py
```

**Step 3: Commit**

```bash
git add app.py
git commit -m "feat: stress testing tab with crisis scenarios"
```

---

### Task 9: Streamlit UI — Step 4 (Model Transparency)

**Files:**
- Modify: `app.py` (add transparency section)

**Step 1: Add model transparency section**

- Only visible in Advanced mode (use `st.expander` or conditional display)
- Show training metrics from `training_metrics.joblib`
- Feature importance bar chart (from XGBoost feature_importances_)
- Honest disclaimer text
- Download button: export portfolio analysis as CSV

**Step 2: Verify**

```bash
streamlit run app.py
```

**Step 3: Commit**

```bash
git add app.py
git commit -m "feat: model transparency and download"
```

---

### Task 10: Simple/Advanced Toggle Wiring

**Files:**
- Modify: `app.py`

**Step 1: Ensure toggle controls all conditional displays**

Go through every section and verify:
- Simple mode hides: SHAP charts, comparison table, VaR breakdown, custom scenario builder, feature importance, constraints inputs
- Simple mode shows: plain-language summaries, simplified charts, guided defaults
- Advanced mode shows everything

**Step 2: Test both modes end-to-end**

**Step 3: Commit**

```bash
git add app.py
git commit -m "feat: simple/advanced mode toggle wiring"
```

---

### Task 11: Polish, README, Final Verification

**Files:**
- Create: `README.md`
- Review all files

**Step 1: Write README**

Include:
- Project title + description
- Screenshot (take one after polishing)
- Setup instructions (pip install, train model, run app)
- Architecture diagram (text-based or simple)
- Tech stack
- Features list
- Disclaimer ("Not financial advice")
- Author info + link to CV/portfolio

**Step 2: Final polish**

- Add `st.set_page_config` with favicon and layout
- Add disclaimer at bottom of app
- Test with edge cases: 1 ticker, 20 tickers, unknown ticker
- Check responsiveness (narrow browser window)

**Step 3: Create video demo or deploy to Streamlit Cloud**

Option A (faster): Screen record 2-3 min demo walking through Steps 1-4
Option B (better): Deploy to Streamlit Cloud (connect GitHub repo)

**Step 4: Final commit**

```bash
git add .
git commit -m "docs: README, polish, final version"
git push origin main
```

---

## Priority / Cut Guide

If time is tight, here's what to cut (in order):

| Priority | Feature | Cut? |
|----------|---------|------|
| P0 (must ship) | Steps 1-2: goals + recommendation | Never cut |
| P0 (must ship) | ML predictions + optimizer | Never cut |
| P1 (high value) | Step 3: stress testing | Cut last |
| P1 (high value) | Simple/Advanced toggle | Simplify: just build Advanced mode |
| P2 (nice to have) | Step 4: model transparency | Cut if needed |
| P2 (nice to have) | SHAP per-ticker explanations | Cut if needed |
| P2 (nice to have) | What-if weight sliders | Cut if needed |
| P3 (stretch) | Custom stress scenario builder | Cut freely |
| P3 (stretch) | PDF export | Cut freely |

---

## Timeline (1 week)

| Day | Tasks | Milestone |
|-----|-------|-----------|
| 1 | Tasks 1-2: scaffolding + data pipeline | Data flowing |
| 2 | Task 3: model training | Model trained + exported |
| 3 | Tasks 4-5: predict + optimize + risk modules | Backend complete |
| 4 | Task 7: core UI (Steps 1-2) | **MVP: working prototype** |
| 5 | Tasks 8-9: stress test + transparency tabs | Full feature set |
| 6 | Tasks 10-11: toggle wiring + polish + README | Polished app |
| 7 | Video/deploy + 2-page report | **Submission ready** |
