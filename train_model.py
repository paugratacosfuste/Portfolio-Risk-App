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
    
    if not all_data:
        print("No data found. Exiting.")
        return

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
            random_state=42,
            n_jobs=-1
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
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X, y, verbose=False)

    # SHAP explainer
    print("Computing SHAP explainer...")
    # Using TreeExplainer for XGBoost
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
