import numpy as np
import pandas as pd
import joblib
import shap
import os

# Use relative paths assuming this is imported from app.py or run in root
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_return_model.joblib")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_columns.joblib")
SHAP_PATH = os.path.join(MODEL_DIR, "shap_explainer.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run train_model.py first.")
        
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURES_PATH)
    explainer = joblib.load(SHAP_PATH)
    metrics = joblib.load(METRICS_PATH)
    return model, feature_cols, explainer, metrics


def predict_returns(model, feature_cols, latest_features: pd.DataFrame) -> pd.Series:
    """Predict 1-week forward returns for each ticker."""
    if latest_features.empty:
        return pd.Series()
        
    # Ensure columns match training order using reindex, fillna with 0 if missing (shouldn't happen with correct usage)
    X = latest_features.reindex(columns=feature_cols).fillna(0).values
    preds = model.predict(X)
    return pd.Series(preds, index=latest_features.index, name="predicted_1w_return")


def explain_predictions(explainer, feature_cols, latest_features: pd.DataFrame) -> dict:
    """
    Generate SHAP values for each ticker's prediction.
    Returns dict: {ticker: shap.Explanation}
    """
    if latest_features.empty:
        return {}

    X = latest_features.reindex(columns=feature_cols).fillna(0).values
    shap_values = explainer.shap_values(X)

    explanations = {}
    for i, ticker in enumerate(latest_features.index):
        # shap_values might be a list for some models, but usually array for XGB Regressor
        # TreeExplainer with XGBoost can return matrix
        values = shap_values[i]
        
        exp = shap.Explanation(
            values=values,
            base_values=explainer.expected_value,
            data=X[i],
            feature_names=feature_cols
        )
        explanations[ticker] = exp
    return explanations
