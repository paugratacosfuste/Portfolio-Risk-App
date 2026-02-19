# PortfolioRisk Lab 📊

![Status](https://img.shields.io/badge/Status-Prototype-blue) 
![Stack](https://img.shields.io/badge/Stack-Streamlit%20|%20XGBoost%20|%20Python-green)

An AI-powered portfolio construction and risk analysis tool prototype. This application guides investors through a goal-oriented decision journey, using Machine Learning to predict short-term asset returns and optimize allocations against traditional baselines.

## 🚀 Features

- **AI Return Prediction**: Uses XGBoost trained on 20+ years of market data to forecast 1-week forward returns.
- **Goal-Based Optimization**: Customizes portfolios based on risk tolerance (Conservative, Moderate, Aggressive) and investment horizon.
- **Smart Comparison**: benchmarks the AI-optimized portfolio against Equal-Weight, Minimum Variance, and Classical Mean-Variance strategies.
- **Stress Testing**: Simulates portfolio performance during historical crises (2008 Crash, COVID-19, Dot-com Bust).
- **Transparency**: Advanced mode reveals SHAP values (feature importance) to explain *why* the AI likes specific assets.

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone git@github.com:paugratacosfuste/Portfolio-Risk-App.git
   cd Portfolio-Risk-App
   ```

2. **Set up the environment:**
   ```bash
   python3 -m venv portfolio-risk-app-env
   source portfolio-risk-app-env/bin/activate
   pip install -r requirements.txt
   ```
   *(Note: On macOS, you may need `brew install libomp` for XGBoost support)*

3. **Train the model (First time only):**
   ```bash
   python train_model.py
   ```
   This downloads data, trains the XGBoost model, and saves artifacts to `models/`.

## ▶️ Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

### User Journey
1. **Set Goals**: Enter investment amount, risk tolerance, and select reliable assets (e.g., AAPL, MSFT, SPY).
2. **Analysis**: The AI computes optimal weights and compares them to standard strategies.
3. **Stress Test**: See how much you would have lost in 2008 or 2020 with this allocation.
4. **Deep Dive**: Toggle "Advanced Mode" in the sidebar to view SHAP explanations and backtest metrics.

## 🏗️ Architecture

- **Frontend**: Streamlit (Python-based UI).
- **Data Layer**: `yfinance` for real-time market data, cached locally.
- **ML Engine**: `scikit-learn` & `xgboost` for return prediction.
- **Risk Engine**: `scipy.optimize` for portfolio construction (Ledoit-Wolf covariance) and VaR calculations.

**File Structure:**
- `app.py`: Main application logic.
- `train_model.py`: Offline training pipeline.
- `predict.py`: Inference and SHAP explanation logic.
- `optimize.py`: Portfolio optimization algorithms.
- `risk.py`: Value-at-Risk and Stress Testing logic.
- `features.py`: Technical indicator calculation.

## 📝 License

For educational and prototyping purposes only. Not financial advice.
