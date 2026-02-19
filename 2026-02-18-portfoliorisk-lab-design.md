# PortfolioRisk Lab — Design Document

**Date:** 2026-02-18
**Author:** Pau Gratacós Fusté
**Status:** Approved
**Assignment:** PDAI Assignment 1 — Prototyping with Streamlit

---

## 1. Purpose

An ML-powered portfolio construction and risk analysis tool that **guides users through a decision journey**: define goals → receive ML-optimized allocation → explore and adjust → stress test → understand model transparency.

**Not a dashboard.** A goal-oriented decision-support prototype.

**Target users:**
- Individual investors (Simple mode): guided, plain-language, accessible
- Portfolio managers (Advanced mode): full model transparency, SHAP, configurable constraints

**Dual-audience mechanism:** A Simple/Advanced toggle in the sidebar controls complexity across all screens. Same ML engine underneath.

---

## 2. Core User Flow

```
Step 1: Set Your Goals
  → Investment amount, risk tolerance, time horizon, constraints
  → "Build My Portfolio" button

Step 2: Your Recommended Portfolio
  → ML-optimized allocation with explanation
  → Adjust & Explore: live what-if sliders
  → Comparison vs. baselines (equal-weight, min-variance, classical MV)

Step 3: Stress Test Your Portfolio
  → Historical crisis scenarios (2008, COVID, rate shock)
  → Personalized loss amounts in user's currency
  → Custom scenario builder (Advanced)

Step 4: Model Transparency (Advanced only)
  → Backtest results, feature importance, accuracy metrics
  → Honest disclaimers
  → Download report
```

---

## 3. Data Layer

- **Source:** yfinance — real market data
- **History:** max available (20+ years for major tickers)
- **Tickers:** any valid yfinance ticker, user types freely (validated on the fly)
- **Feature engineering:**
  - Momentum: 1w, 1m, 3m, 6m, 12m returns
  - Rolling volatility (multiple windows)
  - Rolling Sharpe ratio
  - Volume trends
  - RSI (Relative Strength Index)
  - Macro indicators if available for free
- **Prediction target:** 1-week forward return (%)
- **Caching:** `@st.cache_data` to avoid re-downloading

---

## 4. ML Layer

### Return Prediction Model
- **Algorithm:** XGBoost Regressor
- **Target:** 1-week forward return (%)
- **Features:** momentum signals, volatility, volume, RSI, macro
- **Training:** offline, exported via joblib
- **Explainability:** SHAP waterfall per ticker — "why does the model predict this?"
- **Honest framing:** model shows what features suggest, doesn't claim to beat the market. Side-by-side comparison with baselines proves where ML adds value and where it doesn't.

### Risk Estimation
- Ledoit-Wolf shrinkage covariance estimation (better than naive sample covariance)
- Historical VaR, Parametric VaR, Monte Carlo VaR

### Portfolio Optimizer
- scipy.optimize with constraints from user goals:
  - Max/min weight per asset
  - Target volatility (derived from risk tolerance)
  - Time horizon influences return/risk weighting
- Generates 4 portfolio variants for comparison:
  1. Equal-weight
  2. Minimum variance
  3. Classical mean-variance (historical returns)
  4. ML-optimized (XGBoost return estimates + shrinkage covariance)

---

## 5. Screen Details

### Sidebar (persistent)
- Mode toggle: Simple / Advanced
- Portfolio summary card (updates live): total value, expected return, risk score
- "Start Over" button

### Step 1: Set Your Goals
- Investment amount (number_input)
- Risk tolerance (slider: Conservative → Moderate → Aggressive)
- Time horizon (selectbox: 1 month, 3 months, 6 months, 1 year)
- Ticker selection (multiselect, type any ticker)
- Constraints (Advanced only): max weight per asset, excluded sectors
- **"Build My Portfolio" button**

### Step 2: Your Recommended Portfolio
- **Simple:** pie chart + plain-language summary with personalized numbers
- **Advanced adds:** SHAP explanations per ticker, 4-way comparison table, efficient frontier plot
- **What-if section:** sliders per ticker to adjust weights, live metric updates with before/after delta

### Step 3: Stress Test Your Portfolio
- **Simple:** 3 scenario cards with personalized loss in user's currency
- **Advanced adds:** Monte Carlo VaR distribution, custom scenario builder, risk decomposition per scenario
- Plain-language takeaway summarizing vulnerability

### Step 4: Model Transparency (Advanced only, expander)
- Backtest: ML vs. baselines over rolling windows
- Feature importance bar chart
- Prediction vs. actual scatter
- Honest disclaimer
- Download button (CSV/PDF export)

---

## 6. Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| Data | yfinance, pandas |
| ML Model | XGBoost (scikit-learn API) |
| Risk Estimation | Ledoit-Wolf (sklearn.covariance) |
| Optimization | scipy.optimize.minimize |
| Explainability | SHAP |
| Visualization | Plotly |
| Model export | joblib |
| Caching | @st.cache_data |

---

## 7. Streamlit Widgets (beyond class coverage)

- `st.form` + `st.form_submit_button` — Step 1 goal input
- `st.tabs` — navigation between steps
- `st.toggle` — Simple/Advanced mode
- `st.metric` — portfolio KPIs with delta
- `st.slider` — risk tolerance + what-if weight adjustments
- `st.multiselect` — ticker selection
- `st.plotly_chart` — all visualizations
- `st.expander` — model transparency section
- `st.columns` — layout
- `st.number_input` — investment amount, constraints
- `st.download_button` — export report
- `st.selectbox` — time horizon
- `st.progress` or custom gauge — risk score visualization

---

## 8. File Structure

```
portfoliorisk-lab/
├── README.md
├── requirements.txt
├── app.py                      # Main Streamlit app (UI + flow)
├── predict.py                  # Prediction logic (separate from UI)
├── optimize.py                 # Portfolio optimization logic
├── risk.py                     # VaR, stress testing, risk decomposition
├── features.py                 # Feature engineering from yfinance data
├── train_model.py              # Offline training script
├── notebooks/
│   └── eda_and_training.ipynb  # EDA + model development
├── models/
│   ├── xgb_return_model.joblib
│   └── shap_explainer.joblib
├── data/
│   └── processed/              # Cached feature data
├── assets/
│   └── screenshot.png
└── docs/
    └── process_report.pdf      # 2-page deliverable
```

---

## 9. Deliverables (Assignment 1)

1. **GitHub repo** — clean README with screenshot, setup instructions, architecture description
2. **Video demo or Streamlit Cloud link** — showing the full user journey (Steps 1-4)
3. **2-page process report** — idea, data/model pipeline, prototyping decisions, AI usage

---

## 10. CV Bullets (post-completion)

- Developed an ML-powered portfolio construction tool (Streamlit) using XGBoost to predict 1-week forward returns with SHAP explainability, comparing ML-optimized allocations against equal-weight, minimum-variance, and classical mean-variance baselines.
- Implemented goal-oriented UX with dual Simple/Advanced modes, stress testing across historical crisis scenarios (2008, COVID, 2022 rate shock), and live what-if portfolio weight adjustment.
- Designed transparent model evaluation framework with rolling backtests and honest performance comparison, demonstrating where ML adds value over traditional portfolio construction methods.

---

## 11. Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| ML return predictions are poor | Honest comparison with baselines — the tool's value is transparency, not accuracy |
| yfinance rate limits or downtime | Cache aggressively, provide fallback sample data |
| Scope creep | Steps 1-3 are MVP; Step 4 is stretch goal |
| "Just a dashboard" criticism | Goal-oriented flow with personalized recommendations, not passive data display |
| Interview challenge: "returns are unpredictable" | Frame as decision-support, show where ML does/doesn't beat baselines |
