import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Local modules
import features
import predict
import optimize
import risk

# --- Page Config ---
st.set_page_config(
    page_title="PortfolioRisk Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Session State ---
if "portfolio_data" not in st.session_state:
    st.session_state.portfolio_data = None

# --- Sidebar ---
st.sidebar.title("⚙️ Configuration")
mode = st.sidebar.toggle("Advanced Mode", value=False)
st.sidebar.markdown("---")

if st.session_state.portfolio_data:
    p = st.session_state.portfolio_data
    st.sidebar.subheader("YOUR PORTFOLIO")
    st.sidebar.metric("Expected Return (Ann.)", f"{p['metrics']['expected_return_annual']:.1%}")
    st.sidebar.metric("Volatility (Ann.)", f"{p['metrics']['volatility_annual']:.1%}")
    st.sidebar.metric("Sharpe Ratio", f"{p['metrics']['sharpe_ratio']:.2f}")

    if st.sidebar.button("Start Over"):
        st.session_state.portfolio_data = None
        st.rerun()

# --- Main Page ---
st.title("📊 PortfolioRisk Lab")
st.markdown("### AI-Powered Portfolio Construction & Risk Analysis")

# --- Logic for Goal Setting ---
def run_analysis(tickers, investment, risk_tolerance, time_horizon):
    # 1. Map inputs to parameters
    risk_map = {
        "Conservative": {"target_vol": 0.10, "risk_aversion": 5.0},
        "Moderate": {"target_vol": 0.15, "risk_aversion": 2.0},
        "Aggressive": {"target_vol": None, "risk_aversion": 0.5},
    }
    params = risk_map.get(risk_tolerance, risk_map["Moderate"])

    with st.status("Analysing market data...", expanded=True) as status:
        # 2. Data & Features
        st.write("Fetching market data...")
        prices = features.download_prices(tickers)
        if prices.empty:
            st.error("Could not download data for selected tickers.")
            return None
        
        st.write("Computing ML features...")
        latest_features = features.get_latest_features(prices)
        
        # 3. Predict Weights
        st.write("Running AI return predictions...")
        # Load model only once if possible, or cache it
        @st.cache_resource
        def get_model():
            return predict.load_model()
            
        try:
            model, feature_cols, explainer, metrics = get_model()
            predicted_returns = predict.predict_returns(model, feature_cols, latest_features)
        except Exception as e:
            st.error(f"Error loading model or predicting: {e}")
            return None
        
        # 4. optimize
        st.write("Optimizing portfolio...")
        cov = optimize.estimate_covariance(prices)
        
        # We use a simple historical mean for the 'Classical' baseline to compare
        historical_returns = prices.pct_change().mean()
        
        comparison, strategies = optimize.compare_all_strategies(
            tickers, 
            predicted_returns, 
            historical_returns, 
            cov,
            target_vol=params["target_vol"],
            risk_aversion=params["risk_aversion"]
        )
        
        # Select the "ML Optimized" as the recommendation
        rec_weights = strategies["ML Optimized"]
        rec_metrics = optimize.portfolio_metrics(rec_weights, predicted_returns, cov)
        
        # 5. Risk Analysis
        st.write("Stress testing...")
        rec_ret_series = risk.compute_portfolio_returns(prices, rec_weights)
        var_metrics = risk.compute_var(rec_ret_series)
        stress_results = risk.stress_test(prices, rec_weights)
        
        # SHAP explanations
        try:
            shap_values = predict.explain_predictions(explainer, feature_cols, latest_features)
        except Exception:
            shap_values = {}
        
        status.update(label="Analysis Complete!", state="complete", expanded=False)
        
    return {
        "tickers": tickers,
        "prices": prices,
        "weights": rec_weights,
        "metrics": rec_metrics,
        "comparison": comparison,
        "strategies": strategies,
        "var_metrics": var_metrics,
        "stress_results": stress_results,
        "shap_values": shap_values,
        "predicted_returns": predicted_returns,
        "investment": investment
    }


# --- Step 1: Goal Setting (Display if no portfolio yet) ---

if not st.session_state.portfolio_data:
    st.info("👋 Welcome! Let's build a portfolio tailored to your goals.")
    
    with st.form("goal_form"):
        col1, col2 = st.columns(2)
        with col1:
            investment = st.number_input("Investment Amount ($)", value=10000, step=1000)
            risk_tol = st.select_slider("Risk Tolerance", options=["Conservative", "Moderate", "Aggressive"], value="Moderate")
        with col2:
            horizon = st.selectbox("Time Horizon", ["1 Month", "3 Months", "6 Months", "1 Year"])
            # Default tickers
            defaults = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "SPY", "TLT", "GLD"]
            tickers = st.multiselect("Select Assets (Stocks/ETFs)", 
                                     options=defaults + ["TSLA", "META", "JPM", "V", "DIS"],
                                     default=defaults)
            
        submitted = st.form_submit_button("🚀 Build My Portfolio", type="primary")
        
        if submitted:
            if not tickers:
                st.error("Please select at least one asset.")
            else:
                data = run_analysis(tickers, investment, risk_tol, horizon)
                if data:
                    st.session_state.portfolio_data = data
                    st.rerun()

else:
    # --- Results View ---
    data = st.session_state.portfolio_data
    
    # Navigation Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Recommendation", "⚡ Stress Test", "🔬 Model Transparency", "📄 Report"])
    
    # --- Tab 1: Recommendation ---
    with tab1:
        st.subheader("Your Optimized Portfolio")
        
        # Top metrics
        inv = data['investment']
        m = data['metrics']
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Projected Value (1Y)", f"${inv * (1 + m['expected_return_annual']):,.0f}", 
                  delta=f"{m['expected_return_annual']:.1%}")
        c2.metric("Annual Volatility", f"{m['volatility_annual']:.1%}")
        c3.metric("Sharpe Ratio", f"{m['sharpe_ratio']:.2f}")
        c4.metric("1-Week Forecast", f"{m['expected_return_weekly']:.2%}")
        
        # Charts
        col_charts1, col_charts2 = st.columns([1, 1])
        
        with col_charts1:
            st.markdown("#### Allocation")
            df_w = data['weights'].reset_index()
            df_w.columns = ['Asset', 'Weight']
            df_w = df_w[df_w['Weight'] > 0.001] # Filter tiny weights
            fig_pie = px.pie(df_w, values='Weight', names='Asset', hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col_charts2:
            st.markdown("#### Strategy Comparison")
            # Transform comparison df for plotting
            comp_df = data['comparison'].reset_index()
            # Simple bar chart of Returns vs Vol
            fig_bar = px.bar(comp_df, x='strategy', y='expected_return_annual', 
                             color='volatility_annual', 
                             labels={'expected_return_annual': 'Exp. Return', 'volatility_annual': 'Risk (Vol)'},
                             title="Return vs Risk by Strategy")
            st.plotly_chart(fig_bar, use_container_width=True)
            
        if mode: # Advanced
            st.markdown("#### Detailed Comparison Table")
            st.dataframe(data['comparison'].style.format("{:.2%}"), use_container_width=True)

    # --- Tab 2: Stress Test ---
    with tab2:
        st.subheader("Crisis Scenario Analysis")
        st.write(f"How would your ${inv:,.0f} portfolio perform during historical crashes?")
        
        stress = data['stress_results'] # columns: scenario, period, portfolio_return
        
        if not stress.empty:
            cols = st.columns(len(stress))
            for idx, row in stress.iterrows():
                loss = row['portfolio_return'] * inv
                color = "red" if loss < 0 else "green"
                with cols[idx % 3]: # Wrap around if many
                    st.metric(label=row['scenario'], 
                              value=f"${loss:,.0f}", 
                              delta=f"{row['portfolio_return']:.1%}")
                    st.caption(row['period'])
        
        st.markdown("### Risk Metrics (VaR)")
        var = data['var_metrics']
        c1, c2, c3 = st.columns(3)
        c1.metric("Historical VaR (95%)", f"{var['Historical VaR']:.2%}")
        c2.metric("Parametric VaR (95%)", f"{var['Parametric VaR']:.2%}")
        c3.metric("Monte Carlo VaR (95%)", f"{var['Monte Carlo VaR']:.2%}")
        st.caption("*VaR (Value at Risk) estimates the maximum loss expected over a day with 95% confidence.*")

    # --- Tab 3: Model Transparency (Advanced) ---
    with tab3:
        if mode:
            st.subheader("Why did the AI choose these assets?")
            st.write("Feature importance (SHAP) for the top asset:")
            
            # Find top weight asset
            top_asset = data['weights'].idxmax()
            
            if top_asset in data['shap_values']:
                exp = data['shap_values'][top_asset]
                # Simple SHAP bar plot
                st.write(f"**{top_asset} Analysis**")
                
                # Manual plot since shap.plots is tricky in streamlit
                try:
                    # Depending on SHAP version, values/feature_names storage differs
                    # Handling basic case
                    f_names = exp.feature_names
                    f_values = exp.values
                    if len(f_names) == len(f_values):
                        shap_df = pd.DataFrame({
                            "Feature": f_names,
                            "Impact": f_values
                        }).sort_values(by="Impact", key=abs, ascending=True)
                        
                        fig_shap = px.bar(shap_df.tail(10), x="Impact", y="Feature", orientation='h',
                                          title=f"Top Drivers for {top_asset} Return Prediction")
                        st.plotly_chart(fig_shap, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not render SHAP plot: {e}")
            
            st.markdown("#### Predicted vs Historical Returns")
            df_ret = pd.DataFrame({
                "Predicted (1W)": data['predicted_returns'],
                "Historical Mean (Daily)": data['prices'].pct_change().mean()
            })
            st.dataframe(df_ret.style.format("{:.2%}"), use_container_width=True)
            
        else:
            st.info("Enable **Advanced Mode** in the sidebar to see Deep Learning model internals, SHAP values, and backtest metrics.")

    # --- Tab 4: Report ---
    with tab4:
        st.subheader("Download Report")
        st.write("Generate a PDF summary of this analysis.")
        
        # Placeholder for PDF generation
        st.download_button("Download Assessment (PDF)", data=b"Placeholder PDF content", file_name="portfolio_report.pdf")
