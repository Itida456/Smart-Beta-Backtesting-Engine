import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sqlite3
import pickle
import shap
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="AI Smart-Beta Engine", layout="wide", page_icon="📈")

# Premium CSS Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background-color: #0e1117;
}
/* Glassmorphism Metric Cards */
.metric-card {
    background: rgba(30, 30, 45, 0.6);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 15px;
    padding: 20px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    text-align: center;
    transition: transform 0.3s ease;
}
.metric-card:hover {
    transform: translateY(-5px);
    border: 1px solid rgba(0, 230, 118, 0.5);
}
.metric-title {
    font-size: 1.1rem;
    color: #a0aec0;
    margin-bottom: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.metric-val {
    font-size: 2.5rem;
    font-weight: 800;
    color: #e2e8f0;
}
.val-green { color: #00e676; }
.val-red { color: #ff3b30; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not os.path.exists('backtest_results.csv'):
        return None, None, None, None, None
        
    results_df = pd.read_csv('backtest_results.csv')
    results_df['Date'] = pd.to_datetime(results_df['Date'])
    results_df.set_index('Date', inplace=True)
    
    metrics_df = pd.read_csv('backtest_metrics.csv', index_col=0)
    
    horse_race_df = pd.read_csv('model_horse_race.csv')
    
    conn = sqlite3.connect('market_data.db')
    preds_df = pd.read_sql("SELECT * FROM model_predictions", conn)
    preds_df['Date'] = pd.to_datetime(preds_df['Date'])
    conn.close()
    
    with open('winning_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
        
    return results_df, metrics_df, horse_race_df, preds_df, model_data

results_df, metrics_df, horse_race_df, preds_df, model_data = load_data()

if results_df is None:
    st.error("Data not found. Please run data_loader.py, quant_engine.py, and backtester.py first.")
    st.stop()

# Header
st.markdown("<h1 style='text-align: center; font-weight: 800; background: -webkit-linear-gradient(45deg, #00e676, #00b0ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>⚡ AI-Powered Smart-Beta Backtesting Engine</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #a0aec0; font-size: 1.2rem; margin-bottom: 30px;'>Enterprise-Grade Quantitative Pipeline & Model Interpretability</p>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📈 Performance Tear Sheet", "🚀 Model Horse Race", "🤖 Current Portfolio & AI Logic"])

with tab1:
    st.markdown("### 📊 Key Performance Indicators")
    
    # Metrics layout
    col1, col2, col3, col4 = st.columns(4)
    
    port_cagr = metrics_df.loc['CAGR', 'Portfolio'] * 100
    bench_cagr = metrics_df.loc['CAGR', 'Benchmark'] * 100
    
    port_vol = metrics_df.loc['Volatility', 'Portfolio'] * 100
    port_sharpe = metrics_df.loc['Sharpe Ratio', 'Portfolio']
    port_dd = metrics_df.loc['Max Drawdown', 'Portfolio'] * 100
    
    def render_metric(col, title, val, is_pct=True, reverse_color=False):
        c_class = ""
        if isinstance(val, (int, float)):
            if val > 0: c_class = "val-red" if reverse_color else "val-green"
            elif val < 0: c_class = "val-green" if reverse_color else "val-red"
                
        val_str = f"{val:.2f}%" if is_pct else f"{val:.2f}"
        
        html = f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-val {c_class}">{val_str}</div>
        </div>
        """
        col.markdown(html, unsafe_allow_html=True)

    render_metric(col1, "Portfolio CAGR", port_cagr)
    render_metric(col2, "Benchmark CAGR", bench_cagr)
    render_metric(col3, "Sharpe Ratio", port_sharpe, is_pct=False)
    render_metric(col4, "Max Drawdown", port_dd, reverse_color=True) # lower is worse, but negative is red
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Equity Curve
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=results_df.index, y=results_df['Portfolio_Equity'], mode='lines', name='AI Portfolio', line=dict(color='#00e676', width=3)))
    fig_eq.add_trace(go.Scatter(x=results_df.index, y=results_df['Benchmark_Equity'], mode='lines', name='Nifty 50 Benchmark', line=dict(color='#00b0ff', width=2, dash='dot')))
    
    fig_eq.update_layout(
        title="<b>Cumulative Equity Curve</b>",
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    st.plotly_chart(fig_eq, use_container_width=True)
    
    # Underwater Plot
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=results_df.index, y=results_df['Portfolio_Drawdown']*100, mode='lines', name='Portfolio Drawdown', fill='tozeroy', line=dict(color='#ff3b30', width=0), fillcolor='rgba(255,59,48,0.3)'))
    
    fig_dd.update_layout(
        title="<b>Underwater Plot (Drawdown)</b>",
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        yaxis_title="Drawdown (%)",
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig_dd, use_container_width=True)

with tab2:
    st.markdown("### 🏎️ Model Evaluation: The Horse Race")
    st.info("The ML engine automatically evaluated Ridge Regression, Random Forest, and XGBoost using an out-of-sample temporal split (Train: 2010-2019, Test: 2020-2024).")
    
    col_hr1, col_hr2 = st.columns(2)
    
    # Sort for plotting
    hr_sorted_ic = horse_race_df.sort_values('IC', ascending=True)
    
    fig_ic = px.bar(hr_sorted_ic, x='IC', y='Model', orientation='h', title='<b>Information Coefficient (Rank Correlation)</b><br><sup>Higher is better</sup>', color='IC', color_continuous_scale='Mint')
    fig_ic.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    col_hr1.plotly_chart(fig_ic, use_container_width=True)
    
    hr_sorted_rmse = horse_race_df.sort_values('RMSE', ascending=False) # Reverse so shortest bar is best
    fig_rmse = px.bar(hr_sorted_rmse, x='RMSE', y='Model', orientation='h', title='<b>Root Mean Square Error (RMSE)</b><br><sup>Lower is better</sup>', color='RMSE', color_continuous_scale='Reds')
    fig_rmse.update_layout(template='plotly_dark', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    col_hr2.plotly_chart(fig_rmse, use_container_width=True)
    
    winner = model_data['name']
    st.success(f"🏆 The **{winner}** model won the race with the highest out-of-sample Rank IC and was automatically deployed to the Backtesting engine!")

with tab3:
    latest_date = preds_df['Date'].max()
    st.markdown(f"### 🧬 AI Portfolio Selection Logic (as of {latest_date.strftime('%B %Y')})")
    
    # Filter latest month
    latest_preds = preds_df[preds_df['Date'] == latest_date]
    top_15 = latest_preds.nlargest(15, 'Predicted_Return')
    top_15 = top_15[['Symbol', 'Predicted_Return', 'Momentum_6M', 'Volatility_30D', 'Volume_Trend', 'Close']]
    
    col_p1, col_p2 = st.columns([1, 1])
    
    with col_p1:
        st.markdown("#### The Top 15 Allocations")
        st.dataframe(
            top_15.style.background_gradient(subset=['Predicted_Return'], cmap='Greens')
            .format({'Predicted_Return': '{:.2%}', 'Momentum_6M': '{:.2%}', 'Volatility_30D': '{:.4f}', 'Volume_Trend': '{:.2f}'}),
            use_container_width=True,
            height=550
        )
        
    with col_p2:
        st.markdown("#### Global SHAP Explainer (For Current Portfolio)")
        st.markdown("This visualizes to what extent each factor drove the AI's selection of *these specific 15 stocks*.")
        
        features = ['Momentum_6M', 'Volatility_30D', 'Volume_Trend']
        
        # Prepare data for SHAP
        X_top15 = top_15[features]
        model = model_data['model']
        
        # Determine SHAP explainer based on model type
        winning_name = model_data['name']
        
        try:
            if winning_name in ['RandomForest', 'XGBoost'] and hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_top15)
            else: # Ridge
                explainer = shap.LinearExplainer(model, X_top15)
                shap_values = explainer.shap_values(X_top15)
                
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Use matplotlib style compatible with dark mode
            plt.style.use('dark_background')
            fig.patch.set_facecolor('#0e1117')
            ax.set_facecolor('#0e1117')
            
            # The summary plot generates a plt figure
            shap.summary_plot(shap_values, X_top15, plot_type="dot", show=False, color_bar=True)
            
            # Modify colors for dark theme readability
            plt.gca().tick_params(colors='white')
            plt.gca().xaxis.label.set_color('white')
            plt.gca().yaxis.label.set_color('white')
            
            st.pyplot(fig, transparent=True)
        except Exception as e:
            st.warning(f"Could not generate SHAP plot for the model. Details: {str(e)}")
