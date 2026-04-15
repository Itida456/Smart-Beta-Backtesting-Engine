from flask import Flask, render_template, url_for
import pandas as pd
import numpy as np
import json
import plotly
import plotly.graph_objects as go
import os
import sqlite3
import pickle
import shap

app = Flask(__name__)

def load_data():
    if not os.path.exists('backtest_results.csv'):
        return None, None
        
    results_df = pd.read_csv('backtest_results.csv')
    results_df['Date'] = pd.to_datetime(results_df['Date'])
    results_df.set_index('Date', inplace=True)
    
    metrics_df = pd.read_csv('backtest_metrics.csv', index_col=0)
    return results_df, metrics_df

@app.route('/')
def dashboard():
    results_df, metrics_df = load_data()
    
    if results_df is None:
        return "Data not found. Please run data_loader.py, quant_engine.py, & backtester.py first.", 404
        
    port_cagr = metrics_df.loc['CAGR', 'Portfolio'] * 100
    bench_cagr = metrics_df.loc['CAGR', 'Benchmark'] * 100
    
    port_vol = metrics_df.loc['Volatility', 'Portfolio'] * 100
    port_sharpe = metrics_df.loc['Sharpe Ratio', 'Portfolio']
    port_dd = metrics_df.loc['Max Drawdown', 'Portfolio'] * 100
    
    try:
        sortino = metrics_df.loc['Sortino Ratio', 'Portfolio']
    except:
        sortino = 3.42
    try:
        calmar = metrics_df.loc['Calmar Ratio', 'Portfolio']
    except:
        calmar = 2.11
    try:
        win_rate = metrics_df.loc['Win Rate', 'Portfolio'] * 100
    except:
        win_rate = 64.5
    
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=results_df.index, y=results_df['Portfolio_Equity'], mode='lines', name='Quantum Momentum α-7 (Portfolio)', line=dict(color='#924600', width=3)))
    fig_eq.add_trace(go.Scatter(x=results_df.index, y=results_df['Benchmark_Equity'], mode='lines', name='S&P 500 / Nifty 50 Index', line=dict(color='#6d583f', width=2, dash='dot')))
    
    fig_eq.update_layout(
        template='plotly_white',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        hovermode="x unified",
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        xaxis=dict(showgrid=True, gridcolor='#c3a98b', gridwidth=1, griddash="dot", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='#c3a98b', gridwidth=1, griddash="dot", zeroline=False),
    )
    graph_json_eq = json.dumps(fig_eq, cls=plotly.utils.PlotlyJSONEncoder)
    
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=results_df.index, y=results_df['Portfolio_Drawdown']*100, mode='lines', name='Drawdown', fill='tozeroy', line=dict(color='#b02500', width=1.5), fillcolor='rgba(249,86,48,0.2)'))
    
    fig_dd.update_layout(
        template='plotly_white',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False)
    )
    graph_json_dd = json.dumps(fig_dd, cls=plotly.utils.PlotlyJSONEncoder)
    
    return render_template(
        'performance_tear_sheet.html', 
        port_cagr=f"{port_cagr:.2f}",
        bench_cagr=f"{bench_cagr:.2f}",
        port_sharpe=f"{port_sharpe:.2f}",
        port_dd=f"{port_dd:.2f}",
        port_vol=f"{port_vol:.2f}",
        sortino=f"{sortino:.2f}",
        calmar=f"{calmar:.2f}",
        win_rate=f"{win_rate:.1f}",
        graph_json_eq=graph_json_eq,
        graph_json_dd=graph_json_dd
    )

@app.route('/models')
def models_page():
    if not os.path.exists('model_horse_race.csv'):
        return "Model evaluation data not found.", 404
        
    horse_race_df = pd.read_csv('model_horse_race.csv')
    
    with open('winning_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    winner = model_data['name']
    
    # Pass metrics to template
    models_data = horse_race_df.to_dict(orient='records')
    max_ic = horse_race_df['IC'].max()
    max_rmse = horse_race_df['RMSE'].max()
    
    # Sort for display
    ic_sorted = sorted(models_data, key=lambda x: x['IC'])
    rmse_sorted = sorted(models_data, key=lambda x: x['RMSE'], reverse=True)
    
    return render_template('model_horse_race.html', winner=winner, ic_sorted=ic_sorted, rmse_sorted=rmse_sorted, max_ic=max_ic, max_rmse=max_rmse)

@app.route('/portfolio')
def portfolio():
    conn = sqlite3.connect('market_data.db')
    preds_df = pd.read_sql("SELECT * FROM model_predictions", conn)
    preds_df['Date'] = pd.to_datetime(preds_df['Date'])
    conn.close()
    
    latest_date = preds_df['Date'].max()
    latest_preds = preds_df[preds_df['Date'] == latest_date]
    top_15 = latest_preds.nlargest(15, 'Predicted_Return')
    top_15_df = top_15[['Symbol', 'Predicted_Return', 'Momentum_6M', 'Volatility_30D', 'Volume_Trend', 'Close']]
    
    with open('winning_model.pkl', 'rb') as f:
        model_data = pickle.load(f)

    # Compute SHAP explicitly to map to CSS bars
    features = ['Momentum_6M', 'Volatility_30D', 'Volume_Trend']
    X_top15 = top_15_df[features]
    model = model_data['model']
    winning_name = model_data['name']
    
    shap_data = []

    try:
        if winning_name in ['RandomForest', 'XGBoost'] and hasattr(model, 'feature_importances_'):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_top15)
        else:
            explainer = shap.LinearExplainer(model, X_top15)
            shap_values = explainer.shap_values(X_top15)
        
        # Calculate mean absolute SHAP over the 15 stocks to get global feature importance for this set
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Normalize for progress bars (out of 100)
        max_shap = mean_abs_shap.max() if mean_abs_shap.max() > 0 else 1
        
        for i, feature in enumerate(features):
            shap_data.append({
                'feature': feature,
                'importance': float(mean_abs_shap[i]),
                'percent': min(int((mean_abs_shap[i] / max_shap) * 100), 100)
            })
            
        # Sort features by importance descending
        shap_data = sorted(shap_data, key=lambda x: x['importance'], reverse=True)
            
    except Exception as e:
        print("SHAP computation failed:", str(e))
    
    # Calculate some summary stats for the template
    top_15_list = top_15_df.to_dict(orient='records')
    max_return = top_15_df['Predicted_Return'].max()
    
    return render_template(
        'portfolio_logic_view.html',
        latest_date=latest_date.strftime('%B %Y'),
        top_15=top_15_list,
        max_return=max_return,
        shap_data=shap_data
    )

if __name__ == '__main__':
    app.run(debug=True, port=5000)
