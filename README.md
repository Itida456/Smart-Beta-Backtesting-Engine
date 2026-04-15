# AI-Powered Smart-Beta Backtesting Engine & Dashboard

An enterprise-grade quantitative backtesting pipeline and interactive web dashboard built with Python. This engine evaluates Nifty 50 stock market data, generates financial factors, automatically runs an ML "Horse Race" (evaluating Ridge, Random Forest, and XGBoost), conducts a realistic backtest simulating a monthly-rebalanced equal-weighted portfolio, and provides deep explainability of its investment decisions using SHAP.

## Project Architecture

The pipeline consists of 4 modular pillars:

### 1. Data Engineering (`data_loader.py`)
- Ingests the raw Nifty 50 dataset.
- Cleans and prepares daily stock price data (OHLCV).
- Dynamically downloads the exact Nifty 50 (`^NSEI`) benchmark via Yahoo Finance.
- Stores everything relationally in a local SQLite database (`market_data.db`).

### 2. Alpha Generation & ML Engine (`quant_engine.py`)
- **Factor Construction**: Calculates 6-month Momentum, 30-day Volatility, and 30V/90V Volume Trend.
- **Model Horse Race**: Uses a strict out-of-sample temporal split (Train: 2010–2019, Test: 2020+) to evaluate `Ridge`, `RandomForest`, and `XGBoost`.
- **Winning Selection**: Automatically selects and serializes the model with the highest Spearman Rank Correlation (Information Coefficient) for downstream backtesting.

### 3. The Backtesting Simulator (`backtester.py`)
- Simulates a monthly portfolio rebalance (Top 15 stocks based on AI predictions assigned 1/15 equal weights).
- Incorporates realistic trading constraints, applying a strict 10 basis point (0.10%) transaction friction fee on portfolio turnover.
- Prevents look-ahead bias by aligning prediction features at the end of Month $T$ exclusively to target returns realized in Month $T+1$.
- Computes comprehensive vector-based metrics including CAGR, Volatility, Sharpe Ratio, and Drawdowns relative directly to the raw Nifty 50 Index.

### 4. Interactive Web Dashboard (`app_flask.py`)
- Built with Flask, vanilla HTML, and Tailwind CSS for a highly responsive, custom-designed premium interface.
- Includes a top navigation workflow splitting the app across three core endpoints: Performance Tear Sheet, Portfolio Logic, and Model Horse Race.
- Incorporates dynamic templating (Jinja2) to render dynamic quantitative metrics, backtest evaluations, and SHAP logic grids directly from the pipeline infrastructure.

## Installation 

Python `3.9+` is recommended. Ensure you are in your active virtual environment:

```bash
pip install -r requirements.txt
```

## How to Run

Execute the modules consecutively to construct the database, build the factors, generate backtest performance files, and spin up the frontend UI:

```bash
# 1. Build the SQLite Database
python data_loader.py

# 2. Extract Factors and Run the Model Horse Race
python quant_engine.py

# 3. Simulate the Portfolio and Compute Tracking Metrics
python backtester.py

# 4. Launch the AI Dashboard locally
python app_flask.py
```

## Explainable AI (SHAP)
Because quantitative trust requires transparency, the platform leverages Shapley Additive Explanations. Rather than processing the entire validation set indiscriminately, the frontend specifically instantiates a linear or tree explainer natively on the final active predictive month. This allows the end-user to discern exact attribution levels pointing dynamically toward features like 'Momentum' or 'Volatility' that directly influenced the AI's most recent portfolio allocation.
