import pandas as pd
import numpy as np
import sqlite3

class PortfolioSimulator:
    def __init__(self, db_path="market_data.db", top_n=15, transaction_cost=0.0010):
        self.db_path = db_path
        self.top_n = top_n
        self.transaction_cost = transaction_cost
        
    def load_data(self):
        conn = sqlite3.connect(self.db_path)
        
        # Load daily prices for return calculation
        self.daily_prices = pd.read_sql("SELECT Date, Symbol, Close FROM stock_prices", conn)
        self.daily_prices['Date'] = pd.to_datetime(self.daily_prices['Date'])
        
        # Load model predictions (which are stored at month end dates)
        self.predictions = pd.read_sql("SELECT Date, Symbol, Predicted_Return FROM model_predictions", conn)
        self.predictions['Date'] = pd.to_datetime(self.predictions['Date'])
        
        conn.close()
        
    def run_backtest(self):
        print("Pivoting daily prices...")
        # 1. Calculate daily returns for everything
        pivot_prices = self.daily_prices.pivot(index='Date', columns='Symbol', values='Close')
        daily_returns = pivot_prices.pct_change()
        
        # Extract Benchmark
        if 'NIFTY50_IDX' in daily_returns.columns:
            benchmark_returns = daily_returns['NIFTY50_IDX'].fillna(0)
        else:
            # Fallback to equal weighted universe if missing
            benchmark_returns = daily_returns.mean(axis=1).fillna(0)
            
        # Rebalance dates (end of month dates from predictions)
        rebalance_dates = sorted(self.predictions['Date'].unique())
        
        print(f"Simulating {len(rebalance_dates)} months of rebalancing...")
        # Pre-allocate weights dataframe
        portfolio_weights = pd.DataFrame(index=daily_returns.index, columns=pivot_prices.columns).fillna(0.0)
        turnover_costs = pd.Series(0.0, index=daily_returns.index)
        
        current_weights = pd.Series(0.0, index=pivot_prices.columns)
        
        for i in range(len(rebalance_dates)):
            date = rebalance_dates[i]
            
            # Predictors at the end of month T
            preds_month = self.predictions[self.predictions['Date'] == date]
            
            # Top N stocks
            top_stocks = preds_month.nlargest(self.top_n, 'Predicted_Return')['Symbol'].tolist()
            
            target_weights = pd.Series(0.0, index=pivot_prices.columns)
            if len(top_stocks) > 0:
                weight_per_stock = 1.0 / len(top_stocks)
                target_weights[top_stocks] = weight_per_stock
            
            # Change in weights (turnover)
            weight_diff = np.abs(target_weights - current_weights).sum()
            cost = weight_diff * self.transaction_cost
            
            # Apply weights starting the NEXT day until the next rebalance date
            next_date = rebalance_dates[i+1] if i + 1 < len(rebalance_dates) else daily_returns.index.max()
            
            # Mask of days for the held month
            mask = (portfolio_weights.index > date) & (portfolio_weights.index <= next_date)
            
            portfolio_weights.loc[mask] = target_weights.values
            
            # Apply transaction cost on the very first day of the new period
            valid_days = portfolio_weights.loc[mask].index
            if len(valid_days) > 0:
                first_day_of_period = valid_days[0]
                turnover_costs[first_day_of_period] = cost
                
            current_weights = target_weights

        print("Calculating portfolio returns...")
        # Portfolio Daily Return = Sum of (Weight_{t-1} * Return_t)
        port_returns = (portfolio_weights.shift(1) * daily_returns).sum(axis=1)
        
        # Deduct transaction costs
        port_returns = port_returns - turnover_costs
        
        # Calculate Equity Curves (Start at 1.0)
        port_equity = (1 + port_returns).cumprod()
        bench_equity = (1 + benchmark_returns).cumprod()
        
        # Normalize to start at 1.0 for the start valid date
        valid_start = port_equity[port_equity != 1.0].first_valid_index()
        if valid_start:
            # Rebase to the day before the first active day
            loc = port_equity.index.get_loc(valid_start)
            if loc > 0:
                loc -= 1
            port_equity = port_equity / port_equity.iloc[loc]
            bench_equity = bench_equity / bench_equity.iloc[loc]
            
        self.results_df = pd.DataFrame({
            'Portfolio_Return': port_returns.fillna(0),
            'Benchmark_Return': benchmark_returns.fillna(0),
            'Portfolio_Equity': port_equity.fillna(method='ffill').fillna(1),
            'Benchmark_Equity': bench_equity.fillna(method='ffill').fillna(1)
        })
        
        return self._calculate_metrics()
        
    def _calculate_metrics(self):
        metrics = {}
        target = ['Portfolio', 'Benchmark']
        
        for name in target:
            rets = self.results_df[f'{name}_Return']
            equity = self.results_df[f'{name}_Equity']
            
            # Exclude leading zeros before trading started
            active_rets = rets[rets != 0]
            if len(active_rets) == 0:
                active_rets = rets
                
            days = len(active_rets)
            years = days / 252.0
            if years <= 0: years = 1
            
            # CAGR
            total_ret = equity.iloc[-1] if not equity.empty else 1.0
            cagr = (total_ret) ** (1 / years) - 1
            
            # Volatility
            vol = active_rets.std() * np.sqrt(252)
            
            # Sharpe
            sharpe = (cagr - 0.05) / vol if vol > 0 else 0 
            
            # Max Drawdown
            rolling_max = equity.cummax()
            drawdown = equity / rolling_max - 1.0
            max_dd = drawdown.min()
            
            metrics[name] = {
                'CAGR': cagr,
                'Volatility': vol,
                'Sharpe Ratio': sharpe,
                'Max Drawdown': max_dd
            }
            
            # Store drawdown for plotting
            self.results_df[f'{name}_Drawdown'] = drawdown
            
        metrics_df = pd.DataFrame(metrics).round(4)
        print("\nBacktest Complete! Key Metrics:")
        print(metrics_df)
        
        # Save results
        self.results_df.reset_index().to_csv('backtest_results.csv', index=False)
        metrics_df.to_csv('backtest_metrics.csv')
        
        return metrics_df

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    sim = PortfolioSimulator()
    sim.load_data()
    sim.run_backtest()
