import pandas as pd
import numpy as np
import sqlite3
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr
import pickle

class FactorCalculator:
    def __init__(self, db_path="market_data.db"):
        self.db_path = db_path
        
    def load_data(self):
        conn = sqlite3.connect(self.db_path)
        # Load everything except the benchmark for factor calculation
        df = pd.read_sql("SELECT * FROM stock_prices WHERE Symbol != 'NIFTY50_IDX'", conn)
        conn.close()
        df['Date'] = pd.to_datetime(df['Date'])
        return df.sort_values(['Symbol', 'Date'])
        
    def calculate_factors(self, df):
        # Calculate daily returns
        df['Daily_Return'] = df.groupby('Symbol')['Close'].pct_change()
        
        # Resample to end of month
        monthly_data = []
        for symbol, group in df.groupby('Symbol'):
            group = group.set_index('Date')
            
            # Monthly close prices (last day of the month)
            monthly = group.resample('ME').last()
            
            # Remove months with mostly missing data
            monthly = monthly.dropna(subset=['Close'])
            if len(monthly) < 7:
                continue
                
            # Factors
            # Momentum: 6-month cumulative return (approximated by comparing current close to close 6 months ago)
            monthly['Momentum_6M'] = monthly['Close'].pct_change(periods=6)
            
            # Volatility: 30-day rolling standard deviation of daily returns
            group_vol = group['Daily_Return'].rolling(30).std()
            monthly['Volatility_30D'] = group_vol.resample('ME').last()
            
            # Volume Trend: 30-day average volume vs 90-day average volume
            if group['Volume'].sum() > 0:
                group_vol_30D = group['Volume'].rolling(30).mean()
                group_vol_90D = group['Volume'].rolling(90).mean()
                monthly_vol_trend = (group_vol_30D / group_vol_90D).resample('ME').last()
                monthly['Volume_Trend'] = monthly_vol_trend
            else:
                monthly['Volume_Trend'] = 1.0 # default for missing vol
            
            # Target: Forward 1-month return
            # Next month's close vs this month's close -> Return realized at the END of next month
            monthly['Target_Return_1M'] = monthly['Close'].pct_change().shift(-1)
            
            monthly['Symbol'] = symbol
            monthly_data.append(monthly.reset_index())
            
        factors_df = pd.concat(monthly_data, ignore_index=True)
        # Drop NAs
        factors_df = factors_df.dropna(subset=['Momentum_6M', 'Volatility_30D', 'Volume_Trend', 'Target_Return_1M'])
        return factors_df

class MLEngine:
    def __init__(self, factors_df):
        self.factors_df = factors_df
        # Features & Target
        self.features = ['Momentum_6M', 'Volatility_30D', 'Volume_Trend']
        self.target = 'Target_Return_1M'
        
        self.models = {
            'Ridge': Ridge(alpha=1.0),
            'RandomForest': RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1),
            'XGBoost': XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=-1)
        }
        self.winning_model_name = None
        self.best_model = None
        self.evaluation_results = None
        
    def train_and_evaluate(self):
        # Train on 2010-2019, Test on 2020-2024
        df = self.factors_df.copy()
        
        # Ensure date is appropriate index/variable
        train_mask = (df['Date'] >= '2010-01-01') & (df['Date'] <= '2019-12-31')
        test_mask = df['Date'] >= '2020-01-01'
        
        train_df = df[train_mask]
        test_df = df[test_mask]
        
        # If very small dataset, fallback
        if len(train_df) == 0 or len(test_df) == 0:
            print("Warning: Date split produced empty sets. Falling back to simple 80/20 train/test split.")
            split_idx = int(len(df) * 0.8)
            train_df = df.iloc[:split_idx]
            test_df = df.iloc[split_idx:]
            
        X_train, y_train = train_df[self.features], train_df[self.target]
        X_test, y_test = test_df[self.features], test_df[self.target]
        
        print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
        
        results = []
        best_ic = -np.inf
        
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            test_preds = model.predict(X_test)
            
            # RMSE
            rmse = np.sqrt(mean_squared_error(y_test, test_preds))
            
            # Information Coefficient (Spearman Rank Correlation)
            test_df_copy = test_df.copy()
            test_df_copy['Pred'] = test_preds
            
            def calc_ic(group):
                if len(group) > 2:
                    return spearmanr(group['Pred'], group[self.target])[0]
                return np.nan
                
            ic_series = test_df_copy.groupby('Date').apply(calc_ic, include_groups=False)
            mean_ic = ic_series.mean()
            
            results.append({
                'Model': name,
                'RMSE': rmse,
                'IC': mean_ic
            })
            
            if mean_ic > best_ic:
                best_ic = mean_ic
                self.winning_model_name = name
                self.best_model = model
                
        self.evaluation_results = pd.DataFrame(results)
        print("\nModel Evaluation Results:")
        print(self.evaluation_results)
        print(f"Winning Model: {self.winning_model_name}")
        
    def score_universe(self):
        # Score the universe for the backtester
        df = self.factors_df.copy()
        
        # Predict
        preds = self.best_model.predict(df[self.features])
        df['Predicted_Return'] = preds
        
        return df[['Date', 'Symbol', 'Predicted_Return', 'Momentum_6M', 'Volatility_30D', 'Volume_Trend', 'Close']]
        
    def save_artifacts(self, df_scored):
        # Save evaluation results
        self.evaluation_results.to_csv('model_horse_race.csv', index=False)
        
        # Save scored data
        conn = sqlite3.connect('market_data.db')
        df_scored.to_sql('model_predictions', conn, if_exists='replace', index=False)
        conn.close()
        
        # Save winning model
        with open('winning_model.pkl', 'wb') as f:
            pickle.dump({'model': self.best_model, 'name': self.winning_model_name}, f)

if __name__ == "__main__":
    print("Calculating Factors...")
    fc = FactorCalculator()
    raw_data = fc.load_data()
    factors = fc.calculate_factors(raw_data)
    print(f"Extracted {len(factors)} monthly factor records.")
    
    print("\nEvaluating Models (Horse Race)...")
    ml = MLEngine(factors)
    ml.train_and_evaluate()
    
    print("\nScoring universe and saving artifacts...")
    scored_data = ml.score_universe()
    ml.save_artifacts(scored_data)
    print("Quant Engine Pipeline Complete.")
