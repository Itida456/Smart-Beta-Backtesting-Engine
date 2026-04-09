import pandas as pd
import sqlite3
import yfinance as yf
import os

def ingest_data(csv_path="D:\\archive\\NIFTY50_all.csv", db_path="market_data.db"):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Clean data
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
    
    # Select relevant columns
    df = df[['Date', 'Symbol', 'Open', 'High', 'Low', 'Close', 'Volume']]
    
    print("Fetching benchmark (Nifty 50)...")
    # Fetch Nifty 50 from yfinance
    min_date = df['Date'].min()
    max_date = df['Date'].max()
    
    nifty = yf.download('^NSEI', start=min_date, end=max_date + pd.Timedelta(days=1))
    nifty = nifty.reset_index()
    
    # Flatten MultiIndex columns if there are any (yfinance 0.2.3x returns multiindex if multiple tickers, but single ticker might be single index)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = [c[0] if isinstance(c, tuple) else c for c in nifty.columns]
    
    # Incase yfinance fails to get volume
    req_cols = ['Date', 'Open', 'High', 'Low', 'Close']
    missing = [c for c in req_cols if c not in nifty.columns]
    if missing:
        print(f"Warning: Missing columns from yfinance: {missing}")
    
    if 'Volume' not in nifty.columns:
        nifty['Volume'] = 0
        
    nifty = nifty[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
    nifty['Symbol'] = 'NIFTY50_IDX'
    nifty['Date'] = pd.to_datetime(nifty['Date']).dt.tz_localize(None)
    
    # Ensure types match
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        nifty[col] = nifty[col].astype(float)
        df.loc[:, col] = df[col].astype(float)
    
    # Concatenate
    final_df = pd.concat([df, nifty], ignore_index=True)
    
    print(f"Saving {len(final_df)} records to SQLite database {db_path}...")
    conn = sqlite3.connect(db_path)
    final_df.to_sql('stock_prices', conn, if_exists='replace', index=False)
    
    # Create indexes for faster queries
    conn.execute('CREATE INDEX IF NOT EXISTS idx_date_symbol ON stock_prices (Date, Symbol)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_symbol ON stock_prices (Symbol)')
    conn.close()
    print("Database successfully created!")

if __name__ == "__main__":
    ingest_data()
