import pandas as pd
import numpy as np
from datetime import datetime

def load_stock_data(file_path):
    """Load stock data from CSV file"""
    df = pd.read_csv(file_path)
    return df

def prepare_training_data(df, date_column='Date', price_column='Close', months=3):
    """
    Prepare training data from the last N months
    
    Parameters:
    - df: DataFrame with stock data
    - date_column: Name of the date column
    - price_column: Name of the price column to predict
    - months: Number of months for training (default: 3)
    
    Returns:
    - train_df: Training data
    - test_df: Test data (next month)
    """
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column)
    
    latest_date = df[date_column].max()
    training_start = latest_date - pd.DateOffset(months=months+1)
    training_end = latest_date - pd.DateOffset(months=1)
    
    train_df = df[(df[date_column] >= training_start) & (df[date_column] < training_end)]
    test_df = df[df[date_column] >= training_end]
    
    return train_df, test_df

def create_sequences(data, lookback=5):
    """
    Create sequences for time series prediction
    
    Parameters:
    - data: Array of price data
    - lookback: Number of previous days to consider
    
    Returns:
    - X: Input sequences
    - y: Target values
    """
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])
    return np.array(X), np.array(y)

def normalize_data(data):
    """Normalize data to [0, 1] range"""
    min_val = np.min(data)
    max_val = np.max(data)
    normalized = (data - min_val) / (max_val - min_val)
    return normalized, min_val, max_val

def denormalize_data(normalized_data, min_val, max_val):
    """Denormalize data back to original range"""
    return normalized_data * (max_val - min_val) + min_val

def calculate_metrics(actual, predicted):
    """Calculate prediction accuracy metrics"""
    mse = np.mean((actual - predicted) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }
