# src/feature_engineering.py
import pandas as pd

def get_technical_indicators(dataset):
    """
    Calculates various technical indicators for a given stock data DataFrame.
    """
    # Ensure 'Close' column exists
    if 'Close' not in dataset.columns:
        raise ValueError("DataFrame must contain a 'Close' column.")
    
    # Create 7 and 21 days Moving Average
    dataset['ma7'] = dataset['Close'].rolling(window=7).mean()
    dataset['ma21'] = dataset['Close'].rolling(window=21).mean()

    # Create MACD
    dataset['26ema'] = dataset['Close'].ewm(span=26).mean()
    dataset['12ema'] = dataset['Close'].ewm(span=12).mean()
    dataset['MACD'] = dataset['12ema'] - dataset['26ema']

    # Create Bollinger Bands
    dataset['20sd'] = dataset['Close'].rolling(window=20).std()
    dataset['upper_band'] = dataset['Close'].rolling(window=20).mean() + (dataset['20sd'] * 2)
    dataset['lower_band'] = dataset['Close'].rolling(window=20).mean() - (dataset['20sd'] * 2)

    # Create Exponential moving average
    dataset['ema'] = dataset['Close'].ewm(com=0.5).mean()
    
    # Clean up by dropping intermediate calculation columns and NaN rows
    dataset = dataset.drop(columns=['12ema', '26ema', '20sd'])
    dataset = dataset.dropna().reset_index(drop=True)
    
    print("Technical indicators calculated and added to the DataFrame.")
    return dataset