# src/prepare_data.py
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_classification_dataset_in_window(df, window_size=30, forecast_horizon=1):
    """
    Transforms time-series data using in-window standardization for classification.
    """
    X, Y = [], []
    
    open_p = df['Open'].tolist()
    high_p = df['High'].tolist()
    low_p = df['Low'].tolist()
    close_p = df['Close'].tolist()
    volume_p = df['Volume'].tolist()

    for i in range(len(df) - window_size - forecast_horizon):
        # Get windowed data
        o = np.array(open_p[i : i + window_size])
        h = np.array(high_p[i : i + window_size])
        l = np.array(low_p[i : i + window_size])
        c = np.array(close_p[i : i + window_size])
        v = np.array(volume_p[i : i + window_size])

        # In-window standardization
        o = (o - o.mean()) / o.std()
        h = (h - h.mean()) / h.std()
        l = (l - l.mean()) / l.std()
        c = (c - c.mean()) / c.std()
        v = (v - v.mean()) / v.std()

        # Define target variable and create binary label
        last_close = close_p[i + window_size - 1]
        next_close = close_p[i + window_size + forecast_horizon - 1]
        y_i = [1, 0] if next_close > last_close else [0, 1]
        
        x_i = np.column_stack((o, h, l, c, v))
        X.append(x_i)
        Y.append(y_i)

    return np.array(X), np.array(Y)

def create_dataset_with_indicators(df, window_size=30, forecast_horizon=1):
    """
    Transforms feature-engineered data using MinMaxScaler for classification.
    """
    X, Y = [], []

    # Drop non-numeric columns for scaling
    feature_df = df.drop(columns=['Date', 'Symbol'], errors='ignore')
    target_series = df['Close'].values
    
    # Scale all features
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_features = scaler.fit_transform(feature_df)

    for i in range(len(scaled_features) - window_size - forecast_horizon):
        # Extract window of scaled features
        x_i = scaled_features[i : i + window_size, :]
        
        # Define target variable and create binary label
        last_close = target_series[i + window_size - 1]
        next_close = target_series[i + window_size + forecast_horizon - 1]
        y_i = [1, 0] if next_close > last_close else [0, 1]
        
        X.append(x_i)
        Y.append(y_i)
        
    return np.array(X), np.array(Y)