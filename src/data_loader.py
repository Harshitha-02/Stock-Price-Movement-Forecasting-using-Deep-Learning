# src/data_loader.py
import pandas as pd
import os

def load_stock_data(file_path):
    """
    Loads stock data from a CSV file and reverses it to be chronological.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
        
    data = pd.read_csv(file_path)[::-1].reset_index(drop=True)
    print(f"Loaded data with {data.shape[0]} rows and {data.shape[1]} columns.")
    return data