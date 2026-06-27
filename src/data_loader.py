import pandas as pd
import numpy as np

def load_dataset(file_path_or_buffer):
    """
    Loads a dataset from a filepath or a file-like object (buffer).
    """
    try:
        df = pd.read_csv(file_path_or_buffer)
        return df
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {str(e)}")

def get_column_types(df):
    """
    Identifies and returns numerical and categorical columns.
    """
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    return numerical_cols, categorical_cols

def handle_missing_values(df, strategy="mean"):
    """
    Imputes missing values in the dataframe based on the chosen strategy.
    Strategies: 'mean', 'median', 'mode', 'drop'
    """
    df_clean = df.copy()
    
    if strategy == "drop":
        df_clean = df_clean.dropna()
        return df_clean
        
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            if df_clean[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                if strategy == "mean":
                    val = df_clean[col].mean()
                elif strategy == "median":
                    val = df_clean[col].median()
                else: # fallback to median
                    val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(val)
            else:
                # For categorical columns, fill with mode
                if not df_clean[col].mode().empty:
                    val = df_clean[col].mode()[0]
                else:
                    val = "Missing"
                df_clean[col] = df_clean[col].fillna(val)
                
    return df_clean
