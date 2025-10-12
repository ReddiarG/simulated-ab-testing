import pandas as pd

def read_parquet_df(path: str) -> pd.DataFrame:
    """
    Read a parquet file.
    """
    return pd.read_parquet(path)

def read_csv_df(path: str) -> pd.DataFrame:
    """
    Read a csv file.
    """
    return pd.read_csv(path)

def save_parquet_df(df: pd.DataFrame, path: str):
    """
    Save a pandas DataFrame to a parquet file.
    """
    df.to_parquet(path, index=False)

def save_csv_df(df: pd.DataFrame, path: str):
    """
    Save a pandas DataFrame to a csv file.
    """
    df.to_csv(path, index=False)