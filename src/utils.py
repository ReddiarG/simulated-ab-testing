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