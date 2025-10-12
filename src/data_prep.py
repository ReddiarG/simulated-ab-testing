import os
import pandas as pd
import numpy as np

from paths import RAW_DATA_DIR, PROCESSED_DATA_DIR

DEFAULTS = {
    "min_user_ratings": 20,
    "min_item_ratings": 20,
    "train_frac": 0.8,
    "raw_dir": RAW_DATA_DIR / "ml-1m",
    "out_dir": PROCESSED_DATA_DIR
}

def load_ratings_ml1m(raw_dir: str) -> pd.DataFrame:
    """
    Load the MovieLens 1M dataset.
    """
    ratings_path = raw_dir / "ratings.dat"

    # Format: UserID::MovieID::Rating::Timestamp
    ratings = pd.read_csv(ratings_path, sep="::", engine="python", names=["user_id", "item_id", "rating", "timestamp"])
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")

    return ratings

def basic_eda(df: pd.DataFrame) -> dict:
    """
    Basic EDA for the ratings dataframe.
    """
    n_users = df.user_id.nunique()
    n_items = df.item_id.nunique()
    n_ratings = len(df)
    density = n_ratings / (n_users * n_items)
    ts_min, ts_max = df["timestamp"].min(), df["timestamp"].max()
    print(f"Ratings: {n_ratings:,} | Users: {n_users:,} | Items: {n_items:,} | Density: {density:.5f}")
    print(f"Time range: {ts_min} to {ts_max}")
    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_ratings": n_ratings,
        "density": density,
        "ts_min": ts_min,
        "ts_max": ts_max
    }

def filter_activity(df: pd.DataFrame, min_user: int = 20, min_item: int = 20) -> pd.DataFrame:
    """
    Filter by item first (optional), then user
    """
    item_counts = df.groupby("item_id").size()
    keep_items = item_counts[item_counts >= min_item].index
    df1 = df[df.item_id.isin(keep_items)]

    user_counts = df1.groupby("user_id").size()
    keep_users = user_counts[user_counts >= min_user].index
    df2 = df1[df1.user_id.isin(keep_users)].copy()
    
    print(  
        f"After filtering (user≥{min_user}, item≥{min_item}): "
        f"{len(df2):,} ratings, {df2.user_id.nunique():,} users, {df2.item_id.nunique():,} items"
    )
    return df2

def temporal_split(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Temporal split the ratings dataframe into train and test sets.
    """
    df_sorted = df.sort_values("timestamp")
    cutoff = df_sorted["timestamp"].quantile(train_frac)
    
    train = df[df["timestamp"] <= cutoff].copy()
    test = df[df["timestamp"] > cutoff].copy()
    
    print(f"Temporal cutoff at {cutoff}. Train: {len(train):,}, Test: {len(test):,}")
    return train, test, cutoff

def prune_cold_start(train: pd.DataFrame, test: pd.DataFrame, min_user_train_interactions: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop test rows for users/items unseen in train, and ensure each test user has >=1 test and >=min train interactions
    """
    train_users = set(train.user_id.unique())
    train_items = set(train.item_id.unique())
    test = test[test.user_id.isin(train_users) & test.item_id.isin(train_items)].copy()

    # Ensure test users have enough train interactions
    tr_counts = train.groupby("user_id").size()
    eligible_users = set(tr_counts[tr_counts >= min_user_train_interactions].index)
    test = test[test.user_id.isin(eligible_users)].copy()

    # Also ensure each remaining test user has at least 1 test interaction
    te_counts = test.groupby("user_id").size()
    eligible_users = set(te_counts[te_counts >= 1].index)
    test = test[test.user_id.isin(eligible_users)].copy()

    print(f"After cold-start pruning: Test {len(test):,} ratings over {test.user_id.nunique():,} users and {test.item_id.nunique():,} items")
    return train, test

def remap_indices(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Remap the user and item indices to be contiguous integers.
    """
    uniq_users = pd.Index(train.user_id.unique(), name="user_id")
    uniq_items = pd.Index(train.item_id.unique(), name="item_id")
    user_map = pd.DataFrame({"user_id": uniq_users, "user_idx": np.arange(len(uniq_users), dtype=np.int32)})
    item_map = pd.DataFrame({"item_id": uniq_items, "item_idx": np.arange(len(uniq_items), dtype=np.int32)})

    train2 = train.merge(user_map, on="user_id").merge(item_map, on="item_id")
    test2 = test.merge(user_map, on="user_id").merge(item_map, on="item_id")
    cols = ["user_id","item_id","user_idx","item_idx","rating","timestamp"]
    return train2[cols].copy(), test2[cols].copy(), user_map, item_map

def save_outputs(train, test, user_map, item_map, out_dir: str, cutoff):
    """
    Save the outputs to the specified directory.
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Parquet for fast IO
    train.to_parquet(os.path.join(out_dir, "train.parquet"), index=False)
    test.to_parquet(os.path.join(out_dir, "test.parquet"), index=False)
    user_map.to_csv(os.path.join(out_dir, "user_map.csv"), index=False)
    item_map.to_csv(os.path.join(out_dir, "item_map.csv"), index=False)
    
    # Metadata
    with open(os.path.join(out_dir, "metadata.txt"), "w") as f:
        f.write(f"Temporal cutoff: {cutoff}\n")
        f.write(f"Train ratings: {len(train)} | Users: {train.user_id.nunique()} | Items: {train.item_id.nunique()}\n")
        f.write(f"Test ratings: {len(test)} | Users: {test.user_id.nunique()} | Items: {test.item_id.nunique()}\n")

def run_pipeline(cfg: dict = None):
    """
    Run the pipeline.
    """
    cfg = {**DEFAULTS, **(cfg or {})}
    df = load_ratings_ml1m(cfg["raw_dir"])
    
    print("Raw EDA:")
    basic_eda(df)
    df_f = filter_activity(df, cfg["min_user_ratings"], cfg["min_item_ratings"])
    
    print("Filtered EDA:")
    basic_eda(df_f)
    
    train, test, cutoff = temporal_split(df_f, cfg["train_frac"])
    train, test = prune_cold_start(train, test, min_user_train_interactions=5)
    train_idx, test_idx, user_map, item_map = remap_indices(train, test)
    
    save_outputs(train_idx, test_idx, user_map, item_map, cfg["out_dir"], cutoff)
    print("Saved processed datasets to", cfg["out_dir"])

if __name__ == "__main__":
    run_pipeline()