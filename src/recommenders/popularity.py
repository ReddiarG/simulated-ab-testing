# Popularity-based recommender

import pandas as pd

DEFAULTS = {
    "train_path": "data/processed/train.parquet",
    "bayesian_avg_path": "data/recommenders/popularity/bayesian_avg.parquet",
    "top_n": 10,
    "top_n_items_path": "data/recommenders/popularity/top_n_items.parquet"
}

def read_train_ratings(path: str) -> pd.DataFrame:
    """
    Read the training ratings dataframe.
    """
    return pd.read_parquet(path)

def compute_bayesian_average_rating(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Bayesian average rating for each item.
    """
    arithmetic_mean = ratings.rating.mean()

    item_stats = ratings.groupby("item_id")["rating"].agg(["mean", "count"]).reset_index()
    item_stats.rename(columns={"mean": "item_mean_rating", "count": "item_counts"}, inplace=True)

    confidence_constant = item_stats.item_counts.mean()
    print("Global average rating: ", arithmetic_mean)
    print("Confidence constant: ", confidence_constant)

    item_stats["bayesian_average_rating"] = (item_stats["item_mean_rating"] * item_stats["item_counts"] + arithmetic_mean * confidence_constant) / (item_stats["item_counts"] + confidence_constant)

    print("Bayesian average rating: \n", item_stats.head())

    return item_stats

def popularity_recommender(top_n: int = DEFAULTS["top_n"]) -> pd.DataFrame:
    """
    Popularity-based recommender.
    """
    ratings = read_train_ratings(DEFAULTS["train_path"])
    print("Ratings: \n", ratings.head())

    bayesian_avg = compute_bayesian_average_rating(ratings)
    print("Bayesian average rating: \n", bayesian_avg.head())

    # Save the Bayesian average rating to a parquet file
    bayesian_avg.to_parquet(DEFAULTS["bayesian_avg_path"])

    top_n_items = bayesian_avg.sort_values(by="bayesian_average_rating", ascending=False).head(top_n)
    top_n_items.to_parquet(DEFAULTS["top_n_items_path"])
    print(f"Top {top_n} items: \n", top_n_items.head())
    return top_n_items

if __name__ == "__main__":
    popularity_recommender()
