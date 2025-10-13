# Popularity-based recommender
import os
import pandas as pd

from src.utils import read_parquet_df, save_parquet_df
from src.paths import PROJECT_ROOT

from experiments.configs.settings import DEFAULTS

class PopularityRecommender:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params
        os.makedirs(self.params["popularity_output_dir"], exist_ok=True)

    @staticmethod
    def compute_bayesian_average_rating(ratings: pd.DataFrame) -> pd.DataFrame:
        """
        Compute the Bayesian average rating for each item.
        """
        m = ratings.rating.mean()
        item_stats = ratings.groupby("item_id")["rating"].agg(["mean", "count"]).reset_index()
        item_stats.rename(columns={"mean": "item_mean_rating", "count": "item_counts"}, inplace=True)
        c = item_stats.item_counts.mean()
        item_stats["bayesian_avg_rating"] = (item_stats["item_mean_rating"] * item_stats["item_counts"] + m * c) / (item_stats["item_counts"] + c)
        return item_stats

    def get_global_top_n_recommendations(self, bayesian_avg: pd.DataFrame) -> pd.DataFrame:
        """
        Get the global top N recommendations.
        """
        return (
            bayesian_avg
            .sort_values(by="bayesian_avg_rating", ascending=False)
            .head(self.params["top_n"])
        )

    def recommend(self) -> pd.DataFrame:
        """
        Popularity-based recommender.
        """
        train_df = read_parquet_df(self.params["train_path"])

        bayesian_avg = self.compute_bayesian_average_rating(train_df)
        save_parquet_df(bayesian_avg, os.path.join(self.params["popularity_output_dir"], "bayesian_avg.parquet"))

        global_top_n_df = self.get_global_top_n_recommendations(bayesian_avg)
        save_parquet_df(global_top_n_df, os.path.join(self.params["popularity_output_dir"], "global_top_n_items.parquet"))
        
        return global_top_n_df

if __name__ == "__main__":
    popularity_recommender = PopularityRecommender()
    popularity_recommender.recommend()
