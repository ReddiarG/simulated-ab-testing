# Popularity-based recommender
import pandas as pd

from src.utils import read_parquet_df
from experiments.configs.settings import DEFAULTS

class PopularityRecommender:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params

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

    def get_top_n_recommendations(self, bayesian_avg: pd.DataFrame) -> pd.DataFrame:
        """
        Get the globaltop N recommendations.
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
        bayesian_avg.to_parquet(self.params["bayesian_avg_path"])

        popularity_recommendations_df = self.get_top_n_recommendations(bayesian_avg)
        popularity_recommendations_df.to_parquet(self.params["popularity_recommendations_path"])
        return popularity_recommendations_df

if __name__ == "__main__":
    popularity_recommender = PopularityRecommender()
    popularity_recommender.recommend()
