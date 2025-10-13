# Simulate AB test run
import os
import pandas as pd
import numpy as np

from src.paths import PROJECT_ROOT
from src.utils import read_parquet_df, save_parquet_df
from experiments.configs.settings import DEFAULTS

class RunAB:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params
        os.makedirs(self.params["log_dir"], exist_ok=True)

    def assign_arms(self, test_users: pd.DataFrame) -> pd.DataFrame:
        """
        Assign arms to test users.
        """
        return pd.DataFrame({
            "user_id": test_users,
            "arm": np.random.choice(list(self.params["arm_mapping"].keys()), size=len(test_users), p=[0.5, 0.5])
        })

    def recommend_popular_items(self, user_id, rated_items_df: pd.DataFrame, bayesian_avg: pd.DataFrame):
        """
        For each user, recommend the top N popular items that they have not rated.
        """ 
        user_rated_items = rated_items_df[rated_items_df["user_id"] == user_id]["item_id"].unique()
        popular_items = bayesian_avg[~bayesian_avg["item_id"].isin(user_rated_items)].sort_values(by="rank").head(self.params["top_n"]).to_dict(orient="list")
        return popular_items

    def get_recommendations_popularity(self, users_df: pd.DataFrame) -> pd.DataFrame:
        """
        Get recommendations for each user based on the popularity arm.
        """
        rated_items_df = read_parquet_df(self.params["train_path"])
        bayesian_avg = read_parquet_df(os.path.join(self.params["popularity_output_dir"], "bayesian_avg.parquet"))
        bayesian_avg["tie_break"] = np.random.rand(len(bayesian_avg))
        bayesian_avg.sort_values(["bayesian_avg_rating", "tie_break"], ascending=[False, True], inplace=True)
        bayesian_avg["rank"] = range(1, len(bayesian_avg) + 1)
        bayesian_avg = bayesian_avg[["item_id", "rank"]]
        
        recommendations = []
        for user_id in users_df["user_id"]:
            user_recommendations = self.recommend_popular_items(user_id, rated_items_df, bayesian_avg)
            items = user_recommendations["item_id"]
            ranks = user_recommendations["rank"]
            for item, rank in zip(items, ranks):
                recommendations.append([user_id, "A", item, rank])

        return pd.DataFrame(recommendations, columns=["user_id", "arm", "item_id", "rank"])
        
    def get_recommendations_svd(self, users_df: pd.DataFrame) -> pd.DataFrame:

        """
        Get recommendations for each user based on the SVD arm.
        """
        top_n_items = read_parquet_df(os.path.join(self.params["svd_output_dir"], "top_n_items.parquet"))
        top_n_items["tie_break"] = np.random.rand(len(top_n_items))
        recommendations = pd.merge(users_df, top_n_items, how="left", on=["user_id"])
        recommendations.sort_values(["user_id", "est_rating", "tie_break"], ascending=[True, False, True], inplace=True)
        recommendations["rank"] = recommendations.groupby("user_id")["est_rating"].rank(method="first", ascending=False).astype(int)
        return recommendations[["user_id", "arm", "item_id", "rank"]]

    def get_recommendations(self, users_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Get recommendations for each user based on the arm.
        """
        # split assignments into A and B
        control_df = users_df[users_df["arm"] == "A"]
        treatment_df = users_df[users_df["arm"] == "B"]

        # get recommendations for each arm
        recommendations_A = self.get_recommendations_popularity(control_df)
        recommendations_B = self.get_recommendations_svd(treatment_df)
        
        return recommendations_A, recommendations_B

    def run_ab(self):
        np.random.seed(self.params["random_state"])

        test_users = read_parquet_df(self.params["test_path"])
        unique_test_users = test_users["user_id"].unique()
        assignments = self.assign_arms(unique_test_users)
        recommendations_A, recommendations_B = self.get_recommendations(assignments)

        save_parquet_df(recommendations_A, os.path.join(self.params["log_dir"], "recommendations_A.parquet"))
        save_parquet_df(recommendations_B, os.path.join(self.params["log_dir"], "recommendations_B.parquet"))

if __name__ == "__main__":
    run_ab = RunAB()
    run_ab.run_ab()