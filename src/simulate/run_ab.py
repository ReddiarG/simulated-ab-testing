# Create experimental groups

import pandas as pd
import numpy as np

from src.utils import read_parquet_df
from experiments.configs.settings import DEFAULTS

class RunAB:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params

    def assign_arms(self, test_users: pd.DataFrame) -> pd.DataFrame:
        """
        Assign arms to test users.
        """
        return pd.DataFrame({
            "user_id": test_users,
            "arm": np.random.choice(list(self.params["arm_mapping"].keys()), size=len(test_users), p=[0.5, 0.5])
        })

    def get_recommendations_popularity(self, users_df: pd.DataFrame) -> pd.DataFrame:
        """
        Get recommendations for each user based on the popularity arm.
        """
        top_n_items = pd.read_parquet_df(self.params["popularity_top_n_path"])
        top_n_items = top_n_items[["item_id", "bayesian_avg_rating"]]
        top_n_items["tie_break"] = np.random.rand(len(top_n_items))
        top_n_items.sort_values(["bayesian_avg_rating", "tie_break"], ascending=[False, True], inplace=True)
        top_n_items["rank"] = range(1, len(top_n_items) + 1)
        recommendations = pd.merge(users_df, top_n_items[["item_id", "rank"]], how="cross")
        return recommendations[["user_id", "arm", "item_id", "rank"]]
        
    def get_recommendations_svd(self, users_df: pd.DataFrame) -> pd.DataFrame:

        """
        Get recommendations for each user based on the SVD arm.
        """
        top_n_items = pd.read_parquet_df(self.params["svd_top_n_path"])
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

        recommendations_A.to_parquet(self.params["popularity_recommendations_path"], index=False)
        recommendations_B.to_parquet(self.params["svd_recommendations_path"], index=False)

if __name__ == "__main__":
    run_ab = RunAB()
    run_ab.run_ab()