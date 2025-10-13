# Simulate clicks
import os
import pandas as pd
import numpy as np

from src.paths import PROJECT_ROOT
from src.utils import read_parquet_df, save_parquet_df
from experiments.configs.settings import DEFAULTS

class ClickModel:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params
        os.makedirs(self.params["clicks_output_dir"], exist_ok=True)

    def get_exposures(self) -> pd.DataFrame:
        """
        Get the exposures for each user.
        """
        popularity_recommendations = read_parquet_df(self.params["log_dir"] + "recommendations_A.parquet")
        svd_recommendations = read_parquet_df(self.params["log_dir"] + "recommendations_B.parquet")
        return pd.concat([popularity_recommendations, svd_recommendations])

    def get_ground_truth(self) -> pd.DataFrame:
        """
        Get the ground truth for each user.
        """
        ground_truth = read_parquet_df(self.params["test_path"])
        return ground_truth

    def get_threshold_clicks(self, combined_df: pd.DataFrame) -> pd.DataFrame:
        """
        Get the clicks for each user based on the threshold.
        """
        combined_df["click"] = combined_df["ground_truth"] >= 4
        return combined_df

    def simulate(self, type: str):

        exposures = self.get_exposures()
        ground_truth = self.get_ground_truth()

        combined_df = pd.merge(exposures, ground_truth, on=["user_id", "item_id"], how="left")
        combined_df.rename(columns={"rating": "ground_truth"}, inplace=True)

        if type == "threshold":
            threshold_clicks = self.get_threshold_clicks(combined_df)
            save_parquet_df(threshold_clicks, os.path.join(self.params["log_dir"], "threshold_clicks.parquet"))
        else:
            print("Invalid type")

if __name__ == "__main__":
    click_model = ClickModel()
    click_model.simulate(type="threshold")