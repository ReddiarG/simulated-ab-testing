# SVD recommender
import os
import pandas as pd
from surprise import SVD, Reader, Dataset
from surprise.model_selection import GridSearchCV

from src.paths import PROJECT_ROOT
from src.utils import read_parquet_df, save_parquet_df
from experiments.configs.settings import DEFAULTS

class SVDRecommender:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params
        os.makedirs(self.params["svd_output_dir"], exist_ok=True)

    def tune_svd(self, data: Dataset):
        """
        Tune a Surprise SVD model using grid search.
        """
        param_grid = {
            "n_factors": self.params["n_factors"],
            "reg_all": self.params["reg_all"],
            "lr_all": self.params["lr_all"],
            "n_epochs": self.params["n_epochs"],
        }
        grid_search = GridSearchCV(
            algo_class=SVD,
            param_grid=param_grid,
            measures=self.params["measures"],
            cv=self.params["cv"],
            n_jobs=self.params["n_jobs"],
            joblib_verbose=self.params["joblib_verbose"],
        )
        grid_search.fit(data)
        print(grid_search.best_params)
        print(grid_search.best_score)
        print(grid_search.cv_results)
        return {
            "best_params": grid_search.best_params["rmse"],
            "best_score": grid_search.best_score["rmse"],
            "cv_results": grid_search.cv_results,
        }

    def train_svd(self, data: Dataset, best_params: dict):
        """
        Train a Surprise SVD model on the best parameters.
        """
        trainset = data.build_full_trainset()
        svd = SVD(**best_params)
        svd.fit(trainset)
        return svd, trainset

    def get_top_n_recommendations(self, svd, trainset) -> pd.DataFrame:
        """
        Get the top N recommendations for each user.
        """
        anti_testset = trainset.build_anti_testset()
        recommendations = svd.test(anti_testset)
        recommendations_df = pd.DataFrame(
            [(p.uid, p.iid, p.est) for p in recommendations],
            columns = ["user_id", "item_id", "est_rating"]
        )
        top_n_recommendations_df = (
            recommendations_df
            .sort_values(["user_id", "est_rating"], ascending=[True, False])
            .groupby("user_id")
            .head(self.params["top_n"])
        )
        return top_n_recommendations_df

    def recommend(self):
        """
        SVD recommender.
        """
        train_df = read_parquet_df(self.params["train_path"])
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(train_df[["user_id", "item_id", "rating"]], reader)
        best_svd_params = self.tune_svd(data)
        svd, trainset = self.train_svd(data, best_svd_params["best_params"])
        svd_top_n_df = self.get_top_n_recommendations(svd, trainset)
        save_parquet_df(svd_top_n_df, os.path.join(self.params["svd_output_dir"], "top_n_items.parquet"))

        return svd_top_n_df

if __name__ == "__main__":
    svd_recommender = SVDRecommender()
    svd_recommender.recommend()
