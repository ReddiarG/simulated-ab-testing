# SVD recommender
import pandas as pd
from surprise import SVD, Reader, Dataset

from src.utils import read_parquet_df
from experiments.configs.settings import DEFAULTS

class SVDRecommender:
    def __init__(self, params: dict = DEFAULTS):
        self.params = params

    def train_svd(self, train_df: pd.DataFrame):
        """
        Train a Surprise SVD model.
        """
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(train_df[["user_id", "item_id", "rating"]], reader)
        trainset = data.build_full_trainset()
        svd = SVD(
            n_factors=self.params["n_factors"], 
            reg_all=self.params["reg_all"], 
            lr_all=self.params["lr_all"], 
            random_state=self.params["random_state"],
        )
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
        
        svd, trainset = self.train_svd(train_df)
        svd_recommendations_df = self.get_top_n_recommendations(svd, trainset)
        svd_recommendations_df.to_parquet(self.params["svd_recommendations_path"])

        return svd_recommendations_df

if __name__ == "__main__":
    svd_recommender = SVDRecommender()
    svd_recommender.recommend()