# SVD recommender

import pandas as pd
from surprise import SVD, Reader, Dataset

DEFAULTS = {
    "train_path": "data/processed/train.parquet",
    "top_n": 10,
    "n_factors": 50,
    "reg_all": 0.02,
    "lr_all": 0.005,
    "random_state": 42,
    "top_n_df_path": "data/recommenders/svd/top_n_df.parquet"
}

def read_train_ratings(path: str) -> pd.DataFrame:
    """
    Read the training ratings dataframe.
    """
    return pd.read_parquet(path)

def train_svd(train_df: pd.DataFrame, params: dict = DEFAULTS):
    """
    Train a Surprise SVD model.
    """
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(train_df[["user_id", "item_id", "rating"]], reader)
    trainset = data.build_full_trainset()
    svd = SVD(
        n_factors=params["n_factors"], 
        reg_all=params["reg_all"], 
        lr_all=params["lr_all"], 
        random_state=params["random_state"],
    )
    svd.fit(trainset)
    return svd, trainset

def get_top_n_recommendations(svd, trainset, top_n: int = DEFAULTS["top_n"]) -> pd.DataFrame:
    """
    Get the top N recommendations for each user.
    """
    anti_testset = trainset.build_anti_testset()
    predictions = svd.test(anti_testset)
    pred_df = pd.DataFrame(
        [(p.uid, p.iid, p.est) for p in predictions],
        columns = ["user_id", "item_id", "est_rating"]
    )

    top_n_df = (
        pred_df
        .sort_values(["user_id", "est_rating"], ascending=[True, False])
        .groupby("user_id")
        .head(top_n)
    )
    return top_n_df

def svd_recommender():
    """
    SVD recommender.
    """
    train_df = read_train_ratings(DEFAULTS["train_path"])
    print("Ratings: \n", train_df.head())

    svd, trainset = train_svd(train_df)
    top_n_df = get_top_n_recommendations(svd, trainset, DEFAULTS["top_n"])
    print(f"Top {DEFAULTS['top_n']} recommendations: \n", top_n_df.head())
    
    top_n_df.to_parquet(DEFAULTS["top_n_df_path"])

    return top_n_df

if __name__ == "__main__":
    svd_recommender()