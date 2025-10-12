# Create experimental groups

import pandas as pd
import numpy as np

np.random.seed(42)

DEFAULTS = {
    "test_path": "data/processed/test.parquet",
    "arm_mapping": {
        "A": "popularity",
        "B": "svd"
    },
    "out_path": "experiments/logs/exposures.parquet",
    "popularity_path": "data/recommenders/popularity/top_n_items.parquet",
    "svd_path": "data/recommenders/svd/top_n_df.parquet",
    "popularity_recommendations_path": "experiments/logs/popularity_recommendations.parquet",
    "svd_recommendations_path": "experiments/logs/svd_recommendations.parquet"
}

def read_test_users(path: str) -> pd.DataFrame:
    """
    Read the test users dataframe.
    """
    return pd.read_parquet(path)

def assign_arms(test_users: pd.DataFrame, arm_mapping: dict = DEFAULTS["arm_mapping"]) -> pd.DataFrame:
    """
    Assign arms to test users.
    """
    np.random.seed(42)
    assignments = pd.DataFrame({
        "user_id": test_users,
        "arm": np.random.choice(list(arm_mapping.keys()), size=len(test_users), p=[0.5, 0.5])
    })
    return assignments

def get_recommendations_popularity(assignments_A: pd.DataFrame) -> pd.DataFrame:
    """
    Get recommendations for each user based on the popularity arm.
    Assignments A should have user_id and arm columns.
    Top N items should have item_id and bayesian_average_rating columns.
    """
    top_n_items = pd.read_parquet(DEFAULTS["popularity_path"])[["item_id", "bayesian_average_rating"]]
    
    
    top_n_items["tie_break"] = np.random.rand(len(top_n_items))
    top_n_items.sort_values(["bayesian_average_rating", "tie_break"], ascending=[False, True], inplace=True)
    top_n_items["rank"] = range(1, len(top_n_items) + 1)

    recommendations = pd.merge(assignments_A, top_n_items[["item_id", "rank"]], how="cross")
    return recommendations[["user_id", "arm", "item_id", "rank"]]
    
def get_recommendations_svd(assignments_B: pd.DataFrame) -> pd.DataFrame:

    """
    Get recommendations for each user based on the SVD arm.
    """
    top_n_df = pd.read_parquet(DEFAULTS["svd_path"])
    top_n_df["tie_break"] = np.random.rand(len(top_n_df))

    recommendations = pd.merge(assignments_B, top_n_df, how="left", on=["user_id"])
    recommendations.sort_values(["user_id", "est_rating", "tie_break"], ascending=[True, False, True], inplace=True)
    recommendations["rank"] = recommendations.groupby("user_id")["est_rating"].rank(method="first", ascending=False).astype(int)

    return recommendations[["user_id", "arm", "item_id", "rank"]]

def get_recommendations(assignments: pd.DataFrame, arm_mapping: dict = DEFAULTS["arm_mapping"]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Get recommendations for each user based on the arm.
    """
    # split assignments into A and B
    assignments_A = assignments[assignments["arm"] == "A"]
    assignments_B = assignments[assignments["arm"] == "B"]

    # get recommendations for each arm
    recommendations_A = get_recommendations_popularity(assignments_A)
    recommendations_B = get_recommendations_svd(assignments_B)
    
    return recommendations_A, recommendations_B

def run_ab():

    # get test users
    test_users = read_test_users(DEFAULTS["test_path"])
    print("Test users: \n", test_users.head())
    unique_test_users = test_users["user_id"].unique()
    print("Unique test users: \n", unique_test_users)

    # get assignments
    assignments = assign_arms(unique_test_users)
    print("Assignments: \n", assignments.head())

    # Print user count by arm
    print("User count by arm: \n", assignments.groupby("arm").size())

    # # get recommendations
    recommendations_A, recommendations_B = get_recommendations(assignments)
    print("Recommendations A: \n", recommendations_A.head())
    print("Recommendations B: \n", recommendations_B.head())

    # save recommendations
    recommendations_A.to_parquet(DEFAULTS["popularity_recommendations_path"], index=False)
    recommendations_B.to_parquet(DEFAULTS["svd_recommendations_path"], index=False)

if __name__ == "__main__":
    run_ab()