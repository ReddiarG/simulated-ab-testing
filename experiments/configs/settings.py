# Defaults for the experiments

DEFAULTS = {
  # Common
  "random_state": 42,
  "train_path": "data/processed/train.parquet",
  "test_path": "data/processed/test.parquet",
  "arm_mapping":{
    "A": "popularity",
    "B": "svd"
  },

  # Popularity
  "bayesian_avg_path": "experiments/logs/popularity/bayesian_avg.parquet",
  "top_n": 10,
  "popularity_top_n_path": "experiments/logs/popularity/top_n_items.parquet",
  "popularity_recommendations_path": "experiments/logs/popularity/recommendations.parquet",

  # SVD
  "n_factors": 50,
  "reg_all": 0.02,
  "lr_all": 0.005,
  "svd_top_n_path": "experiments/logs/svd/top_n_items.parquet",
  "svd_recommendations_path": "experiments/logs/svd/recommendations.parquet",
}
