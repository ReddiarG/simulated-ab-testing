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
  "log_dir": "experiments/logs/",

  # Popularity
  "top_n": 10,
  "popularity_output_dir": "experiments/outputs/popularity/",

  # SVD
  "n_factors": [50, 100, 150],
  "reg_all": [0.02, 0.05, 0.1],
  "lr_all": [0.002, 0.005, 0.01],
  "n_epochs": [20, 30, 40],
  "measures": ["rmse", "mae"],
  "cv": 3,
  "n_jobs": -1,
  "joblib_verbose": 2,
  "svd_output_dir": "experiments/outputs/svd/",

  # Clicks
  "clicks_output_dir": "experiments/outputs/clicks/",
}
