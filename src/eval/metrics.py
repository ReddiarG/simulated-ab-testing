# Evaluation metrics

import pandas as pd
import numpy as np

def compute_ctr(df, k=10):
    """Compute CTR@K per user."""
    df_k = df[df["rank"] <= k]
    ctr_per_user = df_k.groupby("user_id")["click"].mean()
    return ctr_per_user.mean()

def compute_precision(df, k=10):
    """Alias for CTR@K since click is binary."""
    return compute_ctr(df, k)

def compute_ndcg(df, k=10):
    """Compute NDCG@K per user and average."""
    def dcg(clicks):
        return np.sum(clicks / np.log2(np.arange(2, len(clicks) + 2)))
    ndcg_values = []
    for _, group in df[df["rank"] <= k].groupby("user_id"):
        clicks = group.sort_values("rank")["click"].values
        ideal_clicks = np.sort(clicks)[::-1]
        idcg = dcg(ideal_clicks) or 1.0
        ndcg_values.append(dcg(clicks) / idcg)
    return np.mean(ndcg_values)
