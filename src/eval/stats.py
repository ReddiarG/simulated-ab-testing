from scipy.stats import ttest_ind

def welch_ttest(metric_a, metric_b):
    t_stat, p_val = ttest_ind(metric_a, metric_b, equal_var=False)
    return {"t_stat": t_stat, "p_value": p_val}