#!/usr/bin/env python3
"""Statistical significance tests for threshold comparison."""
import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

def bootstrap_ci(data1, data2, n_bootstrap=10000, alpha=0.05):
    """Bootstrap confidence interval for difference in means."""
    n1, n2 = len(data1), len(data2)
    diffs = []
    for _ in range(n_bootstrap):
        s1 = np.random.choice(data1, n1, replace=True)
        s2 = np.random.choice(data2, n2, replace=True)
        diffs.append(s1.mean() - s2.mean())
    diffs = np.array(diffs)
    ci_low = np.percentile(diffs, 100 * alpha / 2)
    ci_high = np.percentile(diffs, 100 * (1 - alpha / 2))
    return diffs.mean(), ci_low, ci_high

def paired_bootstrap_ci(data1, data2, n_bootstrap=10000, alpha=0.05):
    """Paired bootstrap for matched samples (same trades)."""
    n = len(data1)
    diffs = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        diffs.append(data1[idx].mean() - data2[idx].mean())
    diffs = np.array(diffs)
    ci_low = np.percentile(diffs, 100 * alpha / 2)
    ci_high = np.percentile(diffs, 100 * (1 - alpha / 2))
    return diffs.mean(), ci_low, ci_high

def permutation_test(data1, data2, n_perm=10000):
    """Permutation test for difference in means."""
    observed_diff = data1.mean() - data2.mean()
    combined = np.concatenate([data1, data2])
    n1 = len(data1)
    count = 0
    for _ in range(n_perm):
        np.random.shuffle(combined)
        perm_diff = combined[:n1].mean() - combined[n1:].mean()
        if abs(perm_diff) >= abs(observed_diff):
            count += 1
    p_value = count / n_perm
    return observed_diff, p_value

# Load trade data
print("Loading trade data...")
baseline = pd.read_csv("backtest_holdout_none.csv")["pl"].values
thr_030 = pd.read_csv("backtest_holdout_030.csv")["pl"].values
thr_025 = pd.read_csv("backtest_thr_0.25.csv")["pl"].values

print(f"Baseline (no ML): n={len(baseline)}, mean=${baseline.mean():.2f}")
print(f"Threshold 0.30: n={len(thr_030)}, mean=${thr_030.mean():.2f}")
print(f"Threshold 0.25: n={len(thr_025)}, mean=${thr_025.mean():.2f}")

# Since trades are different counts, we can't do paired test directly
# Use unpaired bootstrap and permutation test

print("\n=== UNPAIRED BOOTSTRAP CI (10,000 resamples) ===")

# Baseline vs 0.30
mean_diff, ci_low, ci_high = bootstrap_ci(thr_030, baseline)
print(f"0.30 vs Baseline: diff=${mean_diff:.2f}/trade, 95% CI=[${ci_low:.2f}, ${ci_high:.2f}]")

# 0.25 vs 0.30
mean_diff, ci_low, ci_high = bootstrap_ci(thr_025, thr_030)
print(f"0.25 vs 0.30:   diff=${mean_diff:.2f}/trade, 95% CI=[${ci_low:.2f}, ${ci_high:.2f}]")

# 0.25 vs Baseline
mean_diff, ci_low, ci_high = bootstrap_ci(thr_025, baseline)
print(f"0.25 vs Baseline: diff=${mean_diff:.2f}/trade, 95% CI=[${ci_low:.2f}, ${ci_high:.2f}]")

print("\n=== PERMUTATION TEST (10,000 permutations) ===")

obs_diff, p_val = permutation_test(thr_030, baseline)
print(f"0.30 vs Baseline: observed diff=${obs_diff:.2f}, p={p_val:.4f}")

obs_diff, p_val = permutation_test(thr_025, thr_030)
print(f"0.25 vs 0.30:   observed diff=${obs_diff:.2f}, p={p_val:.4f}")

obs_diff, p_val = permutation_test(thr_025, baseline)
print(f"0.25 vs Baseline: observed diff=${obs_diff:.2f}, p={p_val:.4f}")

print("\n=== WILCOXON RANK-SUM TEST (Mann-Whitney U) ===")
# Non-parametric test
u_stat, p_val = stats.mannwhitneyu(thr_030, baseline, alternative='two-sided')
print(f"0.30 vs Baseline: U={u_stat:.0f}, p={p_val:.4f}")

u_stat, p_val = stats.mannwhitneyu(thr_025, thr_030, alternative='two-sided')
print(f"0.25 vs 0.30:   U={u_stat:.0f}, p={p_val:.4f}")

u_stat, p_val = stats.mannwhitneyu(thr_025, baseline, alternative='two-sided')
print(f"0.25 vs Baseline: U={u_stat:.0f}, p={p_val:.4f}")

print("\n=== PRACTICAL SIGNIFICANCE ===")
print(f"0.30 improves over baseline by ${thr_030.mean() - baseline.mean():.2f}/trade")
print(f"0.25 improves over 0.30 by ${thr_025.mean() - thr_030.mean():.2f}/trade")
print(f"0.25 improves over baseline by ${thr_025.mean() - baseline.mean():.2f}/trade")

# Effect sizes (Cohen's d)
def cohen_d(x, y):
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / dof)
    return (np.mean(x) - np.mean(y)) / pooled_std

print("\n=== EFFECT SIZES (Cohen's d) ===")
print(f"0.30 vs Baseline: d={cohen_d(thr_030, baseline):.3f}")
print(f"0.25 vs 0.30:   d={cohen_d(thr_025, thr_030):.3f}")
print(f"0.25 vs Baseline: d={cohen_d(thr_025, baseline):.3f}")

# Net P/L comparison
print("\n=== NET P/L COMPARISON ===")
print(f"Baseline:  ${baseline.sum():,.0f} ({len(baseline)} trades)")
print(f"0.30:      ${thr_030.sum():,.0f} ({len(thr_030)} trades)")
print(f"0.25:      ${thr_025.sum():,.0f} ({len(thr_025)} trades)")