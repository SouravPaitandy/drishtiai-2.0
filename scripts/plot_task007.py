import pandas as pd
import numpy as np
import math
from pathlib import Path

def normal_cdf(x):
    """Cumulative distribution function for the standard normal distribution."""
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def p_value_from_z(z):
    """Two-tailed p-value from a Z-score."""
    return 2.0 * (1.0 - normal_cdf(abs(z)))

def paired_t_test(diffs):
    """
    Approximation of paired t-test using Normal distribution (valid for N > 30).
    """
    n = len(diffs)
    if n < 2: return 0, 1.0
    
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs, ddof=1)
    
    if std_diff == 0:
        return 0, 1.0 if mean_diff == 0 else 0.0
        
    se = std_diff / np.sqrt(n)
    t_stat = mean_diff / se
    
    # For large N, t-dist is very close to normal dist
    p_val = p_value_from_z(t_stat)
    return t_stat, p_val

def wilcoxon_signed_rank(diffs):
    """
    Normal approximation of Wilcoxon signed-rank test.
    """
    # Remove zeros
    d = diffs[diffs != 0]
    n = len(d)
    if n == 0: return 0, 1.0
    
    abs_d = np.abs(d)
    
    # Assign ranks (handling ties by averaging)
    # Simple manual rank assignment with tie handling:
    sorted_indices = np.argsort(abs_d)
    sorted_abs_d = abs_d[sorted_indices]
    
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_abs_d[j] == sorted_abs_d[i]:
            j += 1
        # average rank for ties
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[sorted_indices[k]] = avg_rank
        i = j
        
    # Sum of ranks for positive differences
    w_plus = np.sum(ranks[d > 0])
    
    mu_w = n * (n + 1) / 4.0
    sigma_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    
    if sigma_w == 0:
        return 0, 1.0
        
    z_stat = (w_plus - mu_w) / sigma_w
    p_val = p_value_from_z(z_stat)
    return z_stat, p_val

def cohens_d(diffs):
    """Cohen's dz for paired samples."""
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs, ddof=1)
    if std_diff == 0: return 0.0
    return mean_diff / std_diff

def run_statistical_analysis():
    input_csv = Path("outputs/csv/final_yolo_summary.csv")
    out_dir = Path("analysis/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "statistical_tests.csv"
    
    if not input_csv.exists():
        print(f"Error: Could not find {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    # We are comparing DrishtiEnhance against the others on Detection Count
    drishti = df['cnt_drishti'].values
    
    comparisons = [
        ("Original Foggy", df['cnt_foggy'].values),
        ("FFA-Net", df['cnt_ffa'].values),
        ("DehazeFormer", df['cnt_df'].values)
    ]
    
    results = []
    
    for baseline_name, baseline_counts in comparisons:
        # Diff: DrishtiEnhance - Baseline
        # Positive diff means DrishtiEnhance found more boxes.
        diffs = drishti - baseline_counts
        
        n = len(diffs)
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs, ddof=1)
        
        # 95% Confidence Interval of the mean difference (using 1.96 approx for z)
        margin = 1.96 * (std_diff / np.sqrt(n)) if n > 0 else 0
        ci_lower = mean_diff - margin
        ci_upper = mean_diff + margin
        
        # Statistical Tests
        t_stat, t_pval = paired_t_test(diffs)
        w_stat, w_pval = wilcoxon_signed_rank(diffs)
        d_val = cohens_d(diffs)
        
        # Interpretation
        # Using alpha = 0.05
        # Note: If p < 0.05, it is significant. But we also note if Drishti is better or worse.
        if t_pval < 0.05:
            if mean_diff > 0:
                interpretation = "Significant Improvement"
            else:
                interpretation = "Significant Degradation"
        else:
            interpretation = "Not Significant"
            
        results.append({
            "Comparison": f"DrishtiEnhance vs {baseline_name}",
            "Mean Difference": round(mean_diff, 4),
            "95% CI Lower": round(ci_lower, 4),
            "95% CI Upper": round(ci_upper, 4),
            "Paired t-test p-value": round(t_pval, 5),
            "Wilcoxon p-value": round(w_pval, 5),
            "Cohen's d": round(d_val, 4),
            "Interpretation": interpretation
        })
        
    df_results = pd.DataFrame(results)
    df_results.to_csv(out_csv, index=False)
    
    # Print out beautifully to terminal
    print("\n--- Statistical Comparison (DrishtiEnhance vs Baselines) ---\n")
    for r in results:
        print(f"[{r['Comparison']}]")
        print(f"  Mean Difference: {r['Mean Difference']} (95% CI: [{r['95% CI Lower']}, {r['95% CI Upper']}])")
        print(f"  Paired t-test p-val: {r['Paired t-test p-value']}")
        print(f"  Wilcoxon p-val:      {r['Wilcoxon p-value']}")
        cd_val = r["Cohen's d"]
        print(f"  Cohen's d:           {cd_val}")
        print(f"  Result:              {r['Interpretation']}\n")
        
    print(f"Saved results to: {out_csv}")

if __name__ == "__main__":
    run_statistical_analysis()
