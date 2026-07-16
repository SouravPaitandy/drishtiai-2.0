import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_confidence_plots():
    # ---------------------------------------------------------
    # Setup Paths
    # ---------------------------------------------------------
    input_csv = Path("outputs/csv/final_yolo_summary.csv")
    out_dir_fig = Path("analysis/figures")
    out_dir_csv = Path("analysis/csv")
    
    out_dir_fig.mkdir(parents=True, exist_ok=True)
    out_dir_csv.mkdir(parents=True, exist_ok=True)
    
    out_fig_hist = out_dir_fig / "confidence_distribution.png"
    out_fig_box = out_dir_fig / "confidence_boxplot.png"
    out_csv = out_dir_csv / "confidence_statistics.csv"

    # ---------------------------------------------------------
    # Load Data
    # ---------------------------------------------------------
    if not input_csv.exists():
        print(f"Error: Could not find merged CSV at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    n_images = len(df)
    
    methods = [
        ("Original Foggy", "conf_foggy", '#8c564b'),
        ("FFA-Net", "conf_ffa", '#1f77b4'),
        ("DehazeFormer", "conf_df", '#ff7f0e'),
        ("DrishtiEnhance", "conf_drishti", '#2ca02c')
    ]
    
    labels = [m[0] for m in methods]
    colors = [m[2] for m in methods]

    # Extract data, strictly ignoring 0.0 values which signify 'no detections'
    data = []
    for label, col, color in methods:
        series = df[col]
        # Filter out 0.0 (no detection) to avoid skewing true confidence
        valid_series = series[series > 0]
        data.append(valid_series.values)

    # ---------------------------------------------------------
    # Generate Statistics
    # ---------------------------------------------------------
    stats_list = []
    for i, (label, col, _) in enumerate(methods):
        valid_series = pd.Series(data[i])
        
        n = len(valid_series)
        mean_val = valid_series.mean()
        std_val = valid_series.std()
        
        # 95% CI of the mean using normal approximation (1.96 * SE)
        se = std_val / np.sqrt(n) if n > 0 else 0
        ci_95 = 1.96 * se
        
        stats_list.append({
            "Method": label,
            "Valid Images (N)": n,
            "Mean": mean_val,
            "Median": valid_series.median(),
            "Std": std_val,
            "95% CI (+/-)": ci_95,
            "Skewness": valid_series.skew(),
            "Kurtosis": valid_series.kurtosis()
        })
        
    df_stats = pd.DataFrame(stats_list)
    df_stats.to_csv(out_csv, index=False)
    print(f"Saved statistics to: {out_csv}")

    # ---------------------------------------------------------
    # Plot 1: Histogram (Overlaid)
    # ---------------------------------------------------------
    plt.style.use('default')
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    
    # We use stepfilled histograms with transparency to avoid hiding data
    for i, (d, label, color) in enumerate(zip(data, labels, colors)):
        ax1.hist(d, bins=20, alpha=0.4, color=color, label=label, edgecolor=color, linewidth=1.5, histtype='stepfilled')
        
        # Overlay mean line
        mean_val = np.mean(d)
        ax1.axvline(mean_val, color=color, linestyle='dashed', linewidth=2, label=f'Mean {label}')
        
    ax1.set_xlabel("Mean Confidence Score", fontsize=12)
    ax1.set_ylabel("Frequency (Number of Images)", fontsize=12)
    ax1.set_title(f"Confidence Score Distribution Across Methods (N={n_images})", fontsize=14, pad=15)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Move legend outside to avoid cluttering the histogram
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True, fontsize=10)
    
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    plt.tight_layout()
    fig1.savefig(out_fig_hist, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {out_fig_hist}")
    plt.close(fig1)

    # ---------------------------------------------------------
    # Plot 2: Boxplot
    # ---------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    boxprops = dict(linewidth=2)
    medianprops = dict(color='black', linewidth=2)
    meanprops = dict(marker='D', markeredgecolor='black', markerfacecolor='white', markersize=8)
    
    bplot = ax2.boxplot(
        data,
        patch_artist=True,
        showmeans=True,
        meanprops=meanprops,
        boxprops=boxprops,
        medianprops=medianprops
    )
    
    # Set labels safely
    ax2.set_xticks(np.arange(1, len(labels) + 1))
    ax2.set_xticklabels(labels, fontsize=12)
    
    # Fill colors
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        
    ax2.set_ylabel("Mean Confidence Score", fontsize=12)
    ax2.set_title(f"Confidence Score Boxplot (N={n_images})", fontsize=14, pad=15)
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Dummy scatter for legend of Mean marker
    ax2.plot([], [], 'wD', markeredgecolor='black', markersize=8, label='Mean')
    ax2.legend(loc='upper left')

    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    fig2.savefig(out_fig_box, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {out_fig_box}")
    plt.close(fig2)

if __name__ == "__main__":
    generate_confidence_plots()
