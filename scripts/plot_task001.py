import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_detection_count_plot():
    # ---------------------------------------------------------
    # Setup Paths
    # ---------------------------------------------------------
    input_csv = Path("outputs/csv/final_yolo_summary.csv")
    out_dir_fig = Path("analysis/figures")
    out_dir_csv = Path("analysis/csv")
    
    out_dir_fig.mkdir(parents=True, exist_ok=True)
    out_dir_csv.mkdir(parents=True, exist_ok=True)
    
    out_fig = out_dir_fig / "detection_count_distribution.png"
    out_csv = out_dir_csv / "detection_count_statistics.csv"

    # ---------------------------------------------------------
    # Load Data
    # ---------------------------------------------------------
    if not input_csv.exists():
        print(f"Error: Could not find merged CSV at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    n_images = len(df)
    
    methods = [
        ("Original Foggy", "cnt_foggy"),
        ("FFA-Net", "cnt_ffa"),
        ("DehazeFormer", "cnt_df"),
        ("DrishtiEnhance", "cnt_drishti")
    ]
    
    labels = [m[0] for m in methods]
    data = [df[m[1]].values for m in methods]

    # ---------------------------------------------------------
    # Generate Statistics
    # ---------------------------------------------------------
    stats_list = []
    for label, col in methods:
        series = df[col]
        stats_list.append({
            "Method": label,
            "Mean": series.mean(),
            "Median": series.median(),
            "Std": series.std(),
            "Min": series.min(),
            "Max": series.max(),
            "Q1": series.quantile(0.25),
            "Q3": series.quantile(0.75)
        })
        
    df_stats = pd.DataFrame(stats_list)
    df_stats.to_csv(out_csv, index=False)
    print(f"Saved statistics to: {out_csv}")

    # ---------------------------------------------------------
    # Plotting (Matplotlib ONLY, Publication Quality)
    # ---------------------------------------------------------
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create violin plot
    parts = ax.violinplot(
        data,
        showmeans=False,
        showmedians=False,
        showextrema=False
    )

    # Colors for violins
    colors = ['#8c564b', '#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor('black')
        pc.set_alpha(0.6)

    # Add custom markers for Mean and Median
    # Also add standard boxplot whiskers manually or just use plot markers
    for i, d in enumerate(data):
        pos = i + 1
        q1, median, q3 = np.percentile(d, [25, 50, 75])
        mean_val = np.mean(d)
        min_val, max_val = np.min(d), np.max(d)
        
        # Whiskers (Min to Max)
        ax.plot([pos, pos], [min_val, max_val], color='black', alpha=0.5, linewidth=1.5)
        # Interquartile range (IQR) box
        ax.plot([pos, pos], [q1, q3], color='black', linewidth=4.5)
        
        # Median marker (White dot)
        ax.plot(pos, median, 'wo', markersize=6, zorder=3, label='Median' if i==0 else "")
        # Mean marker (Red star)
        ax.plot(pos, mean_val, 'r*', markersize=8, zorder=3, label='Mean' if i==0 else "")

    # Formatting
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Number of Detections (Per Image)", fontsize=12)
    ax.set_title(f"Detection Count Distribution Across Enhancement Methods (N={n_images})", fontsize=14, pad=15)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Legend
    ax.legend(loc='upper left', frameon=True, fontsize=10)
    
    # Spines adjustments for clean look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    
    # Save as 300 DPI
    fig.savefig(out_fig, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {out_fig}")
    plt.close()

if __name__ == "__main__":
    generate_detection_count_plot()
