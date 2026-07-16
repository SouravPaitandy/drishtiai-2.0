import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_per_image_analysis():
    # ---------------------------------------------------------
    # Setup Paths
    # ---------------------------------------------------------
    input_csv = Path("outputs/csv/final_yolo_summary.csv")
    out_dir_csv = Path("analysis/csv")
    out_dir_fig = Path("analysis/figures")
    out_dir_rep = Path("analysis/reports")
    
    for p in [out_dir_csv, out_dir_fig, out_dir_rep]:
        p.mkdir(parents=True, exist_ok=True)
        
    out_csv = out_dir_csv / "per_image_comparison.csv"
    out_fig = out_dir_fig / "per_image_delta.png"
    out_rep = out_dir_rep / "per_image_summary.md"

    # ---------------------------------------------------------
    # Load Data & Compute Deltas
    # ---------------------------------------------------------
    if not input_csv.exists():
        print(f"Error: Could not find merged CSV at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    # We already have some of these in the merged CSV, but let's strictly 
    # extract exactly what the prompt asked for into a new dataframe.
    df_compare = pd.DataFrame({
        'fname': df['fname'],
        'Foggy_Count': df['cnt_foggy'],
        'FFA_Count': df['cnt_ffa'],
        'DF_Count': df['cnt_df'],
        'DrishtiEnhance_Count': df['cnt_drishti']
    })
    
    df_compare['Delta_FFA'] = df_compare['FFA_Count'] - df_compare['Foggy_Count']
    df_compare['Delta_DF'] = df_compare['DF_Count'] - df_compare['Foggy_Count']
    df_compare['Delta_Drishti'] = df_compare['DrishtiEnhance_Count'] - df_compare['Foggy_Count']
    
    df_compare.to_csv(out_csv, index=False)
    print(f"Saved per-image data to: {out_csv}")

    # ---------------------------------------------------------
    # Compute Summary Statistics
    # ---------------------------------------------------------
    methods = [
        ("FFA-Net", 'Delta_FFA'),
        ("DehazeFormer", 'Delta_DF'),
        ("DrishtiEnhance", 'Delta_Drishti')
    ]
    
    summary_md = ["# Per-Image Detection Difference Analysis\n"]
    summary_md.append("Comparison of detection counts against the Original Foggy baseline.\n")
    summary_md.append("| Method | Improved (>0) | Degraded (<0) | Unchanged (==0) |")
    summary_md.append("|---|---|---|---|")
    
    for name, col in methods:
        series = df_compare[col]
        improved = (series > 0).sum()
        degraded = (series < 0).sum()
        unchanged = (series == 0).sum()
        
        summary_md.append(f"| {name} | {improved} | {degraded} | {unchanged} |")
        
    with open(out_rep, "w") as f:
        f.write("\n".join(summary_md) + "\n")
    print(f"Saved summary report to: {out_rep}")

    # ---------------------------------------------------------
    # Plotting (Matplotlib ONLY)
    # ---------------------------------------------------------
    plt.style.use('default')
    
    # Create 3 subplots sharing the X axis
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(14, 10), sharex=True)
    
    x_indices = np.arange(len(df_compare))
    
    for i, (name, col) in enumerate(methods):
        ax = axes[i]
        y_values = df_compare[col].values
        
        # Determine colors based on value
        colors = ['#2ca02c' if y > 0 else '#d62728' if y < 0 else '#7f7f7f' for y in y_values]
        
        # Plot bars
        bars = ax.bar(x_indices, y_values, color=colors, width=0.8)
        
        # Zero reference line
        ax.axhline(0, color='black', linewidth=1.2)
        
        # Formatting
        ax.set_title(f"Detection Delta: {name} vs Original Foggy", fontsize=12, pad=10)
        ax.set_ylabel("Delta", fontsize=10)
        
        # Y-axis symmetric limits so plots are comparable
        y_max = max(abs(df_compare[['Delta_FFA', 'Delta_DF', 'Delta_Drishti']].values.max()), 
                    abs(df_compare[['Delta_FFA', 'Delta_DF', 'Delta_Drishti']].values.min()))
        # Give a little padding
        y_max = y_max + 1 if y_max > 0 else 5
        ax.set_ylim(-y_max, y_max)
        
        # Grid
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Clean spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Custom legend for the colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ca02c', edgecolor='black', label='Improved (Added Detections)'),
        Patch(facecolor='#d62728', edgecolor='black', label='Degraded (Lost Detections)'),
        Patch(facecolor='#7f7f7f', edgecolor='black', label='Unchanged')
    ]
    
    axes[0].legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 1.3), ncol=3, frameon=False)
    
    axes[-1].set_xlabel("Image Index", fontsize=12)
    
    plt.tight_layout()
    fig.subplots_adjust(top=0.90)  # Make room for the legend
    
    fig.savefig(out_fig, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {out_fig}")
    plt.close(fig)

if __name__ == "__main__":
    generate_per_image_analysis()
