import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_correlation_analysis():
    # ---------------------------------------------------------
    # Setup Paths
    # ---------------------------------------------------------
    input_csv = Path("outputs/csv/final_yolo_summary.csv")
    out_dir_csv = Path("analysis/csv")
    out_dir_fig = Path("analysis/figures")
    
    out_dir_csv.mkdir(parents=True, exist_ok=True)
    out_dir_fig.mkdir(parents=True, exist_ok=True)
    
    out_csv = out_dir_csv / "correlation_results.csv"
    out_fig = out_dir_fig / "correlation_analysis.png"

    # ---------------------------------------------------------
    # Load Data
    # ---------------------------------------------------------
    if not input_csv.exists():
        print(f"Error: Could not find merged CSV at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    methods = [
        ("Original Foggy", 'cnt_foggy', 'conf_foggy', '#1f77b4'),
        ("FFA-Net", 'cnt_ffa', 'conf_ffa', '#ff7f0e'),
        ("DehazeFormer", 'cnt_df', 'conf_df', '#9467bd'),
        ("DrishtiEnhance", 'cnt_drishti', 'conf_drishti', '#2ca02c')
    ]
    
    # ---------------------------------------------------------
    # Compute Statistics & Plot
    # ---------------------------------------------------------
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    results = []
    
    for i, (name, col_cnt, col_conf, color) in enumerate(methods):
        # We must filter out images with 0 detections because they are artificially
        # assigned a confidence of 0.0, which creates a false strong correlation at the origin.
        mask = df[col_cnt] > 0
        df_valid = df[mask]
        
        x = df_valid[col_cnt].values
        y = df_valid[col_conf].values
        
        # Calculate Pearson and Spearman correlations using pandas
        pearson = df_valid[col_cnt].corr(df_valid[col_conf], method='pearson')
        # Spearman is just Pearson on the ranked variables, this avoids scipy dependency
        spearman = df_valid[col_cnt].rank().corr(df_valid[col_conf].rank(), method='pearson')
        
        # R^2 for a simple linear regression is the square of Pearson's r
        r2 = pearson ** 2
        
        results.append({
            "Method": name,
            "Valid_Images": len(df_valid),
            "Pearson_r": round(pearson, 4),
            "Spearman_rho": round(spearman, 4),
            "R2": round(r2, 4)
        })
        
        # Plotting
        ax = axes[i]
        
        # Scatter plot
        ax.scatter(x, y, alpha=0.7, color=color, edgecolor='k', s=50)
        
        # Trendline (Degree 1 polynomial)
        if len(x) > 1:
            m, b = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, m*x_line + b, color='red', linestyle='--', linewidth=2)
            
        # Formatting
        ax.set_title(f"{name}", fontsize=14, fontweight='bold')
        ax.set_xlabel("Detection Count", fontsize=12)
        ax.set_ylabel("Average Confidence", fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)
        
        # Ensure y-axis covers 0 to 1 for confidence (mostly to standardize plots)
        ax.set_ylim(0, 1.0)
        
        # Add text box with metrics
        textstr = '\n'.join((
            f'Pearson $r$ = {pearson:.2f}',
            f'Spearman $\\rho$ = {spearman:.2f}',
            f'$R^2$ = {r2:.2f}'
        ))
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=props)

    plt.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.suptitle("Correlation: Detection Count vs Confidence (Excluding 0 Detections)", fontsize=16, fontweight='bold')
    
    fig.savefig(out_fig, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {out_fig}")
    plt.close(fig)

    # Save CSV
    df_results = pd.DataFrame(results)
    df_results.to_csv(out_csv, index=False)
    print(f"Saved stats to: {out_csv}")

if __name__ == "__main__":
    generate_correlation_analysis()
