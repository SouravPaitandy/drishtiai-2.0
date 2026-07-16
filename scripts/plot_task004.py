import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def generate_win_loss_analysis():
    # ---------------------------------------------------------
    # Setup Paths
    # ---------------------------------------------------------
    input_csv = Path("analysis/csv/per_image_comparison.csv")
    out_dir_csv = Path("analysis/csv")
    out_dir_fig = Path("analysis/figures")
    
    out_dir_csv.mkdir(parents=True, exist_ok=True)
    out_dir_fig.mkdir(parents=True, exist_ok=True)
    
    out_csv = out_dir_csv / "win_loss_summary.csv"
    out_fig = out_dir_fig / "win_loss_bar.png"

    # ---------------------------------------------------------
    # Load Data
    # ---------------------------------------------------------
    if not input_csv.exists():
        print(f"Error: Could not find delta CSV at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    n_images = len(df)
    
    methods = [
        ("FFA-Net", 'Delta_FFA'),
        ("DehazeFormer", 'Delta_DF'),
        ("DrishtiEnhance", 'Delta_Drishti')
    ]
    
    # ---------------------------------------------------------
    # Compute Statistics
    # ---------------------------------------------------------
    stats_list = []
    
    for name, col in methods:
        series = df[col]
        
        wins = (series > 0).sum()
        losses = (series < 0).sum()
        ties = (series == 0).sum()
        
        win_pct = (wins / n_images) * 100
        loss_pct = (losses / n_images) * 100
        tie_pct = (ties / n_images) * 100
        
        # Average gain (only where it improved)
        avg_gain = series[series > 0].mean() if wins > 0 else 0.0
        # Average loss (only where it degraded)
        avg_loss = series[series < 0].mean() if losses > 0 else 0.0
        
        max_improvement = series.max()
        max_degradation = series.min()
        
        stats_list.append({
            "Method": name,
            "Wins": wins,
            "Losses": losses,
            "Ties": ties,
            "Win %": round(win_pct, 1),
            "Loss %": round(loss_pct, 1),
            "Tie %": round(tie_pct, 1),
            "Average Gain": round(avg_gain, 2),
            "Average Loss": round(avg_loss, 2),
            "Maximum Improvement": max_improvement,
            "Maximum Degradation": max_degradation
        })
        
    df_stats = pd.DataFrame(stats_list)
    df_stats.to_csv(out_csv, index=False)
    print(f"Saved Win/Loss stats to: {out_csv}")

    # ---------------------------------------------------------
    # Plotting: Stacked Bar Chart
    # ---------------------------------------------------------
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    method_names = [s["Method"] for s in stats_list]
    win_pcts = [s["Win %"] for s in stats_list]
    tie_pcts = [s["Tie %"] for s in stats_list]
    loss_pcts = [s["Loss %"] for s in stats_list]
    
    # We will stack them: Loss (Red), Tie (Gray), Win (Green)
    bar_width = 0.6
    indices = np.arange(len(method_names))
    
    # Bottom offsets for stacking
    bottom_loss = np.zeros(len(method_names))
    bottom_tie = np.array(loss_pcts)
    bottom_win = bottom_tie + np.array(tie_pcts)
    
    # Create the stacked bars
    p1 = ax.bar(indices, loss_pcts, bar_width, label='Loss (< Foggy)', color='#d62728', edgecolor='white')
    p2 = ax.bar(indices, tie_pcts, bar_width, bottom=bottom_tie, label='Tie (== Foggy)', color='#7f7f7f', edgecolor='white')
    p3 = ax.bar(indices, win_pcts, bar_width, bottom=bottom_win, label='Win (> Foggy)', color='#2ca02c', edgecolor='white')
    
    # Add text labels inside the bars
    def add_labels(rects, values, threshold=5):
        for rect, val in zip(rects, values):
            if val >= threshold:  # Only label if big enough to fit
                height = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2, 
                    rect.get_y() + height / 2,
                    f'{val:.1f}%',
                    ha='center', va='center', color='white', fontweight='bold'
                )

    add_labels(p1, loss_pcts)
    add_labels(p2, tie_pcts, threshold=10) # Ties are usually big, higher threshold
    add_labels(p3, win_pcts)

    # Formatting
    ax.set_xticks(indices)
    ax.set_xticklabels(method_names, fontsize=12)
    ax.set_ylabel('Percentage of Images (%)', fontsize=12)
    ax.set_title(f'Win / Tie / Loss Analysis vs Original Foggy (N={n_images})', fontsize=14, pad=15)
    
    # Set y-axis to exactly 100%
    ax.set_ylim(0, 100)
    
    # Legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.0))
    
    # Clean spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(out_fig, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {out_fig}")
    plt.close(fig)

if __name__ == "__main__":
    generate_win_loss_analysis()
