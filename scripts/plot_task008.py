import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

def plot_research_dashboard():
    # Setup Paths
    base_dir = Path("d:/All Dev Projects/VisionClearAI/DrishtiAI2")
    yolo_csv = base_dir / "outputs/csv/final_yolo_summary.csv"
    win_loss_csv = base_dir / "analysis/csv/win_loss_summary.csv"
    stats_csv = base_dir / "analysis/csv/statistical_tests.csv"
    
    out_dir = base_dir / "analysis/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fig = out_dir / "final_research_dashboard.png"
    
    # Load Data
    df_yolo = pd.read_csv(yolo_csv)
    df_stats = pd.read_csv(stats_csv)
    
    methods = [
        ("Original Foggy", 'cnt_foggy', 'conf_foggy', '#1f77b4'),
        ("FFA-Net", 'cnt_ffa', 'conf_ffa', '#ff7f0e'),
        ("DehazeFormer", 'cnt_df', 'conf_df', '#9467bd'),
        ("DrishtiEnhance", 'cnt_drishti', 'conf_drishti', '#2ca02c')
    ]
    
    # Calculate Overview Metrics
    overview_data = []
    
    mean_counts = {}
    for name, cnt_col, conf_col, color in methods:
        mean_cnt = df_yolo[cnt_col].mean()
        # For confidence, we exclude 0s (no detections) to be accurate
        conf_vals = df_yolo.loc[df_yolo[cnt_col] > 0, conf_col]
        mean_conf = conf_vals.mean() if len(conf_vals) > 0 else 0
        
        # Get Win Rate vs Foggy
        if name == "Original Foggy":
            win_rate = "-"
        else:
            wins = (df_yolo[cnt_col] > df_yolo['cnt_foggy']).sum()
            total = len(df_yolo)
            win_rate = f"{(wins/total)*100:.1f}%"
                
        mean_counts[name] = mean_cnt
        overview_data.append({
            "Method": name,
            "Mean Detections": round(mean_cnt, 2),
            "Mean Confidence": round(mean_conf, 3),
            "Win Rate vs Foggy": win_rate
        })
        
    # Determine ranks based on mean detections (highest is best)
    ranked_methods = sorted(mean_counts.items(), key=lambda x: x[1], reverse=True)
    ranks = {method: rank+1 for rank, (method, _) in enumerate(ranked_methods)}
    
    for row in overview_data:
        row["Overall Rank"] = ranks[row["Method"]]
        
    # Create Figure
    plt.style.use('default')
    fig = plt.figure(figsize=(16, 12), facecolor='white')
    gs = gridspec.GridSpec(3, 2, height_ratios=[0.8, 2, 1.2], hspace=0.4, wspace=0.2)
    
    # -------------------------------------------------------------
    # TOP ROW: Overview Table
    # -------------------------------------------------------------
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis('off')
    ax_top.set_title("Table 1: Overall Enhancement Performance Metrics", fontsize=14, fontweight='bold', pad=10)
    
    col_labels = ["Method", "Mean Detections", "Mean Confidence", "Win Rate vs Foggy", "Overall Rank"]
    cell_text = [[row[c] for c in col_labels] for row in overview_data]
    
    table1 = ax_top.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center')
    table1.auto_set_font_size(False)
    table1.set_fontsize(12)
    table1.scale(1, 2)
    
    # Style Table 1 Header
    for (row, col), cell in table1.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#f2f2f2')
        cell.set_edgecolor('#dddddd')
    
    # -------------------------------------------------------------
    # MIDDLE ROW: Violin Plots
    # -------------------------------------------------------------
    ax_cnt = fig.add_subplot(gs[1, 0])
    ax_conf = fig.add_subplot(gs[1, 1])
    
    plot_data_cnt = []
    plot_data_conf = []
    labels = []
    colors = []
    
    for name, cnt_col, conf_col, color in methods:
        plot_data_cnt.append(df_yolo[cnt_col].values)
        plot_data_conf.append(df_yolo.loc[df_yolo[cnt_col] > 0, conf_col].values)
        labels.append(name)
        colors.append(color)
        
    def create_violin(ax, data, title, ylabel):
        parts = ax.violinplot(data, showmeans=True, showmedians=False, showextrema=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_edgecolor('black')
            pc.set_alpha(0.6)
        
        # Color the lines
        parts['cbars'].set_color('black')
        parts['cmaxes'].set_color('black')
        parts['cmins'].set_color('black')
        parts['cmeans'].set_color('red')
        
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    create_violin(ax_cnt, plot_data_cnt, "Figure 1: Detection Count Distribution", "Number of Detections")
    create_violin(ax_conf, plot_data_conf, "Figure 2: Confidence Score Distribution", "Average Confidence Score")
    ax_conf.set_ylim(0, 1)

    # -------------------------------------------------------------
    # BOTTOM ROW: Statistical Tests Table
    # -------------------------------------------------------------
    ax_bot = fig.add_subplot(gs[2, :])
    ax_bot.axis('off')
    ax_bot.set_title("Table 2: Statistical Significance vs DrishtiEnhance", fontsize=14, fontweight='bold', pad=10)
    
    stat_cols = ["Comparison", "Mean Difference", "95% CI Lower", "95% CI Upper", "Paired t-test p-value", "Wilcoxon p-value", "Cohen's d", "Interpretation"]
    # Re-map cols specifically to clean up formatting if needed
    stat_cell_text = []
    for _, row in df_stats.iterrows():
        stat_cell_text.append([
            row["Comparison"],
            f"{row['Mean Difference']:.4f}",
            f"[{row['95% CI Lower']:.4f}, {row['95% CI Upper']:.4f}]",
            f"{row['Paired t-test p-value']:.4f}",
            f"{row['Wilcoxon p-value']:.4f}",
            f"{row['Cohen\'s d']:.4f}",
            row["Interpretation"]
        ])
    
    # Adjust headers for table
    display_stat_cols = ["Comparison", "Mean Diff", "95% CI", "t-test p", "Wilcoxon p", "Cohen's d", "Conclusion"]
    
    table2 = ax_bot.table(cellText=stat_cell_text, colLabels=display_stat_cols, loc='center', cellLoc='center')
    table2.auto_set_font_size(False)
    table2.set_fontsize(11)
    table2.scale(1, 2)
    
    # Style Table 2 Header
    for (row, col), cell in table2.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#f2f2f2')
        # Highlight significant degradation in light red
        if row > 0 and col == 6 and "Degradation" in stat_cell_text[row-1][6]:
            cell.set_text_props(color='darkred', weight='bold')
        cell.set_edgecolor('#dddddd')

    plt.tight_layout()
    # Add a main suptitle
    fig.suptitle("Performance Analysis Dashboard: YOLOv8 Object Detection on Hazy Images", 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # Adjust the top so the suptitle doesn't overlap the first table
    plt.subplots_adjust(top=0.92)
    
    fig.savefig(out_fig, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved dashboard to {out_fig}")
    plt.close(fig)

if __name__ == "__main__":
    plot_research_dashboard()
