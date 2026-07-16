import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
from pathlib import Path
from scipy import stats

def main():
    base_dir = Path("d:/All Dev Projects/VisionClearAI/DrishtiAI2")
    
    for d in ["analysis/csv", "analysis/figures", "analysis/reports", "analysis/visualizations/failures", "analysis/visualizations/improvements"]:
        (base_dir / d).mkdir(parents=True, exist_ok=True)
        
    csv_path = base_dir / "outputs/csv/final_yolo_summary.csv"
    
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.")
        return
        
    df = pd.read_csv(csv_path)
    
    # -------------------------------------------------------------------------
    # Plot-TASK 004 - Win/Loss Analysis
    # -------------------------------------------------------------------------
    df['win_loss'] = 'Tie'
    df.loc[df['cnt_drishti'] > df['cnt_foggy'], 'win_loss'] = 'Win'
    df.loc[df['cnt_drishti'] < df['cnt_foggy'], 'win_loss'] = 'Loss'
    
    win_loss_counts = df['win_loss'].value_counts()
    
    total = len(df)
    win_pct = win_loss_counts.get('Win', 0) / total * 100
    loss_pct = win_loss_counts.get('Loss', 0) / total * 100
    tie_pct = win_loss_counts.get('Tie', 0) / total * 100
    
    # Positive gains only
    avg_gain = df[df['win_loss'] == 'Win']['delta_cnt_drishti'].mean() if win_pct > 0 else 0
    # Negative losses only
    avg_loss = df[df['win_loss'] == 'Loss']['delta_cnt_drishti'].mean() if loss_pct > 0 else 0
    
    max_improv = df['delta_cnt_drishti'].max()
    max_degrad = df['delta_cnt_drishti'].min()
    
    wl_summary = pd.DataFrame([{
        "Win_Percent": win_pct,
        "Loss_Percent": loss_pct,
        "Tie_Percent": tie_pct,
        "Avg_Gain": avg_gain,
        "Avg_Loss": avg_loss,
        "Max_Improvement": max_improv,
        "Max_Degradation": max_degrad
    }])
    wl_summary.to_csv(base_dir / "analysis/csv/win_loss_summary.csv", index=False)
    
    plt.figure(figsize=(8, 6))
    colors = ['#2ecc71', '#e74c3c', '#95a5a6'] # Green, Red, Gray
    ax = sns.barplot(x=win_loss_counts.index, y=win_loss_counts.values, palette=colors)
    plt.title("DrishtiEnhance vs Foggy (Win/Loss/Tie)", fontsize=14)
    plt.ylabel("Number of Images", fontsize=12)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=12)
    plt.tight_layout()
    plt.savefig(base_dir / "analysis/figures/win_loss_bar.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Plot-TASK 005 - Best and Worst Performing Images
    # -------------------------------------------------------------------------
    top_improvements = df.nlargest(10, 'delta_cnt_drishti')
    top_failures = df.nsmallest(10, 'delta_cnt_drishti')
    
    top_improvements[['fname', 'cnt_foggy', 'cnt_drishti', 'delta_cnt_drishti', 'conf_drishti']].to_csv(
        base_dir / "analysis/csv/top_improvements.csv", index=False
    )
    top_failures[['fname', 'cnt_foggy', 'cnt_drishti', 'delta_cnt_drishti', 'conf_drishti']].to_csv(
        base_dir / "analysis/csv/top_failures.csv", index=False
    )
    
    with open(base_dir / "analysis/reports/failure_analysis.md", "w") as f:
        f.write("# Failure Analysis Report\n\n")
        f.write("## Overview\n")
        f.write("This report analyzes the top 10 images where DrishtiEnhance resulted in the highest degradation of YOLOv8 object detection performance compared to the original foggy image.\n\n")
        f.write("## Top Failures\n")
        f.write(top_failures[['fname', 'cnt_foggy', 'cnt_drishti', 'delta_cnt_drishti']].to_markdown(index=False) + "\n\n")
        f.write("## Potential Causes (Based on Data)\n")
        f.write("- False Negative Exacerbation: In some cases, extreme fog removal may blur small objects that were barely visible in the original image.\n")
        f.write("- Model Bias: YOLOv8 may be well-trained on specific types of fog but fails when enhancement introduces unnatural contrast or colors.\n")

    # -------------------------------------------------------------------------
    # Plot-TASK 006 - Correlation Analysis
    # -------------------------------------------------------------------------
    methods = [('Foggy', 'cnt_foggy', 'conf_foggy'), 
               ('FFA', 'cnt_ffa', 'conf_ffa'), 
               ('DF', 'cnt_df', 'conf_df'), 
               ('DrishtiEnhance', 'cnt_drishti', 'conf_drishti')]
               
    corr_results = []
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, (name, cnt_col, conf_col) in enumerate(methods):
        cnt = df[cnt_col]
        conf = df[conf_col]
        
        # Calculate correlations
        pearson_r, p_p = stats.pearsonr(cnt, conf)
        spearman_r, p_s = stats.spearmanr(cnt, conf)
        r2 = pearson_r ** 2
        
        corr_results.append({
            "Method": name,
            "Pearson_r": pearson_r,
            "Pearson_p": p_p,
            "Spearman_r": spearman_r,
            "Spearman_p": p_s,
            "R2": r2
        })
        
        sns.scatterplot(x=cnt, y=conf, ax=axes[i], alpha=0.6, color='blue')
        
        # Fit line
        if cnt.std() > 0:
            m, b = np.polyfit(cnt, conf, 1)
            axes[i].plot(cnt, m*cnt + b, color='red', alpha=0.7)
            
        axes[i].set_title(f"{name}\nPearson r={pearson_r:.2f}, R²={r2:.2f}")
        axes[i].set_xlabel("Detection Count")
        axes[i].set_ylabel("Average Confidence")
        axes[i].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(base_dir / "analysis/figures/correlation_analysis.png", dpi=300)
    plt.close()
    
    pd.DataFrame(corr_results).to_csv(base_dir / "analysis/csv/correlation_results.csv", index=False)
    
    # -------------------------------------------------------------------------
    # Plot-TASK 007 - Statistical Comparison
    # -------------------------------------------------------------------------
    def cohend(d1, d2):
        n1, n2 = len(d1), len(d2)
        var1, var2 = np.var(d1, ddof=1), np.var(d2, ddof=1)
        s = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        return (np.mean(d1) - np.mean(d2)) / s if s > 0 else 0

    stat_results = []
    drishti_cnt = df['cnt_drishti']
    
    for baseline, col in [('Foggy', 'cnt_foggy'), ('FFA', 'cnt_ffa'), ('DehazeFormer', 'cnt_df')]:
        base_cnt = df[col]
        
        mean_diff = drishti_cnt.mean() - base_cnt.mean()
        
        # Paired t-test
        t_stat, p_ttest = stats.ttest_rel(drishti_cnt, base_cnt)
        
        # Wilcoxon signed-rank test
        try:
            w_stat, p_wilcoxon = stats.wilcoxon(drishti_cnt, base_cnt)
        except ValueError:
            w_stat, p_wilcoxon = np.nan, np.nan
            
        cd = cohend(drishti_cnt, base_cnt)
        
        # 95% CI of the difference
        diffs = drishti_cnt - base_cnt
        if len(diffs) > 1 and np.std(diffs, ddof=1) > 0:
            ci = stats.t.interval(0.95, len(diffs)-1, loc=np.mean(diffs), scale=stats.sem(diffs))
        else:
            ci = (np.nan, np.nan)
            
        interpretation = "Significant" if p_ttest < 0.05 else "Not Significant"
        
        stat_results.append({
            "Baseline": baseline,
            "Mean_Difference": mean_diff,
            "p_value_ttest": p_ttest,
            "p_value_wilcoxon": p_wilcoxon,
            "Cohen_d": cd,
            "95_CI_lower": ci[0],
            "95_CI_upper": ci[1],
            "Interpretation": interpretation
        })
        
    pd.DataFrame(stat_results).to_csv(base_dir / "analysis/csv/statistical_tests.csv", index=False)
    
    # -------------------------------------------------------------------------
    # Plot-TASK 008 - Research Dashboard
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    
    # Overall style
    plt.style.use('default')
    sns.set_theme(style="whitegrid", rc={"axes.facecolor": "white", "figure.facecolor": "white"})
    
    # Data for plots
    models = ['Foggy', 'FFA', 'DF', 'Drishti']
    mean_dets = [df['cnt_foggy'].mean(), df['cnt_ffa'].mean(), df['cnt_df'].mean(), df['cnt_drishti'].mean()]
    mean_confs = [df['conf_foggy'].mean(), df['conf_ffa'].mean(), df['conf_df'].mean(), df['conf_drishti'].mean()]
    colors_mod = ['#bdc3c7', '#3498db', '#e67e22', '#9b59b6']
    
    # 1. Mean Detection Count
    ax1 = fig.add_subplot(gs[0, 0])
    sns.barplot(x=models, y=mean_dets, ax=ax1, palette=colors_mod)
    ax1.set_title("Mean Detection Count", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Average Boxes per Image")
    for p in ax1.patches:
        ax1.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10)
                    
    # 2. Mean Confidence
    ax2 = fig.add_subplot(gs[0, 1])
    sns.barplot(x=models, y=mean_confs, ax=ax2, palette=colors_mod)
    ax2.set_title("Mean Detection Confidence", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Confidence Score")
    for p in ax2.patches:
        ax2.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10)
                    
    # 3. Detection Distribution (Boxplot)
    ax3 = fig.add_subplot(gs[0, 2])
    det_data = [df['cnt_foggy'], df['cnt_ffa'], df['cnt_df'], df['cnt_drishti']]
    sns.boxplot(data=det_data, ax=ax3, palette=colors_mod)
    ax3.set_xticklabels(models)
    ax3.set_title("Detection Count Distribution", fontsize=12, fontweight='bold')
    ax3.set_ylabel("Number of Detections")
    
    # 4. Win/Loss Rate against Foggy
    ax4 = fig.add_subplot(gs[1, 0])
    # Win rate = instances where Drishti > Foggy
    wins = len(df[df['cnt_drishti'] > df['cnt_foggy']])
    ties = len(df[df['cnt_drishti'] == df['cnt_foggy']])
    losses = len(df[df['cnt_drishti'] < df['cnt_foggy']])
    wedges, texts, autotexts = ax4.pie([wins, ties, losses], labels=['Win', 'Tie', 'Loss'], 
            autopct='%1.1f%%', colors=['#2ecc71', '#95a5a6', '#e74c3c'], startangle=90)
    ax4.set_title("DrishtiEnhance vs Foggy (Win Rate)", fontsize=12, fontweight='bold')
    
    # 5. Summary Text Box
    ax5 = fig.add_subplot(gs[1, 1:])
    ax5.axis('off')
    
    summary_text = (
        f"DATASET SUMMARY (n={len(df)})\n\n"
        f"Statistical Significance (vs Foggy):\n"
        f"  - Paired t-test p-value: {stat_results[0]['p_value_ttest']:.4e} ({stat_results[0]['Interpretation']})\n"
        f"  - Cohen's d (Effect Size): {stat_results[0]['Cohen_d']:.3f}\n\n"
        f"Correlation (Count vs Confidence):\n"
        f"  - DrishtiEnhance Pearson R²: {corr_results[3]['R2']:.3f}\n"
        f"  - Foggy Pearson R²: {corr_results[0]['R2']:.3f}\n\n"
        f"Overall Ranking (by Mean Detections):\n"
    )
    
    # Rank models
    ranked = sorted(list(zip(models, mean_dets)), key=lambda x: x[1], reverse=True)
    for i, (m, val) in enumerate(ranked):
        summary_text += f"  {i+1}. {m} ({val:.2f})\n"
        
    ax5.text(0.1, 0.5, summary_text, fontsize=11, family='monospace', va='center')
    
    plt.suptitle("VisionClearAI Research Dashboard", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(base_dir / "analysis/figures/final_research_dashboard.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All plots and analysis CSVs generated successfully.")

if __name__ == "__main__":
    main()
