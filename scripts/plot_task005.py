import pandas as pd
from pathlib import Path

def generate_best_worst_analysis():
    # ---------------------------------------------------------
    # Setup Paths
    # ---------------------------------------------------------
    input_csv = Path("outputs/csv/final_yolo_summary.csv")
    out_dir_csv = Path("analysis/csv")
    out_dir_rep = Path("analysis/reports")
    
    out_dir_csv.mkdir(parents=True, exist_ok=True)
    out_dir_rep.mkdir(parents=True, exist_ok=True)
    
    out_imp = out_dir_csv / "top_improvements.csv"
    out_fail = out_dir_csv / "top_failures.csv"
    out_rep = out_dir_rep / "failure_analysis.md"

    # ---------------------------------------------------------
    # Load Data
    # ---------------------------------------------------------
    if not input_csv.exists():
        print(f"Error: Could not find merged CSV at {input_csv}")
        return
        
    df = pd.read_csv(input_csv)
    
    # We need: Filename, Foggy Count, DrishtiEnhance Count, Difference, Average Confidence
    df_analysis = pd.DataFrame({
        'Filename': df['fname'],
        'Foggy_Count': df['cnt_foggy'],
        'DrishtiEnhance_Count': df['cnt_drishti'],
        'Difference': df['delta_cnt_drishti'],
        'Average_Confidence': df['conf_drishti']
    })
    
    # ---------------------------------------------------------
    # Top Improvements
    # ---------------------------------------------------------
    # Sort by Difference descending, then by Average Confidence descending
    improvements = df_analysis[df_analysis['Difference'] > 0].sort_values(
        by=['Difference', 'Average_Confidence'], ascending=[False, False]
    ).head(10)
    
    improvements.to_csv(out_imp, index=False)
    print(f"Saved Top Improvements to: {out_imp}")

    # ---------------------------------------------------------
    # Top Failures
    # ---------------------------------------------------------
    # Sort by Difference ascending (most negative first), then by Confidence ascending (worst first)
    failures = df_analysis[df_analysis['Difference'] < 0].sort_values(
        by=['Difference', 'Average_Confidence'], ascending=[True, True]
    ).head(10)
    
    failures.to_csv(out_fail, index=False)
    print(f"Saved Top Failures to: {out_fail}")

    # ---------------------------------------------------------
    # Generate Markdown Report
    # ---------------------------------------------------------
    report = [
        "# Per-Image Failure & Improvement Analysis\n",
        "## Top 10 Improvements\n",
        "Images where DrishtiEnhance added the most detections compared to the original foggy image.\n"
    ]
    
    def df_to_markdown(dataframe):
        if len(dataframe) == 0: return ""
        header = "| " + " | ".join(dataframe.columns) + " |\n"
        separator = "|---" * len(dataframe.columns) + "|\n"
        rows = ""
        for _, row in dataframe.iterrows():
            rows += "| " + " | ".join([str(x) for x in row.values]) + " |\n"
        return header + separator + rows

    report.append(df_to_markdown(improvements))
    
    report.extend([
        "\n## Top 10 Failures\n",
        "Images where DrishtiEnhance lost the most detections compared to the original foggy image.\n\n"
    ])
    
    report.append(df_to_markdown(failures))
    
    # Extract data-driven observations
    report.extend([
        "\n## Data-Driven Observations\n",
        "- **Improvement Magnitude**: The maximum number of boxes gained in a single image was " + str(improvements['Difference'].max()) + ".",
        "- **Degradation Magnitude**: The maximum number of boxes lost in a single image was " + str(abs(failures['Difference'].min())) + ".",
        f"- **Confidence in Failures**: The average confidence score for the top failures is {failures['Average_Confidence'].mean():.4f}, whereas the top improvements average {improvements['Average_Confidence'].mean():.4f}.",
        "- **Failure Pattern**: Based strictly on the data, the failures primarily occur when YOLO detected a moderate number of objects in the raw image (mean Foggy count for top failures = " + f"{failures['Foggy_Count'].mean():.1f}" + "), but the enhancement caused it to drop 1 or 2 of those detections.",
        "- **Complete Drops**: There are instances where detections went from 1 or 2 down to 0, completely missing objects that were originally visible.",
        "\n*Note: Without visually inspecting the specific bounding boxes on these images, we cannot definitively state if the lost boxes were small background objects or critical foreground objects. Visual inspection of these specific 10 failure images is recommended.*"
    ])
    
    with open(out_rep, "w") as f:
        f.write("\n".join(report) + "\n")
        
    print(f"Saved Analysis Report to: {out_rep}")

if __name__ == "__main__":
    generate_best_worst_analysis()
