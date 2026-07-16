import pandas as pd
from pathlib import Path

def merge_and_clean_yolo_results():
    baseline_csv = Path("outputs/csv/foggy_yolo_summary.csv")
    drishti_csv = Path("outputs/csv/drishtienhance_yolo_summary.csv")
    final_output = Path("outputs/csv/final_yolo_summary.csv")
    
    if not baseline_csv.exists():
        print(f"Error: Baseline CSV not found at {baseline_csv}")
        return
    if not drishti_csv.exists():
        print(f"Error: Drishti CSV not found at {drishti_csv}")
        return

    # 1. Load baseline and drop duplicates
    print(f"Loading baseline CSV: {baseline_csv}")
    df_baseline = pd.read_csv(baseline_csv)
    initial_len = len(df_baseline)
    df_baseline = df_baseline.drop_duplicates(subset=['fname'])
    cleaned_len = len(df_baseline)
    print(f"  -> Dropped {initial_len - cleaned_len} duplicate rows from baseline.")
    print(f"  -> Baseline unique images: {cleaned_len}")

    # 2. Load DrishtiEnhance results
    print(f"\nLoading DrishtiEnhance CSV: {drishti_csv}")
    df_drishti = pd.read_csv(drishti_csv)
    print(f"  -> Drishti unique images: {len(df_drishti)}")

    # 3. Merge dataframes
    # Use inner merge to ensure we only keep images present in both sets
    print("\nMerging results on 'fname'...")
    df_merged = pd.merge(df_baseline, df_drishti[['fname', 'cnt_drishti', 'conf_drishti']], on='fname', how='inner')
    print(f"  -> Merged dataset size: {len(df_merged)}")

    # 4. Compute Drishti deltas
    # delta = drishti - original (foggy)
    df_merged['delta_cnt_drishti'] = df_merged['cnt_drishti'] - df_merged['cnt_foggy']
    df_merged['delta_conf_drishti'] = df_merged['conf_drishti'] - df_merged['conf_foggy']

    # Round confidence deltas to 6 decimals
    df_merged['delta_conf_drishti'] = df_merged['delta_conf_drishti'].round(6)

    # Reorder columns to make logical sense (grouping original, ffa, df, drishti, and then deltas)
    # Existing columns: fname, cnt_foggy, conf_foggy, cnt_ffa, conf_ffa, cnt_df, conf_df, 
    #                   delta_cnt_ffa, delta_conf_ffa, delta_cnt_df, delta_conf_df,
    #                   cnt_drishti, conf_drishti, delta_cnt_drishti, delta_conf_drishti
    columns_order = [
        'fname',
        'cnt_foggy', 'conf_foggy',
        'cnt_ffa', 'conf_ffa',
        'cnt_df', 'conf_df',
        'cnt_drishti', 'conf_drishti',
        'delta_cnt_drishti', 'delta_conf_drishti'
    ]
    df_merged = df_merged[columns_order]

    # 5. Save final summary
    final_output.parent.mkdir(parents=True, exist_ok=True)
    df_merged.to_csv(final_output, index=False)
    print(f"\nSaved final YOLO summary to: {final_output}")

    # Print a quick comparison summary table
    print("\n" + "="*50)
    print("  MEAN METRICS ACROSS ALL 101 IMAGES")
    print("="*50)
    print(f"  Original (Foggy) : {df_merged['cnt_foggy'].mean():.2f} dets, conf = {df_merged['conf_foggy'].mean():.4f}")
    print(f"  FFA-Net          : {df_merged['cnt_ffa'].mean():.2f} dets, conf = {df_merged['conf_ffa'].mean():.4f}")
    print(f"  DehazeFormer     : {df_merged['cnt_df'].mean():.2f} dets, conf = {df_merged['conf_df'].mean():.4f}")
    print(f"  DrishtiEnhance   : {df_merged['cnt_drishti'].mean():.2f} dets, conf = {df_merged['conf_drishti'].mean():.4f}")
    print("="*50)

if __name__ == "__main__":
    merge_and_clean_yolo_results()
