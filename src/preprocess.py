# /// script
# dependencies = [
#   "pandas",
# ]
# ///
"""
preprocess.py — Data Preprocessing Pipeline
=============================================
Loads the raw Fear & Greed Index and Hyperliquid historical trade datasets,
parses timestamps, performs type coercion, and merges them on a daily date
key. Outputs a clean, analysis-ready CSV to `output/cleaned_merged_data.csv`.
"""

import pandas as pd
import os

def preprocess_data(task_dir=None):
    """
    Load, clean, and merge the Fear & Greed Index with the Hyperliquid
    historical trading dataset.

    Parameters
    ----------
    task_dir : str, optional
        Root directory containing the raw CSV files. Defaults to the
        directory where this script resides (one level up from ``src/``).

    Returns
    -------
    pd.DataFrame
        The merged, cleaned DataFrame (also saved as CSV).
    """
    if task_dir is None:
        task_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    fg_path = os.path.join(task_dir, 'fear_greed_index.csv')
    hd_path = os.path.join(task_dir, 'historical_data.csv')

    print("Loading datasets...")
    df_fg = pd.read_csv(fg_path)
    df_hd = pd.read_csv(hd_path)

    # ── Fear & Greed Index ───────────────────────────────────────────
    print("Preprocessing Fear & Greed Index...")
    df_fg['date'] = pd.to_datetime(df_fg['date']).dt.date.astype(str)
    df_fg = df_fg.rename(columns={
        'value': 'Sentiment Value',
        'classification': 'Sentiment Classification'
    })
    df_fg = df_fg[['date', 'Sentiment Value', 'Sentiment Classification']]

    # ── Historical Trading Data ──────────────────────────────────────
    print("Preprocessing Historical Trading Data...")
    df_hd['datetime_ist'] = pd.to_datetime(df_hd['Timestamp IST'], dayfirst=True)
    df_hd['date_ist'] = df_hd['datetime_ist'].dt.date.astype(str)

    # Ensure numeric types
    numeric_cols = ['Closed PnL', 'Size USD', 'Size Tokens', 'Execution Price', 'Fee']
    for col in numeric_cols:
        df_hd[col] = pd.to_numeric(df_hd[col], errors='coerce').fillna(0.0)

    # ── Merge ────────────────────────────────────────────────────────
    print("Merging datasets on Date...")
    df_merged = pd.merge(df_hd, df_fg, left_on='date_ist', right_on='date', how='inner')
    df_merged = df_merged.drop(columns=['date']).rename(columns={'date_ist': 'Date'})
    df_merged = df_merged.sort_values(by='datetime_ist').reset_index(drop=True)

    print(f"Preprocessed data shape: {df_merged.shape}")
    print(f"Overlapping Date Range: {df_merged['Date'].min()} to {df_merged['Date'].max()}")

    # ── Persist ──────────────────────────────────────────────────────
    output_dir = os.path.join(task_dir, 'output')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'cleaned_merged_data.csv')
    df_merged.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to {output_path}")

    return df_merged


if __name__ == '__main__':
    preprocess_data()
