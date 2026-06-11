# /// script
# dependencies = [
#   "pandas",
# ]
# ///
import pandas as pd
import os

def preprocess_data(task_dir='/Users/abhi/Desktop/Task'):
    fg_path = os.path.join(task_dir, 'fear_greed_index.csv')
    hd_path = os.path.join(task_dir, 'historical_data.csv')
    
    print("Loading datasets...")
    df_fg = pd.read_csv(fg_path)
    df_hd = pd.read_csv(hd_path)
    
    print("Preprocessing Fear & Greed Index...")
    df_fg['date'] = pd.to_datetime(df_fg['date']).dt.date.astype(str)
    # Rename columns for clarity
    df_fg = df_fg.rename(columns={
        'value': 'Sentiment Value',
        'classification': 'Sentiment Classification'
    })
    # Keep only required columns from sentiment dataset
    df_fg = df_fg[['date', 'Sentiment Value', 'Sentiment Classification']]
    
    print("Preprocessing Historical Trading Data...")
    # Parse IST Timestamp
    df_hd['datetime_ist'] = pd.to_datetime(df_hd['Timestamp IST'], dayfirst=True)
    df_hd['date_ist'] = df_hd['datetime_ist'].dt.date.astype(str)
    
    # Let's ensure Closed PnL is numeric
    df_hd['Closed PnL'] = pd.to_numeric(df_hd['Closed PnL'], errors='coerce').fillna(0.0)
    
    # Calculate Trade Value in USD if not already present, and ensure sizes are numeric
    df_hd['Size USD'] = pd.to_numeric(df_hd['Size USD'], errors='coerce').fillna(0.0)
    df_hd['Size Tokens'] = pd.to_numeric(df_hd['Size Tokens'], errors='coerce').fillna(0.0)
    df_hd['Execution Price'] = pd.to_numeric(df_hd['Execution Price'], errors='coerce').fillna(0.0)
    df_hd['Fee'] = pd.to_numeric(df_hd['Fee'], errors='coerce').fillna(0.0)
    
    print("Merging datasets on Date...")
    # Merge on the trader's IST date matching the daily sentiment date
    df_merged = pd.merge(df_hd, df_fg, left_on='date_ist', right_on='date', how='inner')
    
    # Drop redundant date column and rename columns
    df_merged = df_merged.drop(columns=['date'])
    df_merged = df_merged.rename(columns={'date_ist': 'Date'})
    
    # Sort by datetime_ist
    df_merged = df_merged.sort_values(by='datetime_ist').reset_index(drop=True)
    
    print(f"Preprocessed data shape: {df_merged.shape}")
    print(f"Overlapping Date Range: {df_merged['Date'].min()} to {df_merged['Date'].max()}")
    
    # Save the preprocessed dataset
    output_dir = os.path.join(task_dir, 'output')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'cleaned_merged_data.csv')
    df_merged.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to {output_path}")
    
    return df_merged

if __name__ == '__main__':
    preprocess_data()
