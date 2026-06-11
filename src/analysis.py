# /// script
# dependencies = [
#   "pandas",
#   "numpy",
#   "scipy",
#   "scikit-learn",
# ]
# ///
import pandas as pd
import numpy as np
import os
import json
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def run_analysis(task_dir='/Users/abhi/Desktop/Task'):
    cleaned_path = os.path.join(task_dir, 'output', 'cleaned_merged_data.csv')
    if not os.path.exists(cleaned_path):
        raise FileNotFoundError(f"Cleaned merged data not found at {cleaned_path}. Please run preprocess.py first.")
    
    print("Loading preprocessed dataset...")
    df = pd.read_csv(cleaned_path)
    
    analysis_results = {}
    
    # 1. REGIME-LEVEL PERFORMANCE ANALYSIS
    print("Running Regime-level Performance Analysis...")
    # Filter for trades that realize PnL to get correct Win Rate and Profit Factor
    # Realized PnL occurs when Closed PnL is non-zero
    pnl_trades = df[df['Closed PnL'] != 0.0].copy()
    
    regime_stats = []
    # Order sentiment regimes logically
    regime_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    
    # Define group mappings
    groups = df.groupby('Sentiment Classification')
    pnl_groups = pnl_trades.groupby('Sentiment Classification')
    
    for regime in regime_order:
        if regime not in groups.groups:
            continue
        
        df_regime = groups.get_group(regime)
        df_pnl_regime = pnl_groups.get_group(regime) if regime in pnl_groups.groups else pd.DataFrame()
        
        # General stats
        total_trades = len(df_regime)
        total_volume_usd = df_regime['Size USD'].sum()
        avg_trade_size_usd = df_regime['Size USD'].mean()
        total_fees = df_regime['Fee'].sum()
        
        # PnL stats
        total_pnl = df_regime['Closed PnL'].sum()
        mean_pnl = df_regime['Closed PnL'].mean()
        median_pnl = df_regime['Closed PnL'].median()
        
        # Win Rate and Profit Factor (on trades that realized PnL)
        if not df_pnl_regime.empty:
            winning_trades = df_pnl_regime[df_pnl_regime['Closed PnL'] > 0.0]
            losing_trades = df_pnl_regime[df_pnl_regime['Closed PnL'] < 0.0]
            
            num_realized = len(df_pnl_regime)
            num_wins = len(winning_trades)
            win_rate = num_wins / num_realized if num_realized > 0 else 0.0
            
            gross_profit = winning_trades['Closed PnL'].sum()
            gross_loss = abs(losing_trades['Closed PnL'].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
        else:
            win_rate = 0.0
            profit_factor = 1.0
            
        regime_stats.append({
            'Regime': regime,
            'Total Trades': int(total_trades),
            'Total Volume (USD)': float(total_volume_usd),
            'Average Trade Size (USD)': float(avg_trade_size_usd),
            'Total PnL': float(total_pnl),
            'Mean PnL': float(mean_pnl),
            'Median PnL': float(median_pnl),
            'Win Rate (%)': float(win_rate * 100),
            'Profit Factor': float(profit_factor),
            'Total Fees': float(total_fees)
        })
        
    analysis_results['regime_stats'] = regime_stats
    
    # 2. HERDING BEHAVIOR ANALYSIS (LONG VS SHORT BETS)
    print("Running Herding Behavior Analysis...")
    # Position openings represent active directional bets
    open_positions = df[df['Direction'].isin(['Open Long', 'Open Short'])].copy()
    
    herding_stats = []
    open_groups = open_positions.groupby('Sentiment Classification')
    for regime in regime_order:
        if regime not in open_groups.groups:
            continue
        df_open_regime = open_groups.get_group(regime)
        open_long_count = len(df_open_regime[df_open_regime['Direction'] == 'Open Long'])
        open_short_count = len(df_open_regime[df_open_regime['Direction'] == 'Open Short'])
        total_openings = open_long_count + open_short_count
        long_ratio = open_long_count / total_openings if total_openings > 0 else 0.5
        
        herding_stats.append({
            'Regime': regime,
            'Open Longs': int(open_long_count),
            'Open Shorts': int(open_shorts_count := open_short_count),
            'Total Openings': int(total_openings),
            'Long Ratio': float(long_ratio)
        })
        
    analysis_results['herding_stats'] = herding_stats
    
    # Chi-Square Test for herding independence
    # Create contingency table
    contingency_table = []
    valid_regimes = []
    for stat in herding_stats:
        contingency_table.append([stat['Open Longs'], stat['Open Shorts']])
        valid_regimes.append(stat['Regime'])
        
    contingency_matrix = np.array(contingency_table)
    chi2, p_val_chi2, dof, expected = stats.chi2_contingency(contingency_matrix)
    
    analysis_results['chi_square_test'] = {
        'chi2_stat': float(chi2),
        'p_value': float(p_val_chi2),
        'degrees_of_freedom': int(dof),
        'significant_0_05': bool(p_val_chi2 < 0.05)
    }
    
    # 3. STATISTICAL TESTS ON PNL
    print("Running Statistical Tests on PnL...")
    # Kruskal-Wallis H-test on PnL distributions across regimes
    pnl_groups_list = []
    for regime in regime_order:
        regime_pnl = df[df['Sentiment Classification'] == regime]['Closed PnL'].values
        if len(regime_pnl) > 0:
            pnl_groups_list.append(regime_pnl)
            
    kw_stat, p_val_kw = stats.kruskal(*pnl_groups_list)
    
    # Pearson and Spearman correlations
    pearson_corr, pearson_p = stats.pearsonr(df['Sentiment Value'], df['Closed PnL'])
    spearman_corr, spearman_p = stats.spearmanr(df['Sentiment Value'], df['Closed PnL'])
    
    analysis_results['statistical_tests'] = {
        'kruskal_wallis': {
            'statistic': float(kw_stat),
            'p_value': float(p_val_kw),
            'significant_0_05': bool(p_val_kw < 0.05)
        },
        'correlations': {
            'pearson': {
                'correlation': float(pearson_corr),
                'p_value': float(pearson_p)
            },
            'spearman': {
                'correlation': float(spearman_corr),
                'p_value': float(spearman_p)
            }
        }
    }
    
    # 4. TRADER SEGMENTATION (K-MEANS CLUSTERING)
    print("Running Trader Segmentation...")
    # Calculate account-level metrics
    trader_metrics = df.groupby('Account').agg(
        total_volume=('Size USD', 'sum'),
        trade_count=('Size USD', 'count'),
        total_pnl=('Closed PnL', 'sum'),
        mean_pnl=('Closed PnL', 'mean'),
        average_size=('Size USD', 'mean')
    ).reset_index()
    
    # Calculate Win Rate for each account (on trades with realized PnL)
    trader_win_rates = {}
    for account, grp in df.groupby('Account'):
        realized_grp = grp[grp['Closed PnL'] != 0.0]
        if not realized_grp.empty:
            wins = len(realized_grp[realized_grp['Closed PnL'] > 0.0])
            trader_win_rates[account] = wins / len(realized_grp)
        else:
            trader_win_rates[account] = 0.0
            
    trader_metrics['win_rate'] = trader_metrics['Account'].map(trader_win_rates)
    
    # Use features: total_volume, trade_count, average_size for clustering
    # Log transform to handle skewness
    clustering_features = trader_metrics[['total_volume', 'trade_count', 'average_size']].copy()
    for col in clustering_features.columns:
        clustering_features[col] = np.log1p(clustering_features[col])
        
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(clustering_features)
    
    # We choose K=3 for standard trader segments (Whales, Active/Retail, Casual)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    trader_metrics['cluster'] = kmeans.fit_predict(scaled_features)
    
    # Identify segment characteristics to assign meaningful names
    # Whale segment should have the highest mean total_volume
    # Casual segment should have the lowest mean trade_count or volume
    cluster_means = trader_metrics.groupby('cluster')[['total_volume', 'trade_count', 'average_size']].mean()
    sorted_clusters_by_volume = cluster_means.sort_values(by='total_volume').index.tolist()
    
    # Map cluster integers to labels
    cluster_name_map = {
        sorted_clusters_by_volume[0]: 'Casual Trader',
        sorted_clusters_by_volume[1]: 'Active Retail Trader',
        sorted_clusters_by_volume[2]: 'Whale / Institutional Trader'
    }
    
    trader_metrics['Segment'] = trader_metrics['cluster'].map(cluster_name_map)
    
    # Analyze segment behavior by sentiment
    df_with_segment = pd.merge(df, trader_metrics[['Account', 'Segment']], on='Account', how='left')
    
    segment_sentiment_performance = []
    seg_sentiment_groups = df_with_segment.groupby(['Segment', 'Sentiment Classification'])
    seg_pnl_groups = df_with_segment[df_with_segment['Closed PnL'] != 0.0].groupby(['Segment', 'Sentiment Classification'])
    
    for (segment, sentiment), grp in seg_sentiment_groups:
        pnl_grp = seg_pnl_groups.get_group((segment, sentiment)) if (segment, sentiment) in seg_pnl_groups.groups else pd.DataFrame()
        
        total_pnl = grp['Closed PnL'].sum()
        total_volume = grp['Size USD'].sum()
        
        if not pnl_grp.empty:
            wins = len(pnl_grp[pnl_grp['Closed PnL'] > 0.0])
            win_rate = wins / len(pnl_grp)
        else:
            win_rate = 0.0
            
        segment_sentiment_performance.append({
            'Segment': segment,
            'Sentiment': sentiment,
            'Total PnL': float(total_pnl),
            'Volume Traded (USD)': float(total_volume),
            'Win Rate (%)': float(win_rate * 100),
            'Trade Count': int(len(grp))
        })
        
    analysis_results['segment_sentiment'] = segment_sentiment_performance
    
    # Save trader metrics and segments
    trader_metrics_path = os.path.join(task_dir, 'output', 'trader_segments.csv')
    trader_metrics.to_csv(trader_metrics_path, index=False)
    print(f"Trader metrics and segments saved to {trader_metrics_path}")
    
    # Save the analysis summary JSON
    summary_path = os.path.join(task_dir, 'output', 'analysis_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(analysis_results, f, indent=4)
    print(f"Analysis summary JSON saved to {summary_path}")
    
    return analysis_results

if __name__ == '__main__':
    run_analysis()
