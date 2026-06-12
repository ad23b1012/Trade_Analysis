# /// script
# dependencies = [
#   "pandas",
#   "numpy",
#   "scipy",
#   "scikit-learn",
# ]
# ///
"""
analysis.py — Quantitative Analysis & Statistical Testing
==========================================================
Performs:
  1. Regime-level performance metrics (PnL, Win Rate, Profit Factor)
  2. Herding / Contrarian behaviour analysis (Long vs Short openings)
  3. Statistical hypothesis tests (Kruskal-Wallis, Chi-Square, Correlation)
  4. K-Means trader segmentation (Whale / Active Retail / Casual)
  5. Cross-segment × sentiment performance profiling

Outputs JSON summary and trader-segments CSV to ``output/``.
"""

import pandas as pd
import numpy as np
import os
import json
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Canonical ordering used throughout the project
REGIME_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']


def run_analysis(task_dir=None):
    """
    Run the full quantitative analysis pipeline on the preprocessed dataset.

    Parameters
    ----------
    task_dir : str, optional
        Root project directory. Defaults to one level above ``src/``.

    Returns
    -------
    dict
        Nested dictionary of all analysis results (also persisted as JSON).
    """
    if task_dir is None:
        task_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    cleaned_path = os.path.join(task_dir, 'output', 'cleaned_merged_data.csv')
    if not os.path.exists(cleaned_path):
        raise FileNotFoundError(
            f"Cleaned merged data not found at {cleaned_path}. "
            "Please run preprocess.py first."
        )

    print("Loading preprocessed dataset...")
    df = pd.read_csv(cleaned_path)

    analysis_results = {}

    # ═══════════════════════════════════════════════════════════════════
    # 1. REGIME-LEVEL PERFORMANCE
    # ═══════════════════════════════════════════════════════════════════
    print("Running Regime-level Performance Analysis...")
    pnl_trades = df[df['Closed PnL'] != 0.0].copy()

    regime_stats = []
    groups = df.groupby('Sentiment Classification')
    pnl_groups = pnl_trades.groupby('Sentiment Classification')

    for regime in REGIME_ORDER:
        if regime not in groups.groups:
            continue

        df_regime = groups.get_group(regime)
        df_pnl_regime = (
            pnl_groups.get_group(regime)
            if regime in pnl_groups.groups
            else pd.DataFrame()
        )

        total_trades = len(df_regime)
        total_volume_usd = df_regime['Size USD'].sum()
        avg_trade_size_usd = df_regime['Size USD'].mean()
        total_fees = df_regime['Fee'].sum()
        total_pnl = df_regime['Closed PnL'].sum()
        mean_pnl = df_regime['Closed PnL'].mean()
        median_pnl = df_regime['Closed PnL'].median()

        if not df_pnl_regime.empty:
            winning = df_pnl_regime[df_pnl_regime['Closed PnL'] > 0.0]
            losing = df_pnl_regime[df_pnl_regime['Closed PnL'] < 0.0]
            win_rate = len(winning) / len(df_pnl_regime)
            gross_profit = winning['Closed PnL'].sum()
            gross_loss = abs(losing['Closed PnL'].sum())
            profit_factor = (
                gross_profit / gross_loss if gross_loss > 0
                else float('inf') if gross_profit > 0
                else 1.0
            )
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
            'Total Fees': float(total_fees),
        })

    analysis_results['regime_stats'] = regime_stats

    # ═══════════════════════════════════════════════════════════════════
    # 2. HERDING / CONTRARIAN BEHAVIOUR
    # ═══════════════════════════════════════════════════════════════════
    print("Running Herding Behavior Analysis...")
    open_positions = df[df['Direction'].isin(['Open Long', 'Open Short'])].copy()

    herding_stats = []
    open_groups = open_positions.groupby('Sentiment Classification')
    for regime in REGIME_ORDER:
        if regime not in open_groups.groups:
            continue
        grp = open_groups.get_group(regime)
        open_long_count = int((grp['Direction'] == 'Open Long').sum())
        open_short_count = int((grp['Direction'] == 'Open Short').sum())
        total_openings = open_long_count + open_short_count
        long_ratio = open_long_count / total_openings if total_openings > 0 else 0.5

        herding_stats.append({
            'Regime': regime,
            'Open Longs': open_long_count,
            'Open Shorts': open_short_count,
            'Total Openings': total_openings,
            'Long Ratio': float(long_ratio),
        })

    analysis_results['herding_stats'] = herding_stats

    # Chi-Square contingency test
    contingency_matrix = np.array(
        [[s['Open Longs'], s['Open Shorts']] for s in herding_stats]
    )
    chi2, p_val_chi2, dof, _ = stats.chi2_contingency(contingency_matrix)

    analysis_results['chi_square_test'] = {
        'chi2_stat': float(chi2),
        'p_value': float(p_val_chi2),
        'degrees_of_freedom': int(dof),
        'significant_0_05': bool(p_val_chi2 < 0.05),
    }

    # ═══════════════════════════════════════════════════════════════════
    # 3. STATISTICAL TESTS ON PNL
    # ═══════════════════════════════════════════════════════════════════
    print("Running Statistical Tests on PnL...")
    pnl_groups_list = [
        df.loc[df['Sentiment Classification'] == r, 'Closed PnL'].values
        for r in REGIME_ORDER
        if r in df['Sentiment Classification'].values
    ]
    kw_stat, p_val_kw = stats.kruskal(*pnl_groups_list)

    pearson_corr, pearson_p = stats.pearsonr(df['Sentiment Value'], df['Closed PnL'])
    spearman_corr, spearman_p = stats.spearmanr(df['Sentiment Value'], df['Closed PnL'])

    analysis_results['statistical_tests'] = {
        'kruskal_wallis': {
            'statistic': float(kw_stat),
            'p_value': float(p_val_kw),
            'significant_0_05': bool(p_val_kw < 0.05),
        },
        'correlations': {
            'pearson': {
                'correlation': float(pearson_corr),
                'p_value': float(pearson_p),
            },
            'spearman': {
                'correlation': float(spearman_corr),
                'p_value': float(spearman_p),
            },
        },
    }

    # ═══════════════════════════════════════════════════════════════════
    # 4. TRADER SEGMENTATION (K-MEANS)
    # ═══════════════════════════════════════════════════════════════════
    print("Running Trader Segmentation...")
    trader_metrics = df.groupby('Account').agg(
        total_volume=('Size USD', 'sum'),
        trade_count=('Size USD', 'count'),
        total_pnl=('Closed PnL', 'sum'),
        mean_pnl=('Closed PnL', 'mean'),
        average_size=('Size USD', 'mean'),
    ).reset_index()

    # Per-account win rate (on realised-PnL trades only)
    trader_win_rates = {}
    for account, grp in df.groupby('Account'):
        realised = grp[grp['Closed PnL'] != 0.0]
        if not realised.empty:
            trader_win_rates[account] = (realised['Closed PnL'] > 0).mean()
        else:
            trader_win_rates[account] = 0.0
    trader_metrics['win_rate'] = trader_metrics['Account'].map(trader_win_rates)

    # Log-transform + scale → K-Means (k=3)
    feat_cols = ['total_volume', 'trade_count', 'average_size']
    clustering_features = np.log1p(trader_metrics[feat_cols])
    scaled = StandardScaler().fit_transform(clustering_features)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    trader_metrics['cluster'] = kmeans.fit_predict(scaled)

    # Label clusters by ascending mean volume
    cluster_vol_rank = (
        trader_metrics.groupby('cluster')['total_volume']
        .mean()
        .sort_values()
        .index.tolist()
    )
    cluster_name_map = {
        cluster_vol_rank[0]: 'Casual Trader',
        cluster_vol_rank[1]: 'Active Retail Trader',
        cluster_vol_rank[2]: 'Whale / Institutional Trader',
    }
    trader_metrics['Segment'] = trader_metrics['cluster'].map(cluster_name_map)

    # ── Segment × Sentiment cross-tabulation ─────────────────────────
    df_with_seg = pd.merge(
        df, trader_metrics[['Account', 'Segment']], on='Account', how='left'
    )

    segment_sentiment_performance = []
    for (seg, sent), grp in df_with_seg.groupby(['Segment', 'Sentiment Classification']):
        realised = grp[grp['Closed PnL'] != 0.0]
        win_rate = (realised['Closed PnL'] > 0).mean() if not realised.empty else 0.0

        segment_sentiment_performance.append({
            'Segment': seg,
            'Sentiment': sent,
            'Total PnL': float(grp['Closed PnL'].sum()),
            'Volume Traded (USD)': float(grp['Size USD'].sum()),
            'Win Rate (%)': float(win_rate * 100),
            'Trade Count': int(len(grp)),
        })

    analysis_results['segment_sentiment'] = segment_sentiment_performance

    # ── Persist artefacts ────────────────────────────────────────────
    output_dir = os.path.join(task_dir, 'output')
    trader_metrics.to_csv(os.path.join(output_dir, 'trader_segments.csv'), index=False)
    print(f"Trader segments saved to {output_dir}/trader_segments.csv")

    summary_path = os.path.join(output_dir, 'analysis_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(analysis_results, f, indent=4)
    print(f"Analysis summary saved to {summary_path}")

    return analysis_results


if __name__ == '__main__':
    run_analysis()
