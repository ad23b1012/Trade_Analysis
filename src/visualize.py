# /// script
# dependencies = [
#   "pandas",
#   "numpy",
#   "matplotlib",
# ]
# ///
"""
visualize.py — Publication-Quality Chart Generation
====================================================
Produces four dark-themed SVG charts for the HTML dashboard:
  1. Regime Performance (Total PnL + Win Rate side-by-side bars)
  2. Herding Behavior (Stacked Long/Short proportions)
  3. Trader Segments (Log-scale scatter by K-Means cluster)
  4. Segment × Sentiment PnL (Grouped bar chart)

Charts use a custom Slate-900 dark palette matching the dashboard theme.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')          # non-interactive backend for server / CI
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import json

# ── Regime ordering & palette (shared across modules) ────────────────
REGIME_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
REGIME_COLORS = {
    'Extreme Fear': '#f43f5e',
    'Fear':         '#fb7185',
    'Neutral':      '#94a3b8',
    'Greed':        '#60a5fa',
    'Extreme Greed':'#3b82f6',
}
SEGMENT_COLORS = {
    'Casual Trader':                  '#fb7185',
    'Active Retail Trader':           '#60a5fa',
    'Whale / Institutional Trader':   '#a855f7',
}


def _set_premium_style():
    """Apply a dark-mode matplotlib style matching the dashboard theme."""
    plt.style.use('dark_background')
    updates = {
        'figure.facecolor':  '#0f172a',
        'axes.facecolor':    '#1e293b',
        'savefig.facecolor': '#0f172a',
        'grid.color':        '#334155',
        'grid.linestyle':    '--',
        'grid.alpha':        0.5,
        'font.size':         11,
        'axes.edgecolor':    '#475569',
        'axes.labelcolor':   '#cbd5e1',
        'xtick.color':       '#94a3b8',
        'ytick.color':       '#94a3b8',
        'text.color':        '#f8fafc',
        'axes.titlesize':    14,
        'axes.labelsize':    12,
        'legend.facecolor':  '#1e293b',
        'legend.edgecolor':  '#475569',
    }
    plt.rcParams.update(updates)


def generate_plots(task_dir=None):
    """
    Generate all four SVG charts and save them to ``output/images/``.

    Parameters
    ----------
    task_dir : str, optional
        Root project directory. Defaults to one level above ``src/``.
    """
    if task_dir is None:
        task_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    cleaned_path = os.path.join(task_dir, 'output', 'cleaned_merged_data.csv')
    segments_path = os.path.join(task_dir, 'output', 'trader_segments.csv')
    summary_path  = os.path.join(task_dir, 'output', 'analysis_summary.json')

    for p in (cleaned_path, segments_path, summary_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required file not found: {p}. Run preprocess.py and analysis.py first."
            )

    print("Loading datasets for plotting...")
    df     = pd.read_csv(cleaned_path)
    df_seg = pd.read_csv(segments_path)
    with open(summary_path) as f:
        summary = json.load(f)

    _set_premium_style()
    images_dir = os.path.join(task_dir, 'output', 'images')
    os.makedirs(images_dir, exist_ok=True)

    # ─── PLOT 1: Regime Performance (PnL + Win Rate) ─────────────────
    print("Generating Plot 1: Regime Performance...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    r_stats = pd.DataFrame(summary['regime_stats'])
    r_stats['Regime'] = pd.Categorical(r_stats['Regime'], categories=REGIME_ORDER, ordered=True)
    r_stats = r_stats.sort_values('Regime')
    colors = [REGIME_COLORS[r] for r in r_stats['Regime']]

    bars1 = ax1.bar(r_stats['Regime'], r_stats['Total PnL'] / 1e6,
                    color=colors, edgecolor='#475569', width=0.6)
    ax1.set_ylabel('Total Realized PnL ($ Millions)', color='#cbd5e1')
    ax1.set_title('Realized PnL Across Market Regimes')
    ax1.grid(True, axis='y')
    ax1.tick_params(axis='x', rotation=15)
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f'${h:.2f}M',
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 5), textcoords='offset points',
                     ha='center', va='bottom', fontsize=10, color='#e2e8f0')

    bars2 = ax2.bar(r_stats['Regime'], r_stats['Win Rate (%)'],
                    color=colors, edgecolor='#475569', width=0.6)
    ax2.set_ylabel('Win Rate (%)', color='#cbd5e1')
    ax2.set_ylim(50, 100)
    ax2.set_title('Trader Win Rate by Market Regime')
    ax2.grid(True, axis='y')
    ax2.tick_params(axis='x', rotation=15)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f'{h:.1f}%',
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 5), textcoords='offset points',
                     ha='center', va='bottom', fontsize=10, color='#e2e8f0')

    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'regime_performance.svg'),
                format='svg', bbox_inches='tight')
    plt.close()

    # ─── PLOT 2: Herding Behavior (Stacked Long / Short) ─────────────
    print("Generating Plot 2: Herding Behavior...")
    fig, ax = plt.subplots(figsize=(10, 6))

    h_stats = pd.DataFrame(summary['herding_stats'])
    h_stats['Regime'] = pd.Categorical(h_stats['Regime'], categories=REGIME_ORDER, ordered=True)
    h_stats = h_stats.sort_values('Regime')

    long_pcts  = h_stats['Long Ratio'].values * 100
    short_pcts = (1 - h_stats['Long Ratio'].values) * 100
    indices = np.arange(len(REGIME_ORDER))
    bar_w = 0.5

    ax.bar(indices, long_pcts,  bar_w, label='Open Long positions',
           color='#10b981', edgecolor='#475569')
    ax.bar(indices, short_pcts, bar_w, bottom=long_pcts,
           label='Open Short positions', color='#f43f5e', edgecolor='#475569')

    ax.set_xticks(indices)
    ax.set_xticklabels(REGIME_ORDER, rotation=15)
    ax.set_ylabel('Proportion of Opened Positions (%)')
    ax.set_title('Contrarian vs. Herding Directional Bets')
    ax.set_ylim(0, 115)
    ax.grid(True, axis='y')
    ax.legend(loc='upper right', ncol=2)

    for i in range(len(indices)):
        ax.annotate(f'{long_pcts[i]:.1f}% Long',
                    xy=(indices[i], long_pcts[i] / 2),
                    ha='center', va='center',
                    color='#0f172a', fontweight='bold', fontsize=10)
        ax.annotate(f'{short_pcts[i]:.1f}% Short',
                    xy=(indices[i], long_pcts[i] + short_pcts[i] / 2),
                    ha='center', va='center',
                    color='#0f172a', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'herding_behavior.svg'),
                format='svg', bbox_inches='tight')
    plt.close()

    # ─── PLOT 3: Trader Segments (K-Means scatter) ───────────────────
    print("Generating Plot 3: Trader Segments...")
    fig, ax = plt.subplots(figsize=(10, 6))

    for segment, color in SEGMENT_COLORS.items():
        sub = df_seg[df_seg['Segment'] == segment]
        ax.scatter(sub['trade_count'], sub['total_volume'],
                   s=sub['average_size'] / 100 + 50,
                   color=color, label=segment, alpha=0.8,
                   edgecolors='#f8fafc', linewidths=0.8)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.0f}M' if x >= 1e6 else f'${x/1e3:.0f}k'))
    ax.set_xlabel('Number of Trades (Log Scale)')
    ax.set_ylabel('Total Volume in USD (Log Scale)')
    ax.set_title('Trader Segmentation Profiles (K-Means Clustering)')
    ax.grid(True, which='both', linestyle='--', alpha=0.3)
    ax.legend(loc='lower right')

    top_vol = df_seg.loc[df_seg['total_volume'].idxmax()]
    ax.annotate('Top Whale',
                xy=(top_vol['trade_count'], top_vol['total_volume']),
                xytext=(15, -15), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='#f8fafc'),
                color='#cbd5e1', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'trader_segments.svg'),
                format='svg', bbox_inches='tight')
    plt.close()

    # ─── PLOT 4: Segment × Sentiment PnL ─────────────────────────────
    print("Generating Plot 4: Segment Performance by Sentiment...")
    fig, ax = plt.subplots(figsize=(12, 6))

    seg_perf = pd.DataFrame(summary['segment_sentiment'])
    seg_perf['Sentiment'] = pd.Categorical(seg_perf['Sentiment'],
                                           categories=REGIME_ORDER, ordered=True)
    seg_perf = seg_perf.sort_values(['Segment', 'Sentiment'])

    indices = np.arange(len(REGIME_ORDER))
    width = 0.25

    for idx, (segment, color) in enumerate(SEGMENT_COLORS.items()):
        sub = seg_perf[seg_perf['Segment'] == segment]
        ax.bar(indices + (idx - 1) * width, sub['Total PnL'] / 1e6, width,
               label=segment, color=color, edgecolor='#475569')

    ax.set_xticks(indices)
    ax.set_xticklabels(REGIME_ORDER, rotation=15)
    ax.set_ylabel('Realized PnL ($ Millions)')
    ax.set_title('PnL Performance by Trader Segment and Sentiment')
    ax.grid(True, axis='y')
    ax.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'segment_sentiment_performance.svg'),
                format='svg', bbox_inches='tight')
    plt.close()

    print("All plots generated successfully in SVG format!")


if __name__ == '__main__':
    generate_plots()
