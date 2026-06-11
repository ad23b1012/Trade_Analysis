# /// script
# dependencies = [
#   "pandas",
#   "numpy",
#   "matplotlib",
#   "seaborn",
# ]
# ///
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

def set_premium_style():
    # Set styling for dark-mode modern dashboard feel
    plt.style.use('dark_background')
    
    # Custom color palette
    # Background: #0f172a (Slate 900)
    # Card/Axes: #1e293b (Slate 800)
    # Accents: #10b981 (Emerald), #3b82f6 (Blue), #f43f5e (Rose), #f59e0b (Amber), #a855f7 (Purple)
    
    plt.rcParams['figure.facecolor'] = '#0f172a'
    plt.rcParams['axes.facecolor'] = '#1e293b'
    plt.rcParams['savefig.facecolor'] = '#0f172a'
    plt.rcParams['grid.color'] = '#334155'
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['grid.alpha'] = 0.5
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.edgecolor'] = '#475569'
    plt.rcParams['axes.labelcolor'] = '#cbd5e1'
    plt.rcParams['xtick.color'] = '#94a3b8'
    plt.rcParams['ytick.color'] = '#94a3b8'
    plt.rcParams['text.color'] = '#f8fafc'
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['legend.facecolor'] = '#1e293b'
    plt.rcParams['legend.edgecolor'] = '#475569'

def generate_plots(task_dir='/Users/abhi/Desktop/Task'):
    cleaned_path = os.path.join(task_dir, 'output', 'cleaned_merged_data.csv')
    segments_path = os.path.join(task_dir, 'output', 'trader_segments.csv')
    summary_path = os.path.join(task_dir, 'output', 'analysis_summary.json')
    
    if not (os.path.exists(cleaned_path) and os.path.exists(segments_path) and os.path.exists(summary_path)):
        raise FileNotFoundError("Analysis outputs not found. Please run preprocess.py and analysis.py first.")
        
    print("Loading datasets for plotting...")
    df = pd.read_csv(cleaned_path)
    df_seg = pd.read_csv(segments_path)
    with open(summary_path, 'r') as f:
        summary = json.load(f)
        
    set_premium_style()
    images_dir = os.path.join(task_dir, 'output', 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    regime_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    regime_colors = {
        'Extreme Fear': '#f43f5e', # Rose red
        'Fear': '#fb7185',         # Light rose
        'Neutral': '#94a3b8',      # Slate gray
        'Greed': '#60a5fa',        # Light blue
        'Extreme Greed': '#3b82f6' # Deep blue
    }
    
    # -------------------------------------------------------------
    # PLOT 1: Regime Performance (Total PnL and Win Rate)
    # -------------------------------------------------------------
    print("Generating Plot 1: Regime Performance...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    r_stats = pd.DataFrame(summary['regime_stats'])
    # Reorder
    r_stats['Regime'] = pd.Categorical(r_stats['Regime'], categories=regime_order, ordered=True)
    r_stats = r_stats.sort_values('Regime')
    
    # Left plot: Total PnL
    colors = [regime_colors[r] for r in r_stats['Regime']]
    bars1 = ax1.bar(r_stats['Regime'], r_stats['Total PnL'] / 1e6, color=colors, edgecolor='#475569', width=0.6)
    ax1.set_ylabel('Total realized PnL ($ Millions)', color='#cbd5e1')
    ax1.set_title('Realized PnL Across Market Regimes')
    ax1.grid(True, axis='y')
    
    # Add values on top of bars
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'${height:.2f}M',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),  # 5 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color='#e2e8f0')
                    
    # Right plot: Win Rate
    bars2 = ax2.bar(r_stats['Regime'], r_stats['Win Rate (%)'], color=colors, edgecolor='#475569', width=0.6)
    ax2.set_ylabel('Win Rate (%)', color='#cbd5e1')
    ax2.set_ylim(50, 100) # Win rates are high, zoom in to show difference
    ax2.set_title('Trader Win Rate by Market Regime')
    ax2.grid(True, axis='y')
    
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color='#e2e8f0')
                    
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'regime_performance.svg'), format='svg', bbox_inches='tight')
    plt.close()
    
    # -------------------------------------------------------------
    # PLOT 2: Herding Behavior (Contrarian Long/Short Ratios)
    # -------------------------------------------------------------
    print("Generating Plot 2: Herding Behavior...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    h_stats = pd.DataFrame(summary['herding_stats'])
    h_stats['Regime'] = pd.Categorical(h_stats['Regime'], categories=regime_order, ordered=True)
    h_stats = h_stats.sort_values('Regime')
    
    # Convert to percentages
    long_pcts = h_stats['Long Ratio'] * 100
    short_pcts = (1 - h_stats['Long Ratio']) * 100
    
    bar_width = 0.5
    indices = np.arange(len(regime_order))
    
    # Stacked bars
    # Long: Emerald Green, Short: Rose Red
    b_long = ax.bar(indices, long_pcts, bar_width, label='Open Long positions', color='#10b981', edgecolor='#475569')
    b_short = ax.bar(indices, short_pcts, bar_width, bottom=long_pcts, label='Open Short positions', color='#f43f5e', edgecolor='#475569')
    
    ax.set_xticks(indices)
    ax.set_xticklabels(regime_order)
    ax.set_ylabel('Proportion of Opened Positions (%)')
    ax.set_title('Contrarian vs. Herding Directional Bets')
    ax.set_ylim(0, 115) # Add room for legend
    ax.grid(True, axis='y')
    ax.legend(loc='upper right', ncol=2)
    
    # Annotate bars with percentages
    for i, bar in enumerate(b_long):
        l_val = long_pcts.iloc[i]
        s_val = short_pcts.iloc[i]
        # Label for Long
        ax.annotate(f'{l_val:.1f}% Long',
                    xy=(bar.get_x() + bar.get_width() / 2, l_val / 2),
                    ha='center', va='center', color='#0f172a', fontweight='bold', fontsize=10)
        # Label for Short
        ax.annotate(f'{s_val:.1f}% Short',
                    xy=(bar.get_x() + bar.get_width() / 2, l_val + s_val / 2),
                    ha='center', va='center', color='#0f172a', fontweight='bold', fontsize=10)
                    
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'herding_behavior.svg'), format='svg', bbox_inches='tight')
    plt.close()
    
    # -------------------------------------------------------------
    # PLOT 3: Trader Segments Profile (K-Means Visual)
    # -------------------------------------------------------------
    print("Generating Plot 3: Trader Segments...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    segment_colors = {
        'Casual Trader': '#fb7185',                  # Pink/Rose
        'Active Retail Trader': '#60a5fa',           # Light blue
        'Whale / Institutional Trader': '#a855f7'    # Purple
    }
    
    # Scatter plot on log scales
    for segment, color in segment_colors.items():
        sub = df_seg[df_seg['Segment'] == segment]
        ax.scatter(sub['trade_count'], sub['total_volume'], 
                   s=sub['average_size'] / 100 + 50, # Marker size scales with average trade size
                   color=color, label=segment, alpha=0.8, edgecolors='#f8fafc', linewidths=0.8)
                   
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Number of Trades (Log Scale)')
    ax.set_ylabel('Total Volume in USD (Log Scale)')
    ax.set_title('Trader Segmentation Profiles (K-Means Clustering)')
    ax.grid(True, which='both', linestyle='--', alpha=0.3)
    ax.legend(loc='lower right')
    
    # Annotate some notable traders
    # E.g. highest PnL or volume
    top_vol_trader = df_seg.loc[df_seg['total_volume'].idxmax()]
    ax.annotate('Top Whale', 
                xy=(top_vol_trader['trade_count'], top_vol_trader['total_volume']),
                xytext=(15, -15), textcoords='offset points',
                arrowprops=dict(arrowstyle="->", color='#f8fafc'),
                color='#cbd5e1', fontsize=9)
                
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'trader_segments.svg'), format='svg', bbox_inches='tight')
    plt.close()
    
    # -------------------------------------------------------------
    # PLOT 4: Segment Performance by Sentiment
    # -------------------------------------------------------------
    print("Generating Plot 4: Segment Performance by Sentiment...")
    fig, ax = plt.subplots(figsize=(12, 6))
    
    seg_perf = pd.DataFrame(summary['segment_sentiment'])
    seg_perf['Sentiment'] = pd.Categorical(seg_perf['Sentiment'], categories=regime_order, ordered=True)
    seg_perf = seg_perf.sort_values(['Segment', 'Sentiment'])
    
    # Bar width and groups
    segments = list(segment_colors.keys())
    n_segs = len(segments)
    indices = np.arange(len(regime_order))
    width = 0.25
    
    for idx, (segment, color) in enumerate(segment_colors.items()):
        sub = seg_perf[seg_perf['Segment'] == segment]
        # Align segments side-by-side
        ax.bar(indices + (idx - 1) * width, sub['Total PnL'] / 1e6, width,
               label=segment, color=color, edgecolor='#475569')
               
    ax.set_xticks(indices)
    ax.set_xticklabels(regime_order)
    ax.set_ylabel('Realized PnL ($ Millions)')
    ax.set_title('PnL Performance by Trader Segment and Sentiment')
    ax.grid(True, axis='y')
    ax.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'segment_sentiment_performance.svg'), format='svg', bbox_inches='tight')
    plt.close()
    
    print("All plots generated successfully in SVG format!")

if __name__ == '__main__':
    generate_plots()
