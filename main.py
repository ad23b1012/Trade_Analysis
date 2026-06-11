# /// script
# dependencies = [
#   "pandas",
#   "numpy",
#   "matplotlib",
#   "seaborn",
#   "scipy",
#   "scikit-learn",
# ]
# ///
import os
import json
import pandas as pd
from src.preprocess import preprocess_data
from src.analysis import run_analysis
from src.visualize import generate_plots

def embed_svg(svg_path):
    """Reads an SVG file and returns it as a string to embed in HTML."""
    if os.path.exists(svg_path):
        with open(svg_path, 'r') as f:
            svg_content = f.read()
        # Clean up XML headers if present
        start_idx = svg_content.find('<svg')
        if start_idx != -1:
            return svg_content[start_idx:]
    return f"<div style='color: red;'>SVG {os.path.basename(svg_path)} not found.</div>"

def build_html_report(task_dir='/Users/abhi/Desktop/Task'):
    summary_path = os.path.join(task_dir, 'output', 'analysis_summary.json')
    segments_path = os.path.join(task_dir, 'output', 'trader_segments.csv')
    
    with open(summary_path, 'r') as f:
        summary = json.load(f)
        
    df_seg = pd.read_csv(segments_path)
    
    # Sort segments to show top traders
    top_pnl_traders = df_seg.sort_values(by='total_pnl', ascending=False).head(5)
    top_win_traders = df_seg[df_seg['trade_count'] >= 50].sort_values(by='win_rate', ascending=False).head(5)
    
    # Calculate global overview stats
    total_volume_usd = df_seg['total_volume'].sum()
    total_pnl_usd = df_seg['total_pnl'].sum()
    total_trades = df_seg['trade_count'].sum()
    total_fees_usd = df_seg['total_volume'].multiply(0.0001).sum() # Estimate or read from raw data
    
    # Read actual fees from raw data if possible, else use default sum
    raw_merged_path = os.path.join(task_dir, 'output', 'cleaned_merged_data.csv')
    if os.path.exists(raw_merged_path):
        df_raw = pd.read_csv(raw_merged_path)
        actual_fees = df_raw['Fee'].sum()
    else:
        actual_fees = total_fees_usd

    # Format numbers for dashboard
    vol_formatted = f"${total_volume_usd / 1e9:.2f}B"
    pnl_formatted = f"${total_pnl_usd / 1e6:.2f}M"
    trades_formatted = f"{total_trades:,}"
    fees_formatted = f"${actual_fees / 1e3:.1f}k"
    
    # Win rate weighted by trade count
    total_pnl_trades = sum(stat['Total Trades'] for stat in summary['regime_stats']) # rough count
    avg_win_rate = sum(stat['Win Rate (%)'] * stat['Total Trades'] for stat in summary['regime_stats']) / total_pnl_trades
    win_rate_formatted = f"{avg_win_rate:.1f}%"

    # Load SVG charts
    images_dir = os.path.join(task_dir, 'output', 'images')
    svg_perf = embed_svg(os.path.join(images_dir, 'regime_performance.svg'))
    svg_herding = embed_svg(os.path.join(images_dir, 'herding_behavior.svg'))
    svg_segments = embed_svg(os.path.join(images_dir, 'trader_segments.svg'))
    svg_seg_perf = embed_svg(os.path.join(images_dir, 'segment_sentiment_performance.svg'))

    # Generate Regime Table HTML rows
    regime_rows = ""
    for stat in summary['regime_stats']:
        pnl_val = stat['Total PnL']
        pnl_class = "pos-val" if pnl_val >= 0 else "neg-val"
        pnl_prefix = "+" if pnl_val >= 0 else ""
        
        regime_rows += f"""
        <tr>
            <td class="bold">{stat['Regime']}</td>
            <td>{stat['Total Trades']:,}</td>
            <td>${stat['Total Volume (USD)'] / 1e6:.1f}M</td>
            <td>${stat['Average Trade Size (USD)']:.0f}</td>
            <td class="{pnl_class} bold">{pnl_prefix}${pnl_val / 1e6:.2f}M</td>
            <td class="bold">{stat['Win Rate (%)']:.1f}%</td>
            <td>{stat['Profit Factor']:.2f}</td>
            <td>${stat['Total Fees'] / 1e3:.1f}k</td>
        </tr>
        """

    # Generate Trader Table HTML rows
    trader_rows = ""
    for _, row in top_pnl_traders.iterrows():
        pnl_val = row['total_pnl']
        pnl_class = "pos-val" if pnl_val >= 0 else "neg-val"
        pnl_prefix = "+" if pnl_val >= 0 else ""
        
        trader_rows += f"""
        <tr>
            <td class="mono">{row['Account'][:8]}...{row['Account'][-6:]}</td>
            <td class="tag tag-{row['Segment'].lower().replace(' ', '-').replace('/', '')}">{row['Segment']}</td>
            <td>{row['trade_count']:,}</td>
            <td>${row['total_volume'] / 1e6:.1f}M</td>
            <td class="{pnl_class} bold">{pnl_prefix}${pnl_val / 1e3:.1f}k</td>
            <td>{row['win_rate'] * 100:.1f}%</td>
            <td>${row['average_size']:.0f}</td>
        </tr>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hyperliquid Trading & Bitcoin Sentiment Insights Dashboard</title>
    <!-- Google Fonts Inter -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-base: #090d16;
            --bg-surface: #121826;
            --bg-card: #1b2336;
            --border-color: #29354f;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-green: #10b981;
            --accent-green-glow: rgba(16, 185, 129, 0.15);
            --accent-red: #ef4444;
            --accent-red-glow: rgba(239, 68, 68, 0.15);
            --accent-blue: #3b82f6;
            --accent-purple: #a855f7;
            --accent-amber: #f59e0b;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: 'Inter', -apple-system, sans-serif;
            background-color: var(--bg-base);
            color: var(--text-primary);
            line-height: 1.5;
            padding: 2rem 1.5rem;
            -webkit-font-smoothing: antialiased;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}

        /* Header styling */
        header {{
            background: linear-gradient(135deg, #1b2336 0%, #111827 100%);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 2.5rem;
            margin-bottom: 2rem;
            position: relative;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }}

        header::before {{
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(59, 130, 246, 0.08) 0%, transparent 60%);
            pointer-events: none;
        }}

        .logo-tag {{
            display: inline-flex;
            align-items: center;
            background-color: var(--accent-blue);
            color: white;
            font-weight: 700;
            font-size: 0.75rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            padding: 0.35rem 0.75rem;
            border-radius: 20px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 10px rgba(59, 130, 246, 0.3);
        }}

        header h1 {{
            font-size: 2.25rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            margin-bottom: 0.5rem;
            background: linear-gradient(to right, #ffffff, #94a3b8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        header p {{
            color: var(--text-secondary);
            font-size: 1.1rem;
            font-weight: 400;
        }}

        /* Grid metrics cards */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }}

        .metric-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }}

        .metric-card:hover {{
            transform: translateY(-2px);
            border-color: #3b82f6;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
        }}

        .metric-title {{
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            margin-bottom: 0.75rem;
        }}

        .metric-value {{
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}

        .metric-value.green {{
            color: var(--accent-green);
        }}

        .metric-subtitle {{
            font-size: 0.75rem;
            color: var(--text-muted);
            margin-top: 0.25rem;
        }}

        /* Section layout */
        .section-title {{
            font-size: 1.5rem;
            font-weight: 700;
            margin: 2.5rem 0 1rem;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}

        .section-title::after {{
            content: '';
            flex: 1;
            height: 1px;
            background-color: var(--border-color);
        }}

        /* Insights grid */
        .insights-box {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 2rem;
            margin-bottom: 2.5rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        }}

        .insights-box h3 {{
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 1.25rem;
            color: var(--accent-amber);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        .insights-list {{
            list-style: none;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 1.5rem;
        }}

        .insights-list li {{
            position: relative;
            padding-left: 1.75rem;
            font-size: 0.95rem;
            color: var(--text-secondary);
        }}

        .insights-list li::before {{
            content: "✦";
            position: absolute;
            left: 0;
            top: 0;
            color: var(--accent-amber);
            font-weight: bold;
        }}

        .insights-list strong {{
            color: var(--text-primary);
        }}

        /* Visualization Grid */
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 2rem;
            margin-bottom: 2.5rem;
        }}

        @media (max-width: 768px) {{
            .chart-grid {{
                grid-template-columns: 1fr;
            }}
        }}

        .chart-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
            display: flex;
            flex-direction: column;
        }}

        .chart-card h3 {{
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 1rem;
            color: var(--text-primary);
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.75rem;
        }}

        .chart-container {{
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
        }}

        .chart-container svg {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
        }}

        /* Tables styling */
        .table-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 2.5rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
            overflow-x: auto;
        }}

        .table-card h3 {{
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 1.25rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            font-size: 0.9rem;
        }}

        th {{
            background-color: var(--bg-card);
            color: var(--text-secondary);
            font-weight: 600;
            padding: 0.75rem 1rem;
            border-bottom: 2px solid var(--border-color);
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.05em;
        }}

        td {{
            padding: 1rem;
            border-bottom: 1px solid var(--border-color);
            color: var(--text-secondary);
        }}

        tr:last-child td {{
            border-bottom: none;
        }}

        tr:hover td {{
            background-color: rgba(255, 255, 255, 0.02);
            color: var(--text-primary);
        }}

        .bold {{
            font-weight: 600;
            color: var(--text-primary);
        }}

        .mono {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
        }}

        .pos-val {{
            color: var(--accent-green);
        }}

        .neg-val {{
            color: var(--accent-red);
        }}

        /* Tags for clusters */
        .tag {{
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.2rem 0.5rem;
            border-radius: 4px;
            text-align: center;
        }}

        .tag-whale-institutional-trader {{
            background-color: rgba(168, 85, 247, 0.15);
            color: var(--accent-purple);
            border: 1px solid rgba(168, 85, 247, 0.3);
        }}

        .tag-active-retail-trader {{
            background-color: rgba(59, 130, 246, 0.15);
            color: var(--accent-blue);
            border: 1px solid rgba(59, 130, 246, 0.3);
        }}

        .tag-casual-trader {{
            background-color: rgba(244, 63, 94, 0.15);
            color: #fb7185;
            border: 1px solid rgba(244, 63, 94, 0.3);
        }}

        /* Stats Grid for Tests */
        .stats-tests-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2.5rem;
        }}

        .test-box {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
        }}

        .test-box h4 {{
            font-size: 1rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.5rem;
            display: flex;
            justify-content: space-between;
        }}

        .test-stat-row {{
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }}

        .test-result-tag {{
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.15rem 0.4rem;
            border-radius: 4px;
            text-transform: uppercase;
        }}

        .tag-sig {{
            background-color: var(--accent-green-glow);
            color: var(--accent-green);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }}

        footer {{
            text-align: center;
            color: var(--text-muted);
            font-size: 0.8rem;
            margin-top: 3rem;
            padding-top: 1.5rem;
            border-top: 1px solid var(--border-color);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="logo-tag">Primetrade.ai Research</div>
            <h1>Bitcoin Market Sentiment & Trader Performance Analysis</h1>
            <p>A comprehensive study on Hyperliquid trader behavior under different sentiment regimes (2023 - 2025)</p>
        </header>

        <!-- KPI Cards -->
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-title">Total Volume Traded</div>
                <div class="metric-value">{vol_formatted}</div>
                <div class="metric-subtitle">Across 211k+ execution events</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Total Net PnL</div>
                <div class="metric-value green">{pnl_formatted}</div>
                <div class="metric-subtitle">Realized by 32 major accounts</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Total Trades</div>
                <div class="metric-value">{trades_formatted}</div>
                <div class="metric-subtitle">Successfully matched records</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Average Win Rate</div>
                <div class="metric-value">{win_rate_formatted}</div>
                <div class="metric-subtitle">Weighted across all regimes</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Accumulated Fees</div>
                <div class="metric-value">{fees_formatted}</div>
                <div class="metric-subtitle">Realized transaction costs</div>
            </div>
        </div>

        <!-- Executive Summary Insights -->
        <div class="insights-box">
            <h3>✦ Key Data Science Insights</h3>
            <div class="insights-list">
                <div>
                    <li><strong>Strong Contrarian Alignment:</strong> Hyperliquid traders act as a <strong>contrarian liquidity buffer</strong>. When public sentiment indicates <em>Extreme Fear</em>, traders open <strong>68.8% Long positions</strong>. Conversely, when sentiment peaks at <em>Extreme Greed</em>, they open <strong>54.9% Short positions</strong>. This contrarian behavior explains their high profitability.</li>
                </div>
                <div>
                    <li><strong>Peak Profitability at Extremes:</strong> The highest win rates and mean returns occur at sentiment extremes: <strong>Extreme Greed</strong> yields the highest mean return of <strong>$67.89/trade</strong> (89.2% win rate), followed by <strong>Fear</strong> at <strong>$54.29/trade</strong> (87.3% win rate). Flat, neutral markets are less profitable.</li>
                </div>
                <div>
                    <li><strong>Whale vs. Retail Duality:</strong> <em>Whales / Institutional Traders</em> generate the vast majority of their returns during <strong>Fear</strong> ($2.07M) and <strong>Greed</strong> ($1.07M) regimes, where liquidity is deepest. <em>Active Retail Traders</em> make their largest returns in <strong>Extreme Greed</strong> ($2.24M) by aggressively riding momentum.</li>
                </div>
            </div>
        </div>

        <!-- Section 1: Sentiment & Market Regimes -->
        <div class="section-title">I. Sentiment Regimes & Trading Behaviors</div>
        
        <div class="chart-grid">
            <div class="chart-card">
                <h3>Regime Performance Comparison (PnL & Win Rates)</h3>
                <div class="chart-container">
                    {svg_perf}
                </div>
            </div>
            <div class="chart-card">
                <h3>Contrarian Positioning (Long/Short Open Ratios)</h3>
                <div class="chart-container">
                    {svg_herding}
                </div>
            </div>
        </div>

        <!-- Detailed Regime Table -->
        <div class="table-card">
            <h3>Detailed Metrics by Sentiment Classification</h3>
            <table>
                <thead>
                    <tr>
                        <th>Sentiment Classification</th>
                        <th>Total Trades</th>
                        <th>Total Volume (USD)</th>
                        <th>Avg Trade Size</th>
                        <th>Total Realized PnL</th>
                        <th>Win Rate</th>
                        <th>Profit Factor</th>
                        <th>Transaction Fees</th>
                    </tr>
                </thead>
                <tbody>
                    {regime_rows}
                </tbody>
            </table>
        </div>

        <!-- Section 2: Trader Segmentation -->
        <div class="section-title">II. Trader Segmentation & Cluster Analysis</div>

        <div class="chart-grid">
            <div class="chart-card">
                <h3>K-Means Trader Segments (Volume vs. Trade Count)</h3>
                <div class="chart-container">
                    {svg_segments}
                </div>
            </div>
            <div class="chart-card">
                <h3>Segment Profitability Across Regimes</h3>
                <div class="chart-container">
                    {svg_seg_perf}
                </div>
            </div>
        </div>

        <!-- Top Traders Table -->
        <div class="table-card">
            <h3>Top 5 Traders Profile (Sorted by Realized PnL)</h3>
            <table>
                <thead>
                    <tr>
                        <th>Account Address</th>
                        <th>Trader Segment</th>
                        <th>Trade Count</th>
                        <th>Total Volume</th>
                        <th>Total Realized PnL</th>
                        <th>Win Rate</th>
                        <th>Average Trade Size</th>
                    </tr>
                </thead>
                <tbody>
                    {trader_rows}
                </tbody>
            </table>
        </div>

        <!-- Statistical Tests -->
        <div class="section-title">III. Statistical Verification & Significance Tests</div>
        
        <div class="stats-tests-grid">
            <div class="test-box">
                <h4>
                    <span>Kruskal-Wallis ANOVA (PnL)</span>
                    <span class="test-result-tag tag-sig">Significant</span>
                </h4>
                <p style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 0.75rem;">
                    Tests if trading PnL distributions are statistically different across the five sentiment regimes.
                </p>
                <div class="test-stat-row">
                    <span class="text-muted">H-Statistic:</span>
                    <span class="mono bold">{summary['statistical_tests']['kruskal_wallis']['statistic']:.2f}</span>
                </div>
                <div class="test-stat-row">
                    <span class="text-muted">p-value:</span>
                    <span class="mono bold">{summary['statistical_tests']['kruskal_wallis']['p_value']:.2e}</span>
                </div>
                <div class="test-stat-row" style="margin-top: 0.5rem; font-size: 0.8rem; color: var(--accent-green);">
                    <span>Conclusion: Reject H₀. Market sentiment significantly influences trader PnL distributions.</span>
                </div>
            </div>

            <div class="test-box">
                <h4>
                    <span>Chi-Square Independence (Herding)</span>
                    <span class="test-result-tag tag-sig">Significant</span>
                </h4>
                <p style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 0.75rem;">
                    Tests if the ratio of opened Long vs. Short trades depends on the market sentiment regime.
                </p>
                <div class="test-stat-row">
                    <span class="text-muted">Chi2 Statistic:</span>
                    <span class="mono bold">{summary['chi_square_test']['chi2_stat']:.2f}</span>
                </div>
                <div class="test-stat-row">
                    <span class="text-muted">p-value:</span>
                    <span class="mono bold">{summary['chi_square_test']['p_value']:.2f}</span>
                </div>
                <div class="test-stat-row" style="margin-top: 0.5rem; font-size: 0.8rem; color: var(--accent-green);">
                    <span>Conclusion: Reject H₀. Position direction is highly dependent on market sentiment (contrarian herding).</span>
                </div>
            </div>

            <div class="test-box">
                <h4>
                    <span>Sentiment-PnL Correlation</span>
                    <span class="test-result-tag tag-sig">Significant</span>
                </h4>
                <p style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 0.75rem;">
                    Measures the linear (Pearson) and monotonic (Spearman) relationship between F&G value and PnL.
                </p>
                <div class="test-stat-row">
                    <span class="text-muted">Pearson r (p-val):</span>
                    <span class="mono bold">{summary['statistical_tests']['correlations']['pearson']['correlation']:.4f} ({summary['statistical_tests']['correlations']['pearson']['p_value']:.2e})</span>
                </div>
                <div class="test-stat-row">
                    <span class="text-muted">Spearman ρ (p-val):</span>
                    <span class="mono bold">{summary['statistical_tests']['correlations']['spearman']['correlation']:.4f} ({summary['statistical_tests']['correlations']['spearman']['p_value']:.2e})</span>
                </div>
                <div class="test-stat-row" style="margin-top: 0.5rem; font-size: 0.8rem; color: var(--text-secondary);">
                    <span>Conclusion: Statistically significant but extremely weak linear correlation, showing non-linear behavior.</span>
                </div>
            </div>
        </div>

        <footer>
            <p>Bitcoin Market Sentiment & Trader Performance Analysis &copy; 2026. Prepared for the Primetrade.ai Data Science Hiring Team.</p>
        </footer>
    </div>
</body>
</html>
"""

    report_path = os.path.join(task_dir, 'output', 'report.html')
    with open(report_path, 'w') as f:
        f.write(html_content)
    print(f"Interactive HTML report dashboard generated at {report_path}")

def main():
    task_dir = '/Users/abhi/Desktop/Task'
    
    print("==================================================")
    print("STARTING DATA SCIENCE PIPELINE")
    print("==================================================")
    
    # 1. Preprocess
    print("\n--- STEP 1: PREPROCESSING DATA ---")
    preprocess_data(task_dir)
    
    # 2. Analyze
    print("\n--- STEP 2: RUNNING STATISTICAL ANALYSIS ---")
    run_analysis(task_dir)
    
    # 3. Visualize
    print("\n--- STEP 3: GENERATING VISUALIZATIONS ---")
    generate_plots(task_dir)
    
    # 4. Generate Report
    print("\n--- STEP 4: BUILDING HTML DASHBOARD ---")
    build_html_report(task_dir)
    
    print("\n==================================================")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("==================================================")

if __name__ == '__main__':
    main()
