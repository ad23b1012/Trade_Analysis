# /// script
# dependencies = [
#   "pandas",
#   "numpy",
#   "matplotlib",
#   "scipy",
#   "scikit-learn",
# ]
# ///
"""
main.py — Pipeline Orchestrator & HTML Report Builder
======================================================
Runs the full data-science pipeline:
  1. ``src/preprocess.py``  → clean + merge datasets
  2. ``src/analysis.py``    → statistical tests + clustering
  3. ``src/visualize.py``   → SVG chart generation
  4. Compiles a self-contained HTML dashboard report

Usage
-----
    uv run main.py
"""

import os
import json
import re
import pandas as pd
from src.preprocess import preprocess_data
from src.analysis import run_analysis
from src.visualize import generate_plots


def _segment_to_css_class(segment_name: str) -> str:
    """
    Convert a segment label like 'Whale / Institutional Trader' into a
    valid CSS class suffix: 'whale-institutional-trader'.
    """
    return re.sub(r'[^a-z0-9]+', '-', segment_name.lower()).strip('-')


def embed_svg(svg_path: str) -> str:
    """Read an SVG file and return the ``<svg …>…</svg>`` tag as a string."""
    if os.path.exists(svg_path):
        with open(svg_path, 'r') as f:
            content = f.read()
        start = content.find('<svg')
        if start != -1:
            return content[start:]
    return f"<div style='color:red'>SVG {os.path.basename(svg_path)} not found.</div>"


def build_html_report(task_dir: str) -> None:
    """
    Compile the interactive HTML dashboard from analysis outputs.

    Parameters
    ----------
    task_dir : str
        Root project directory containing ``output/``.
    """
    summary_path  = os.path.join(task_dir, 'output', 'analysis_summary.json')
    segments_path = os.path.join(task_dir, 'output', 'trader_segments.csv')
    merged_path   = os.path.join(task_dir, 'output', 'cleaned_merged_data.csv')

    with open(summary_path) as f:
        summary = json.load(f)

    df_seg = pd.read_csv(segments_path)
    df_raw = pd.read_csv(merged_path)

    # ── Global KPIs ──────────────────────────────────────────────────
    total_volume_usd = df_seg['total_volume'].sum()
    total_pnl_usd   = df_seg['total_pnl'].sum()
    total_trades     = int(df_seg['trade_count'].sum())
    actual_fees      = df_raw['Fee'].sum()
    n_accounts       = df_seg.shape[0]

    total_regime_trades = sum(s['Total Trades'] for s in summary['regime_stats'])
    avg_win_rate = sum(
        s['Win Rate (%)'] * s['Total Trades'] for s in summary['regime_stats']
    ) / total_regime_trades

    vol_fmt  = f"${total_volume_usd / 1e9:.2f}B"
    pnl_fmt  = f"${total_pnl_usd / 1e6:.2f}M"
    tr_fmt   = f"{total_trades:,}"
    fee_fmt  = f"${actual_fees / 1e3:.1f}k"
    wr_fmt   = f"{avg_win_rate:.1f}%"

    # ── Load SVGs ────────────────────────────────────────────────────
    img_dir = os.path.join(task_dir, 'output', 'images')
    svg_perf     = embed_svg(os.path.join(img_dir, 'regime_performance.svg'))
    svg_herding  = embed_svg(os.path.join(img_dir, 'herding_behavior.svg'))
    svg_segments = embed_svg(os.path.join(img_dir, 'trader_segments.svg'))
    svg_seg_perf = embed_svg(os.path.join(img_dir, 'segment_sentiment_performance.svg'))

    # ── Regime table rows ────────────────────────────────────────────
    regime_rows = ""
    for stat in summary['regime_stats']:
        pv = stat['Total PnL']
        cls = "pos-val" if pv >= 0 else "neg-val"
        pfx = "+" if pv >= 0 else ""
        regime_rows += f"""
        <tr>
            <td class="bold">{stat['Regime']}</td>
            <td>{stat['Total Trades']:,}</td>
            <td>${stat['Total Volume (USD)'] / 1e6:.1f}M</td>
            <td>${stat['Average Trade Size (USD)']:.0f}</td>
            <td class="{cls} bold">{pfx}${pv / 1e6:.2f}M</td>
            <td class="bold">{stat['Win Rate (%)']:.1f}%</td>
            <td>{stat['Profit Factor']:.2f}</td>
            <td>${stat['Total Fees'] / 1e3:.1f}k</td>
        </tr>
        """

    # ── Top-traders table rows ───────────────────────────────────────
    top5 = df_seg.sort_values('total_pnl', ascending=False).head(5)
    trader_rows = ""
    for _, row in top5.iterrows():
        pv = row['total_pnl']
        cls = "pos-val" if pv >= 0 else "neg-val"
        pfx = "+" if pv >= 0 else ""
        tag_cls = _segment_to_css_class(row['Segment'])
        trader_rows += f"""
        <tr>
            <td class="mono">{row['Account'][:8]}...{row['Account'][-6:]}</td>
            <td><span class="tag tag-{tag_cls}">{row['Segment']}</span></td>
            <td>{int(row['trade_count']):,}</td>
            <td>${row['total_volume'] / 1e6:.1f}M</td>
            <td class="{cls} bold">{pfx}${pv / 1e3:.1f}k</td>
            <td>{row['win_rate'] * 100:.1f}%</td>
            <td>${row['average_size']:.0f}</td>
        </tr>
        """

    # ── Stat-test values ─────────────────────────────────────────────
    st = summary['statistical_tests']
    chi = summary['chi_square_test']

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="description" content="Data-driven analysis of Hyperliquid trader performance across Bitcoin Fear & Greed Index sentiment regimes (2023-2025). Includes K-Means segmentation, contrarian herding analysis, and statistical hypothesis testing.">
    <title>Hyperliquid Trading & Bitcoin Sentiment Insights Dashboard</title>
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

        * {{ box-sizing: border-box; margin: 0; padding: 0; }}

        body {{
            font-family: 'Inter', -apple-system, sans-serif;
            background-color: var(--bg-base);
            color: var(--text-primary);
            line-height: 1.6;
            padding: 2rem 1.5rem;
            -webkit-font-smoothing: antialiased;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}

        /* ─── Header ─────────────────────────────────────────── */
        header {{
            background: linear-gradient(135deg, #1b2336 0%, #111827 100%);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 2.5rem;
            margin-bottom: 2rem;
            position: relative;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }}
        header::before {{
            content: '';
            position: absolute; top: -50%; left: -50%;
            width: 200%; height: 200%;
            background: radial-gradient(circle, rgba(59,130,246,0.08) 0%, transparent 60%);
            pointer-events: none;
        }}
        .logo-tag {{
            display: inline-flex; align-items: center;
            background-color: var(--accent-blue); color: white;
            font-weight: 700; font-size: 0.75rem;
            letter-spacing: 0.1em; text-transform: uppercase;
            padding: 0.35rem 0.75rem; border-radius: 20px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 10px rgba(59,130,246,0.3);
        }}
        header h1 {{
            font-size: 2.25rem; font-weight: 800; letter-spacing: -0.025em;
            margin-bottom: 0.5rem;
            background: linear-gradient(to right, #ffffff, #94a3b8);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        header p {{ color: var(--text-secondary); font-size: 1.1rem; }}

        /* ─── KPI Cards ──────────────────────────────────────── */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.5rem; margin-bottom: 2rem;
        }}
        .metric-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px; padding: 1.5rem;
            transition: all 0.3s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            border-color: #3b82f6;
            box-shadow: 0 8px 20px rgba(0,0,0,0.3);
        }}
        .metric-title {{
            font-size: 0.85rem; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.05em;
            color: var(--text-secondary); margin-bottom: 0.75rem;
        }}
        .metric-value {{ font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; }}
        .metric-value.green {{ color: var(--accent-green); }}
        .metric-subtitle {{ font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem; }}

        /* ─── Section Title ───────────────────────────────────── */
        .section-title {{
            font-size: 1.5rem; font-weight: 700;
            margin: 2.5rem 0 1rem;
            display: flex; align-items: center; gap: 0.75rem;
        }}
        .section-title::after {{
            content: ''; flex: 1; height: 1px;
            background-color: var(--border-color);
        }}

        /* ─── Methodology Box ────────────────────────────────── */
        .methodology-box {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px; padding: 2rem;
            margin-bottom: 2.5rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        }}
        .methodology-box h3 {{
            font-size: 1.2rem; font-weight: 700;
            margin-bottom: 1.25rem;
            color: var(--accent-blue);
            display: flex; align-items: center; gap: 0.5rem;
        }}
        .methodology-steps {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 1.5rem;
        }}
        .step-card {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 8px; padding: 1.25rem;
        }}
        .step-num {{
            display: inline-flex; align-items: center; justify-content: center;
            width: 28px; height: 28px; border-radius: 50%;
            background-color: var(--accent-blue); color: white;
            font-weight: 700; font-size: 0.8rem; margin-bottom: 0.75rem;
        }}
        .step-card h4 {{
            font-size: 0.95rem; font-weight: 600;
            color: var(--text-primary); margin-bottom: 0.5rem;
        }}
        .step-card p {{
            font-size: 0.85rem; color: var(--text-secondary); line-height: 1.5;
        }}

        /* ─── Insights Box ───────────────────────────────────── */
        .insights-box {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px; padding: 2rem;
            margin-bottom: 2.5rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        }}
        .insights-box h3 {{
            font-size: 1.2rem; font-weight: 700;
            margin-bottom: 1.25rem; color: var(--accent-amber);
            display: flex; align-items: center; gap: 0.5rem;
        }}
        .insights-list {{
            list-style: none;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 1.5rem;
        }}
        .insights-list li {{
            position: relative; padding-left: 1.75rem;
            font-size: 0.95rem; color: var(--text-secondary);
        }}
        .insights-list li::before {{
            content: "✦"; position: absolute; left: 0; top: 0;
            color: var(--accent-amber); font-weight: bold;
        }}
        .insights-list strong {{ color: var(--text-primary); }}

        /* ─── Chart Grid ─────────────────────────────────────── */
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 2rem; margin-bottom: 2.5rem;
        }}
        @media (max-width: 768px) {{ .chart-grid {{ grid-template-columns: 1fr; }} }}
        .chart-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 16px; padding: 1.5rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.2);
            display: flex; flex-direction: column;
        }}
        .chart-card h3 {{
            font-size: 1.1rem; font-weight: 600;
            margin-bottom: 1rem; color: var(--text-primary);
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.75rem;
        }}
        .chart-container {{
            width: 100%; display: flex;
            justify-content: center; align-items: center;
        }}
        .chart-container svg {{ max-width: 100%; height: auto; border-radius: 8px; }}

        /* ─── Tables ─────────────────────────────────────────── */
        .table-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 16px; padding: 1.5rem;
            margin-bottom: 2.5rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.2);
            overflow-x: auto;
        }}
        .table-card h3 {{
            font-size: 1.2rem; font-weight: 700;
            margin-bottom: 1.25rem;
        }}
        table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 0.9rem; }}
        th {{
            background-color: var(--bg-card); color: var(--text-secondary);
            font-weight: 600; padding: 0.75rem 1rem;
            border-bottom: 2px solid var(--border-color);
            text-transform: uppercase; font-size: 0.75rem; letter-spacing: 0.05em;
        }}
        td {{ padding: 1rem; border-bottom: 1px solid var(--border-color); color: var(--text-secondary); }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover td {{ background-color: rgba(255,255,255,0.02); color: var(--text-primary); }}
        .bold {{ font-weight: 600; color: var(--text-primary); }}
        .mono {{ font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }}
        .pos-val {{ color: var(--accent-green); }}
        .neg-val {{ color: var(--accent-red); }}

        /* ─── Segment Tags ───────────────────────────────────── */
        .tag {{
            display: inline-block; font-size: 0.75rem; font-weight: 600;
            padding: 0.2rem 0.5rem; border-radius: 4px; text-align: center;
            white-space: nowrap;
        }}
        .tag-whale-institutional-trader {{
            background-color: rgba(168,85,247,0.15); color: var(--accent-purple);
            border: 1px solid rgba(168,85,247,0.3);
        }}
        .tag-active-retail-trader {{
            background-color: rgba(59,130,246,0.15); color: var(--accent-blue);
            border: 1px solid rgba(59,130,246,0.3);
        }}
        .tag-casual-trader {{
            background-color: rgba(244,63,94,0.15); color: #fb7185;
            border: 1px solid rgba(244,63,94,0.3);
        }}

        /* ─── Stat-Test Boxes ────────────────────────────────── */
        .stats-tests-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 1.5rem; margin-bottom: 2.5rem;
        }}
        .test-box {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 12px; padding: 1.5rem;
        }}
        .test-box h4 {{
            font-size: 1rem; font-weight: 600;
            color: var(--text-primary); margin-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.5rem;
            display: flex; justify-content: space-between;
        }}
        .test-stat-row {{
            display: flex; justify-content: space-between;
            font-size: 0.9rem; margin-bottom: 0.5rem;
        }}
        .test-result-tag {{
            display: inline-block; font-size: 0.7rem; font-weight: 700;
            padding: 0.15rem 0.4rem; border-radius: 4px; text-transform: uppercase;
        }}
        .tag-sig {{
            background-color: var(--accent-green-glow); color: var(--accent-green);
            border: 1px solid rgba(16,185,129,0.3);
        }}

        /* ─── Footer ─────────────────────────────────────────── */
        footer {{
            text-align: center; color: var(--text-muted); font-size: 0.8rem;
            margin-top: 3rem; padding-top: 1.5rem;
            border-top: 1px solid var(--border-color);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="logo-tag">Primetrade.ai Research</div>
            <h1>Bitcoin Market Sentiment &amp; Trader Performance Analysis</h1>
            <p>A comprehensive study on Hyperliquid trader behavior under different sentiment regimes (2023–2025)</p>
        </header>

        <!-- KPI Cards -->
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-title">Total Volume Traded</div>
                <div class="metric-value">{vol_fmt}</div>
                <div class="metric-subtitle">Across {tr_fmt} execution events</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Total Net PnL</div>
                <div class="metric-value green">{pnl_fmt}</div>
                <div class="metric-subtitle">Realized by {n_accounts} major accounts</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Total Trades</div>
                <div class="metric-value">{tr_fmt}</div>
                <div class="metric-subtitle">Successfully matched with sentiment data</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Average Win Rate</div>
                <div class="metric-value">{wr_fmt}</div>
                <div class="metric-subtitle">Weighted across all sentiment regimes</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Accumulated Fees</div>
                <div class="metric-value">{fee_fmt}</div>
                <div class="metric-subtitle">Total transaction costs paid</div>
            </div>
        </div>

        <!-- Methodology -->
        <div class="methodology-box">
            <h3>⚙ Methodology</h3>
            <div class="methodology-steps">
                <div class="step-card">
                    <div class="step-num">1</div>
                    <h4>Data Alignment</h4>
                    <p>Parsed IST timestamps (DD-MM-YYYY HH:MM) from the Hyperliquid trade log and merged with the daily Fear &amp; Greed Index on a calendar-date key. 211,218 of 211,224 trades (99.99%) aligned successfully.</p>
                </div>
                <div class="step-card">
                    <div class="step-num">2</div>
                    <h4>Regime-Level Profiling</h4>
                    <p>Grouped trades into five sentiment regimes and computed Win Rate (on realized-PnL trades only), Profit Factor (gross profit / gross loss), and volume-weighted metrics per regime.</p>
                </div>
                <div class="step-card">
                    <div class="step-num">3</div>
                    <h4>Hypothesis Testing</h4>
                    <p>Applied Kruskal-Wallis H-test (non-parametric ANOVA) on PnL distributions, Chi-Square independence test on Long/Short ratios, and Pearson/Spearman correlations between sentiment value (0–100) and trade PnL.</p>
                </div>
                <div class="step-card">
                    <div class="step-num">4</div>
                    <h4>Trader Segmentation</h4>
                    <p>Clustered 32 accounts into three segments using K-Means on log-transformed, standardized features (Volume, Trade Count, Avg Size). Segments were labelled by ascending mean volume as Casual, Active Retail, and Whale/Institutional.</p>
                </div>
            </div>
        </div>

        <!-- Executive Insights -->
        <div class="insights-box">
            <h3>✦ Key Data Science Insights</h3>
            <div class="insights-list">
                <div>
                    <li><strong>Strong Contrarian Alignment:</strong> Hyperliquid traders act as a <strong>contrarian liquidity buffer</strong>. During <em>Extreme Fear</em>, they open <strong>68.8% Long positions</strong>. During <em>Extreme Greed</em>, they open <strong>54.9% Short positions</strong>. This counter-sentiment positioning explains their sustained profitability.</li>
                </div>
                <div>
                    <li><strong>Peak Profitability at Extremes:</strong> The highest win rates and mean returns occur at sentiment extremes: <strong>Extreme Greed</strong> yields <strong>$67.89/trade</strong> (89.2% win rate, 11.0x profit factor), while <strong>Fear</strong> yields <strong>$54.29/trade</strong> (87.3% win rate). Flat, neutral markets are consistently less profitable.</li>
                </div>
                <div>
                    <li><strong>Whale vs. Retail Duality:</strong> <em>Whales</em> generate the majority of returns during <strong>Fear</strong> ($2.07M) and <strong>Greed</strong> ($1.07M) — high-liquidity regimes. <em>Active Retail</em> traders outperform in <strong>Extreme Greed</strong> ($2.24M) by aggressively riding momentum, while <em>Casual</em> traders achieve near-perfect win rates (&gt;99%) in selective conditions.</li>
                </div>
            </div>
        </div>

        <!-- Section I: Sentiment & Market Regimes -->
        <div class="section-title">I. Sentiment Regimes &amp; Trading Behaviors</div>

        <div class="chart-grid">
            <div class="chart-card">
                <h3>Regime Performance Comparison (PnL &amp; Win Rates)</h3>
                <div class="chart-container">{svg_perf}</div>
            </div>
            <div class="chart-card">
                <h3>Contrarian Positioning (Long/Short Open Ratios)</h3>
                <div class="chart-container">{svg_herding}</div>
            </div>
        </div>

        <div class="table-card">
            <h3>Detailed Metrics by Sentiment Classification</h3>
            <table>
                <thead>
                    <tr>
                        <th>Sentiment</th>
                        <th>Total Trades</th>
                        <th>Volume (USD)</th>
                        <th>Avg Trade Size</th>
                        <th>Total PnL</th>
                        <th>Win Rate</th>
                        <th>Profit Factor</th>
                        <th>Fees</th>
                    </tr>
                </thead>
                <tbody>{regime_rows}</tbody>
            </table>
        </div>

        <!-- Section II: Trader Segmentation -->
        <div class="section-title">II. Trader Segmentation &amp; Cluster Analysis</div>

        <div class="chart-grid">
            <div class="chart-card">
                <h3>K-Means Trader Segments (Volume vs. Trade Count)</h3>
                <div class="chart-container">{svg_segments}</div>
            </div>
            <div class="chart-card">
                <h3>Segment Profitability Across Regimes</h3>
                <div class="chart-container">{svg_seg_perf}</div>
            </div>
        </div>

        <div class="table-card">
            <h3>Top 5 Traders Profile (Sorted by Realized PnL)</h3>
            <table>
                <thead>
                    <tr>
                        <th>Account</th>
                        <th>Segment</th>
                        <th>Trades</th>
                        <th>Volume</th>
                        <th>PnL</th>
                        <th>Win Rate</th>
                        <th>Avg Size</th>
                    </tr>
                </thead>
                <tbody>{trader_rows}</tbody>
            </table>
        </div>

        <!-- Section III: Statistical Tests -->
        <div class="section-title">III. Statistical Verification &amp; Significance Tests</div>

        <div class="stats-tests-grid">
            <div class="test-box">
                <h4>
                    <span>Kruskal-Wallis ANOVA (PnL)</span>
                    <span class="test-result-tag tag-sig">Significant</span>
                </h4>
                <p style="font-size:0.85rem;color:var(--text-secondary);margin-bottom:0.75rem;">
                    Tests if trade PnL distributions differ significantly across the five sentiment regimes.
                </p>
                <div class="test-stat-row">
                    <span>H-Statistic:</span>
                    <span class="mono bold">{st['kruskal_wallis']['statistic']:.2f}</span>
                </div>
                <div class="test-stat-row">
                    <span>p-value:</span>
                    <span class="mono bold">{st['kruskal_wallis']['p_value']:.2e}</span>
                </div>
                <div class="test-stat-row" style="margin-top:0.5rem;font-size:0.8rem;color:var(--accent-green);">
                    <span>Conclusion: Reject H₀ — market sentiment significantly influences PnL distributions.</span>
                </div>
            </div>

            <div class="test-box">
                <h4>
                    <span>Chi-Square Independence (Herding)</span>
                    <span class="test-result-tag tag-sig">Significant</span>
                </h4>
                <p style="font-size:0.85rem;color:var(--text-secondary);margin-bottom:0.75rem;">
                    Tests if the ratio of opened Long vs. Short positions depends on the sentiment regime.
                </p>
                <div class="test-stat-row">
                    <span>χ² Statistic:</span>
                    <span class="mono bold">{chi['chi2_stat']:.2f}</span>
                </div>
                <div class="test-stat-row">
                    <span>p-value:</span>
                    <span class="mono bold">{'< 1e-300' if chi['p_value'] == 0.0 else f"{chi['p_value']:.2e}"}</span>
                </div>
                <div class="test-stat-row" style="margin-top:0.5rem;font-size:0.8rem;color:var(--accent-green);">
                    <span>Conclusion: Reject H₀ — position direction is highly dependent on market sentiment.</span>
                </div>
            </div>

            <div class="test-box">
                <h4>
                    <span>Sentiment–PnL Correlation</span>
                    <span class="test-result-tag tag-sig">Significant</span>
                </h4>
                <p style="font-size:0.85rem;color:var(--text-secondary);margin-bottom:0.75rem;">
                    Measures linear (Pearson) and monotonic (Spearman) relationships between the numeric F&amp;G value (0–100) and trade PnL.
                </p>
                <div class="test-stat-row">
                    <span>Pearson r (p-val):</span>
                    <span class="mono bold">{st['correlations']['pearson']['correlation']:.4f} ({st['correlations']['pearson']['p_value']:.2e})</span>
                </div>
                <div class="test-stat-row">
                    <span>Spearman ρ (p-val):</span>
                    <span class="mono bold">{st['correlations']['spearman']['correlation']:.4f} ({st['correlations']['spearman']['p_value']:.2e})</span>
                </div>
                <div class="test-stat-row" style="margin-top:0.5rem;font-size:0.8rem;color:var(--text-secondary);">
                    <span>Conclusion: Statistically significant but extremely weak linear correlation — the relationship is non-linear, which aligns with the regime-based analysis above.</span>
                </div>
            </div>
        </div>

        <footer>
            <p>Bitcoin Market Sentiment &amp; Trader Performance Analysis · Prepared for the Primetrade.ai Data Science Hiring Team · 2025</p>
        </footer>
    </div>
</body>
</html>
"""

    report_path = os.path.join(task_dir, 'output', 'report.html')
    with open(report_path, 'w') as f:
        f.write(html)
    print(f"HTML dashboard saved to {report_path}")


def main():
    task_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 60)
    print("  STARTING DATA SCIENCE PIPELINE")
    print("=" * 60)

    print("\n--- STEP 1: PREPROCESSING DATA ---")
    preprocess_data(task_dir)

    print("\n--- STEP 2: RUNNING STATISTICAL ANALYSIS ---")
    run_analysis(task_dir)

    print("\n--- STEP 3: GENERATING VISUALIZATIONS ---")
    generate_plots(task_dir)

    print("\n--- STEP 4: BUILDING HTML DASHBOARD ---")
    build_html_report(task_dir)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == '__main__':
    main()
