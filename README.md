# Bitcoin Market Sentiment & Trader Performance Analysis

> **Primetrade.ai — Data Science Hiring Assignment**
>
> A quantitative study exploring the relationship between Bitcoin Fear & Greed Index sentiment regimes and Hyperliquid trader performance (May 2023 – May 2025).

---

## Objective

Investigate how market-wide sentiment (Fear vs. Greed) influences individual trader behaviour and profitability on Hyperliquid. The analysis uncovers actionable patterns — contrarian positioning, regime-dependent edge, and trader-segment dynamics — that can inform smarter trading strategies.

---

## Key Findings

| # | Insight | Evidence |
|---|---------|----------|
| 1 | **Traders are strongly contrarian** | During *Extreme Fear*, 68.8 % of opened positions are Long; during *Extreme Greed*, 54.9 % are Short. Chi-Square test confirms dependence (χ² = 3530.87, p < 1e-300). |
| 2 | **Profitability peaks at sentiment extremes** | *Extreme Greed* yields the highest mean PnL ($67.89/trade, 89.2 % win rate, 11× profit factor). *Neutral* regimes are the least profitable. |
| 3 | **Whales and Retail exploit different regimes** | Whales dominate during *Fear* ($2.07M PnL) where liquidity is deepest; Active Retail traders capitalise on *Extreme Greed* momentum ($2.24M PnL). |
| 4 | **Sentiment–PnL relationship is non-linear** | Pearson r = 0.008 (near zero), yet Kruskal-Wallis ANOVA is highly significant (H = 1227, p = 2.24e-264), confirming that regime classification — not raw sentiment value — drives performance differences. |

---

## Methodology

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────┐
│  Preprocess   │────▶│  Analysis         │────▶│  Visualize        │────▶│  HTML Report  │
│  (merge data) │     │  (stats + cluster)│     │  (SVG charts)     │     │  (dashboard)  │
└──────────────┘     └──────────────────┘     └──────────────────┘     └──────────────┘
```

1. **Data Alignment** — Parsed IST timestamps (`DD-MM-YYYY HH:MM`) from 211,224 Hyperliquid trade events and merged with the daily Fear & Greed Index on a calendar-date key. 211,218 trades (99.99 %) aligned successfully.

2. **Regime-Level Profiling** — Grouped trades into five sentiment regimes (*Extreme Fear → Extreme Greed*) and computed Win Rate (on realised-PnL trades only), Profit Factor, and volume-weighted metrics per regime.

3. **Statistical Hypothesis Testing**
   - **Kruskal-Wallis H-test** (non-parametric ANOVA) on PnL distributions across regimes
   - **Chi-Square independence test** on Long/Short opening ratios per regime
   - **Pearson & Spearman correlations** between raw sentiment value (0–100) and trade PnL

4. **Trader Segmentation** — K-Means clustering (k = 3) on log-transformed, standardised features (Total Volume, Trade Count, Avg Trade Size) to segment 32 accounts into *Casual*, *Active Retail*, and *Whale / Institutional* traders. Cross-tabulated segment × sentiment performance.

---

## Project Structure

```
.
├── main.py                          # Pipeline orchestrator & HTML report builder
├── README.md                        # This file
├── fear_greed_index.csv             # Raw — Bitcoin Fear & Greed Index (daily)
├── historical_data.csv              # Raw — Hyperliquid trade logs (211k events)
│
├── src/
│   ├── __init__.py                  # Package initialiser
│   ├── preprocess.py                # Data loading, type coercion, daily merge
│   ├── analysis.py                  # Statistical tests & K-Means segmentation
│   └── visualize.py                 # Dark-themed SVG chart generation
│
└── output/                          # Generated artefacts (git-ignored in production)
    ├── cleaned_merged_data.csv      # Merged dataset (211,218 rows × 20 columns)
    ├── analysis_summary.json        # Full analysis results (JSON)
    ├── trader_segments.csv          # Per-account cluster labels & metrics
    ├── report.html                  # ★ Self-contained HTML dashboard
    └── images/
        ├── regime_performance.svg   # PnL & Win Rate by sentiment regime
        ├── herding_behavior.svg     # Contrarian Long/Short ratios
        ├── trader_segments.svg      # K-Means scatter (log-scale)
        └── segment_sentiment_performance.svg
```

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- [**uv**](https://docs.astral.sh/uv/) — fast Python package manager (dependencies are declared inline via PEP 723)

### Run the Full Pipeline

```bash
# Clone the repository
git clone <repo-url> && cd Trade_Analysis

# Run everything (preprocess → analyse → visualise → report)
uv run main.py
```

That's it. All dependencies (`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`) are installed automatically by `uv` on first run.

### View the Report

Open `output/report.html` in any modern browser:

```bash
open output/report.html        # macOS
xdg-open output/report.html    # Linux
```

### Run Individual Steps

```bash
uv run src/preprocess.py    # Step 1 — clean & merge datasets
uv run src/analysis.py      # Step 2 — statistical analysis & clustering
uv run src/visualize.py     # Step 3 — generate SVG charts
uv run main.py              # Step 4 — build HTML dashboard (runs all steps)
```

---

## Datasets

| Dataset | Rows | Columns | Source |
|---------|------|---------|--------|
| **Fear & Greed Index** | 912 | `date`, `value`, `classification` | [Alternative.me](https://alternative.me/crypto/fear-and-greed-index/) |
| **Hyperliquid Trade Logs** | 211,224 | `Account`, `Symbol`, `Execution Price`, `Size USD`, `Direction`, `Closed PnL`, `Fee`, `Leverage`, etc. | Hyperliquid DEX (via Primetrade.ai) |

---

## Tech Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.10+ |
| Package Manager | [uv](https://docs.astral.sh/uv/) with inline PEP 723 metadata |
| Data Processing | pandas, NumPy |
| Statistics | SciPy (Kruskal-Wallis, Chi-Square, Pearson, Spearman) |
| Machine Learning | scikit-learn (K-Means, StandardScaler) |
| Visualisation | Matplotlib (dark-mode SVG charts) |
| Reporting | Self-contained HTML + CSS (Inter & JetBrains Mono fonts) |

---

## Dashboard Preview

The generated `report.html` includes:

- **5 KPI cards** — Total Volume, Net PnL, Trades, Win Rate, Fees
- **Methodology section** — 4-step pipeline explanation
- **3 key insights** — Contrarian alignment, extreme-regime edge, Whale vs. Retail duality
- **4 interactive SVG charts** — Regime performance, herding behaviour, trader clusters, segment × sentiment PnL
- **2 data tables** — Detailed regime metrics + Top 5 trader profiles
- **3 statistical test cards** — Kruskal-Wallis, Chi-Square, Correlation (with significance badges)

---

## Author

**Abhi** — Data Science Candidate, Primetrade.ai

---

*Built with Python, uv, and a passion for quantitative trading research.*
