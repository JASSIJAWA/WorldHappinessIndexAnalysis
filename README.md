# World Happiness Report 2024 — Statistical Analysis & Interactive BI Dashboard

[![CI](https://github.com/JASSIJAWA/WorldHappinessIndexAnalysis/actions/workflows/ci.yml/badge.svg)](https://github.com/JASSIJAWA/WorldHappinessIndexAnalysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

An end-to-end **Data Analytics & Business Intelligence case study** on the **2024 World Happiness Report (`WHR2024.csv`)** across **143 countries and territories**, combining data validation, non-parametric hypothesis testing, multicollinearity diagnostics (VIF), leak-free regression modeling, unsupervised country segmentation, and an interactive Streamlit + Plotly executive dashboard.

---

## Executive Insights (2024 Dataset)

| Analytical Dimension | Key Finding | Evidence |
|---|---|---|
| **Global Leaders & Laggards** | Nordic nations dominate the top 4; conflict- and crisis-affected nations trail | **Finland** (`7.741`), **Denmark** (`7.583`), **Iceland** (`7.525`) vs. **Afghanistan** (`1.721`), **Lebanon** (`2.707`) |
| **Regional Inequality** | Regional differences are large and highly statistically significant | **North America & ANZ** (`mean = 6.928`) vs. **South Asia** (`3.896`); Kruskal-Wallis `H = 95.498, p = 1.28e-16, η² = 0.650` |
| **Widest Internal Spread** | Neighboring countries in MENA exhibit massive divergence | **Middle East & North Africa** range = `4.634` (`Israel 7.341` to `Lebanon 2.707`) |
| **Primary Structural Drivers** | Controlling for GDP & life expectancy, social support and freedom lead | Leak-free OLS `R² = 0.819` (5-fold CV `Ridge R² = 0.773`): **Social support** (`β = 0.406, p < 0.001`), **Freedom** (`β = 0.261, p < 0.001`), **Generosity** (`p = 0.468`, n.s.) |
| **Structural Outliers** | Residuals surface cultural/crisis factors missed by macro fundamentals | Overperformers: **Congo (Brazzaville)** (`+1.15`), **Guinea** (`+1.07`); Underperformers: **Sri Lanka** (`-1.58`), **Botswana** (`-1.32`) |
| **Country Archetypes** | K-Means (`k = 3`, Silhouette `0.326`) isolates an institutional-trust elite | **Tier 1** (`n = 21`, `mean = 6.939`) has **3.6× higher** corruption-control score (`0.401`) than Tier 2 (`0.112`) and Tier 3 (`0.108`) |

---

## Visual Highlights

### Regional Happiness Distribution
![Regional Happiness Distribution](assets/regional_distribution.png)

### Leak-Free Structural Drivers & Country Residual Outliers
![OLS Drivers and Residuals](assets/drivers_and_residuals.png)

### Data-Driven Country Segmentation (K-Means + PCA)
![Country Segments in PCA Space](assets/country_segments.png)

---

## Interactive BI Dashboard (`app.py`)

Built with **Streamlit + Plotly** over the shared [`src/`](src/) analytics layer:
- **Global Overview & Choropleth Map:** Interactive world map (`ISO-3` mapped for all 143 countries), regional boxplots, KPI cards, and filtered CSV export.
- **Country Comparator:** Side-by-side normalized radar chart and additive pillar breakdown for 2–5 selected countries.
- **Drivers, Regression & Outliers:** Interactive scatter explorer with OLS trendlines, VIF multicollinearity check, 5-fold CV model benchmark (`RidgeCV`, `OLS`, `Random Forest`, `Gradient Boosting`), and structural residual outliers.
- **Segments & What-If Simulator:** 2D PCA cluster explorer + live 6-pillar slider simulator predicting `Ladder score` and estimated global rank.

---

## Data Analyst Skills & Engineering Practices Demonstrated

- **Data Quality & Domain Integrity:** Non-destructive handling of partial records (`Bahrain`, `Tajikistan`, `State of Palestine` retain global rankings while being excluded from factor regressions), automated 10-region & ISO-3 validation (`0` unmapped countries), and additive decomposition verification (`max |difference| = 0.002`).
- **Preventing Target Leakage:** Excluded `Dystopia + residual` from predictive modeling inputs because the 7 components sum identically to `Ladder score`.
- **Statistical Rigor:** Shapiro-Wilk normality check (`W = 0.972, p = 0.0049`), Kruskal-Wallis (`H = 95.498`) with effect size, Mann-Whitney U (`p = 3.05e-13`), Spearman vs. Pearson comparison, and VIF checks (`max VIF = 4.16`).
- **Modular Code & Automated Testing:** Shared `src/` package consumed by both the Jupyter notebook and Streamlit dashboard, tested via `pytest` (including `AppTest` UI smoke verification) and GitHub Actions CI.

---

## Project Structure

```text
WorldHappinessIndexAnalysis/
├── .github/workflows/ci.yml           # Automated pytest + notebook execution CI
├── assets/                            # Exported high-resolution charts for documentation
├── src/
│   ├── data_loader.py                 # CSV loading, validation, 10-region & ISO-3 mappings
│   └── analysis.py                    # Hypothesis tests, VIF, leak-free OLS/CV, K-Means + PCA
├── tests/
│   └── test_analysis.py               # Unit & Streamlit AppTest integration tests
├── app.py                             # Interactive Streamlit + Plotly BI dashboard
├── worldhappinessanalysisfinal.ipynb  # Executed analytical notebook
├── WHR2024.csv                        # 2024 World Happiness Report dataset (143 x 11)
├── pyproject.toml                     # Pytest discovery configuration
├── requirements.txt
├── LICENSE
└── README.md
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive BI dashboard
streamlit run app.py

# 3. Run the analytical notebook
jupyter notebook worldhappinessanalysisfinal.ipynb

# 4. Run automated tests
pytest -v
```

## Attribution

Originally adapted from [`ruchika15-ai/WorldHappinessIndexAnalysis`](https://github.com/ruchika15-ai/WorldHappinessIndexAnalysis) and re-engineered into an end-to-end Data Analytics & BI portfolio project for the 2024 dataset.
