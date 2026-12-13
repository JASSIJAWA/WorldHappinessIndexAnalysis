# World Happiness Index Analysis (WHR 2024)

Exploratory data analysis of the **2024 World Happiness Report** (`WHR2024.csv`) across **143 countries and territories**, examining national happiness rankings (`Ladder score`), 95% survey confidence intervals, regional disparities, additive factor decompositions, and statistical correlations.

## Repository Contents

- `worldhappinessanalysisfinal.ipynb` — Clean, end-to-end executed Jupyter notebook containing data validation, 10-region classification, rankings, uncertainty analysis, factor decompositions, distributions, and correlation/regression plots.
- `WHR2024.csv` — World Happiness Report 2024 dataset (`143` rows × `11` columns).
- `requirements.txt` — Python dependencies required to run the notebook.
- `.gitignore` — Excludes virtual environments, Jupyter checkpoints, and OS/IDE artifacts.

## Key Improvements Made

1. **Aligned with `WHR2024.csv` Schema:** Replaced the broken hardcoded local file path and mismatched 2017/2018 column names with relative loading (`./WHR2024.csv`) and the actual 2024 columns (`Ladder score`, `upperwhisker`, `lowerwhisker`, six `Explained by:` factors, and `Dystopia + residual`).
2. **Complete, Validated 10-Region Mapping:** Classified all 143 countries into the 10 standard World Happiness Report geographic regions with zero unmapped entries (fixing the earlier `Ethiopia -> Eastern Europe` misclassification and stale `groupby` bug).
3. **Non-Destructive Missing Data Handling:** Retained **Bahrain**, **Tajikistan**, and **State of Palestine** (which report `Ladder score` and confidence bounds without component breakdowns) in global rankings and regional score comparisons while isolating complete rows (`n = 140`) for factor analysis.
4. **Fixed Bugs & Enhanced Visualizations:** Removed syntax errors, replaced numeric row indices on bar charts with country names, corrected chart titles, verified additive factor decomposition (`max |difference| = 0.002`), and added confidence-interval, correlation heatmap, and regression scatter analyses.

## Key Findings (2024 Data)

- **Top Ranked Countries:** Finland (`7.741`), Denmark (`7.583`), Iceland (`7.525`), Sweden (`7.344`), and Israel (`7.341`).
- **Lowest Ranked Countries:** Afghanistan (`1.721`), Lebanon (`2.707`), and Lesotho (`3.186`).
- **Regional Leaders & Spread:** **North America and ANZ** (`mean = 6.928`) and **Western Europe** (`mean = 6.842`) lead overall, while **Middle East and North Africa** shows the widest intra-regional range (`4.634`, from `7.341` in Israel to `2.707` in Lebanon).
- **Top Correlates with `Ladder score` (`n = 140`):** Social support (`r = 0.814`), Log GDP per capita (`r = 0.769`), Healthy life expectancy (`r = 0.760`), and Freedom to make life choices (`r = 0.644`); Generosity has the weakest linear correlation (`r = 0.130`).

## Getting Started

```bash
pip install -r requirements.txt
jupyter notebook worldhappinessanalysisfinal.ipynb
```

## Attribution

Originally adapted from [`ruchika15-ai/WorldHappinessIndexAnalysis`](https://github.com/ruchika15-ai/WorldHappinessIndexAnalysis) and substantially refactored, debugged, and expanded for the 2024 dataset.
