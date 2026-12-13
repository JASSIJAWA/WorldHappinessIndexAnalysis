"""Statistical hypothesis testing, regression diagnostics, and country clustering for WHR 2024."""

from __future__ import annotations

import os

# Avoid Windows MKL KMeans thread-leak warning when scikit-learn runs locally.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import PILLAR_COLS, SHORT_LABELS

SEGMENT_NAMES: list[str] = [
    "Tier 1: High-Prosperity & High-Trust",
    "Tier 2: Solid Foundations, Lower Trust",
    "Tier 3: Developing & Vulnerable",
]


def run_statistical_tests(df: pd.DataFrame, df_factors: pd.DataFrame) -> dict[str, object]:
    """Run normality, regional Kruskal-Wallis, and quartile Mann-Whitney U tests."""
    shapiro_stat, shapiro_p = stats.shapiro(df["Ladder score"])

    region_groups = [group["Ladder score"].values for _, group in df.groupby("Region")]
    kw_stat, kw_p = stats.kruskal(*region_groups)
    n = len(df)
    k = df["Region"].nunique()
    eta_sq_h = float((kw_stat - k + 1) / (n - k))

    top_q = df.loc[df["Ladder score"] >= df["Ladder score"].quantile(0.75), "Ladder score"]
    bottom_q = df.loc[df["Ladder score"] <= df["Ladder score"].quantile(0.25), "Ladder score"]
    mw_stat, mw_p = stats.mannwhitneyu(top_q, bottom_q, alternative="two-sided")

    corr_rows = []
    for col in PILLAR_COLS + ["Dystopia + residual"]:
        r_pearson, p_pearson = stats.pearsonr(df_factors[col], df_factors["Ladder score"])
        rho_spearman, p_spearman = stats.spearmanr(df_factors[col], df_factors["Ladder score"])
        corr_rows.append(
            {
                "Component": SHORT_LABELS[col],
                "Pearson r": float(r_pearson),
                "Pearson p": float(p_pearson),
                "Spearman rho": float(rho_spearman),
                "Spearman p": float(p_spearman),
            }
        )
    corr_table = pd.DataFrame(corr_rows).sort_values("Pearson r", ascending=False).reset_index(drop=True)

    return {
        "shapiro_stat": float(shapiro_stat),
        "shapiro_p": float(shapiro_p),
        "kruskal_stat": float(kw_stat),
        "kruskal_p": float(kw_p),
        "kruskal_eta_sq": eta_sq_h,
        "mannwhitney_stat": float(mw_stat),
        "mannwhitney_p": float(mw_p),
        "correlation_table": corr_table,
    }


def compute_vif(df_factors: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factors across the 6 structural pillars."""
    X = sm.add_constant(df_factors[PILLAR_COLS])
    rows = [
        {"Pillar": SHORT_LABELS[col], "VIF": float(variance_inflation_factor(X.values, idx))}
        for idx, col in enumerate(PILLAR_COLS, start=1)
    ]
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def fit_ols_and_residuals(
    df_factors: pd.DataFrame,
) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame, pd.DataFrame]:
    """Fit leak-free OLS (6 pillars -> Ladder score) and return model, coef table, and country residuals."""
    X = sm.add_constant(df_factors[PILLAR_COLS])
    y = df_factors["Ladder score"]
    model = sm.OLS(y, X).fit()

    # Compute standardized beta coefficients on z-scored predictors & target.
    X_std = (df_factors[PILLAR_COLS] - df_factors[PILLAR_COLS].mean()) / df_factors[PILLAR_COLS].std()
    y_std = (y - y.mean()) / y.std()
    std_betas = sm.OLS(y_std, X_std).fit().params

    conf_int = model.conf_int()
    coef_rows = []
    for col in PILLAR_COLS:
        coef_rows.append(
            {
                "Pillar": SHORT_LABELS[col],
                "Column": col,
                "Coef": float(model.params[col]),
                "Std_Beta": float(std_betas[col]),
                "Std_Err": float(model.bse[col]),
                "t_stat": float(model.tvalues[col]),
                "p_value": float(model.pvalues[col]),
                "CI_95_Low": float(conf_int.loc[col, 0]),
                "CI_95_High": float(conf_int.loc[col, 1]),
            }
        )
    coef_table = pd.DataFrame(coef_rows).sort_values("Std_Beta", ascending=False).reset_index(drop=True)

    residuals_df = df_factors[["Rank", "Country name", "Region", "Ladder score", "Dystopia + residual"]].copy()
    residuals_df["Predicted score"] = model.predict(X)
    residuals_df["Residual"] = residuals_df["Ladder score"] - residuals_df["Predicted score"]
    residuals_df["Abs Residual"] = residuals_df["Residual"].abs()
    return model, coef_table, residuals_df


def benchmark_cv_models(
    df_factors: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare linear and tree-based models via K-Fold cross-validation without Dystopia leakage."""
    X = df_factors[PILLAR_COLS]
    y = df_factors["Ladder score"]
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    models = {
        "Ridge Regression (CV)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 25))),
        "OLS Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=random_state),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
    }

    rows = []
    for name, estimator in models.items():
        scores = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            scoring={
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
            },
        )
        rows.append(
            {
                "Model": name,
                "CV_R2_Mean": float(scores["test_r2"].mean()),
                "CV_R2_Std": float(scores["test_r2"].std()),
                "CV_RMSE_Mean": float(-scores["test_rmse"].mean()),
                "CV_MAE_Mean": float(-scores["test_mae"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("CV_R2_Mean", ascending=False).reset_index(drop=True)


def segment_countries(
    df_factors: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, float, pd.DataFrame, tuple[float, float]]:
    """Segment countries via K-Means on standardized pillars and project onto 2 PCA axes."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_factors[PILLAR_COLS])

    k_rows = []
    for k in range(2, 7):
        km_scan = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels_scan = km_scan.fit_predict(X_scaled)
        k_rows.append(
            {
                "k": k,
                "Inertia": float(km_scan.inertia_),
                "Silhouette": float(silhouette_score(X_scaled, labels_scan)),
            }
        )
    k_scan_df = pd.DataFrame(k_rows)

    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    raw_labels = km.fit_predict(X_scaled)
    silhouette = float(silhouette_score(X_scaled, raw_labels))

    clustered = df_factors.copy()
    clustered["_raw_cluster"] = raw_labels

    # Order cluster labels deterministically by descending mean Ladder score.
    ordered_ids = (
        clustered.groupby("_raw_cluster")["Ladder score"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    names = SEGMENT_NAMES if n_clusters == len(SEGMENT_NAMES) else [f"Segment {i + 1}" for i in range(n_clusters)]
    label_map = {raw_id: names[idx] for idx, raw_id in enumerate(ordered_ids)}
    clustered["Segment"] = clustered["_raw_cluster"].map(label_map)
    clustered = clustered.drop(columns=["_raw_cluster"])

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    clustered["PC1"] = coords[:, 0]
    clustered["PC2"] = coords[:, 1]
    pca_var = (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1]))

    profile_cols = ["Ladder score"] + PILLAR_COLS
    profiles = (
        clustered.groupby("Segment")[profile_cols]
        .mean()
        .rename(columns=SHORT_LABELS)
    )
    profiles.insert(0, "Countries", clustered.groupby("Segment")["Country name"].count())
    profiles = profiles.sort_values("Ladder score", ascending=False)

    return clustered, profiles, silhouette, k_scan_df, pca_var
