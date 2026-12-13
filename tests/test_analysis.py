"""Unit and integration tests for WHR 2024 data loader, analytics, and Streamlit app."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.analysis import (
    SEGMENT_NAMES,
    benchmark_cv_models,
    compute_vif,
    fit_ols_and_residuals,
    run_statistical_tests,
    segment_countries,
)
from src.data_loader import (
    compute_regional_summary,
    load_happiness_data,
    verify_additive_decomposition,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "WHR2024.csv"


def test_load_and_region_integrity() -> None:
    df, df_factors = load_happiness_data(DATA_PATH)
    assert len(df) == 143
    assert len(df_factors) == 140
    assert df["Region"].isna().sum() == 0
    assert df["ISO3"].isna().sum() == 0
    assert df["Region"].nunique() == 10
    assert df.loc[df["Country name"] == "Ethiopia", "Region"].iloc[0] == "Sub-Saharan Africa"
    assert set(df.loc[df.isna().any(axis=1), "Country name"]) == {
        "Bahrain",
        "Tajikistan",
        "State of Palestine",
    }


def test_additive_decomposition_identity() -> None:
    _, df_factors = load_happiness_data(DATA_PATH)
    max_diff = verify_additive_decomposition(df_factors)
    assert max_diff < 0.005


def test_regional_summary_metrics() -> None:
    df, _ = load_happiness_data(DATA_PATH)
    summary = compute_regional_summary(df)
    assert summary.index[0] == "North America and ANZ"
    assert summary["Range"].idxmax() == "Middle East and North Africa"
    assert summary["Countries"].sum() == 143


def test_statistical_tests_and_vif() -> None:
    df, df_factors = load_happiness_data(DATA_PATH)
    res = run_statistical_tests(df, df_factors)
    assert res["kruskal_p"] < 1e-10
    assert res["kruskal_eta_sq"] > 0.5
    assert res["mannwhitney_p"] < 1e-10

    vif_df = compute_vif(df_factors)
    assert len(vif_df) == 6
    assert (vif_df["VIF"] >= 1.0).all()
    assert (vif_df["VIF"] < 10.0).all()


def test_leak_free_ols_and_cv_benchmark() -> None:
    _, df_factors = load_happiness_data(DATA_PATH)
    ols_model, coef_table, residuals_df = fit_ols_and_residuals(df_factors)
    assert 0.75 < ols_model.rsquared < 0.90
    assert len(coef_table) == 6
    assert len(residuals_df) == 140

    cv_df = benchmark_cv_models(df_factors)
    assert len(cv_df) == 4
    assert cv_df["CV_R2_Mean"].max() > 0.70


def test_kmeans_deterministic_segmentation() -> None:
    _, df_factors = load_happiness_data(DATA_PATH)
    clustered, profiles, sil_score, k_scan, pca_var = segment_countries(df_factors, n_clusters=3)
    assert len(clustered) == 140
    assert list(profiles.index) == SEGMENT_NAMES
    assert profiles["Ladder score"].is_monotonic_decreasing
    assert 0.20 < sil_score < 0.60
    assert len(k_scan) == 5
    assert sum(pca_var) > 0.60


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert at.metric[0].value == "143 / 143"
    assert at.metric[2].value == "Finland"
