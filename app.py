"""Interactive Streamlit & Plotly BI Dashboard for World Happiness Report 2024."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import (
    benchmark_cv_models,
    compute_vif,
    fit_ols_and_residuals,
    run_statistical_tests,
    segment_countries,
)
from src.data_loader import (
    FACTOR_COLS,
    PILLAR_COLS,
    SHORT_LABELS,
    compute_regional_summary,
    load_happiness_data,
)

st.set_page_config(
    page_title="World Happiness Report 2024 — Analytics Dashboard",
    page_icon="🌍",
    layout="wide",
)


@st.cache_data
def load_all_analytics() -> dict[str, object]:
    """Load data and precompute statistical, regression, and segmentation artifacts."""
    data_path = Path(__file__).resolve().parent / "WHR2024.csv"
    df, df_factors = load_happiness_data(data_path)
    regional_summary = compute_regional_summary(df)
    tests = run_statistical_tests(df, df_factors)
    vif_df = compute_vif(df_factors)
    ols_model, coef_table, residuals_df = fit_ols_and_residuals(df_factors)
    cv_df = benchmark_cv_models(df_factors)
    clustered_df, cluster_profiles, sil_score, k_scan_df, pca_var = segment_countries(df_factors, n_clusters=3)

    # Merge segment labels back into main 143-row dataframe (missing factors stay unlabeled).
    df = df.merge(clustered_df[["Country name", "Segment", "PC1", "PC2"]], on="Country name", how="left")
    df["Segment"] = df["Segment"].fillna("No Factor Data")

    return {
        "df": df,
        "df_factors": df_factors,
        "regional_summary": regional_summary,
        "tests": tests,
        "vif_df": vif_df,
        "ols_model": ols_model,
        "coef_table": coef_table,
        "residuals_df": residuals_df,
        "cv_df": cv_df,
        "clustered_df": clustered_df,
        "cluster_profiles": cluster_profiles,
        "sil_score": sil_score,
        "k_scan_df": k_scan_df,
        "pca_var": pca_var,
    }


def render_kpi_row(filtered_df: pd.DataFrame, global_mean: float) -> None:
    """Render top-level executive KPI cards for the active slice."""
    col1, col2, col3, col4 = st.columns(4)
    slice_mean = filtered_df["Ladder score"].mean()
    above_6 = int((filtered_df["Ladder score"] > 6.0).sum())
    share_6 = (above_6 / len(filtered_df)) * 100.0
    top_row = filtered_df.nlargest(1, "Ladder score").iloc[0]
    low_row = filtered_df.nsmallest(1, "Ladder score").iloc[0]

    col1.metric("Countries Shown", f"{len(filtered_df)} / 143", f"{len(filtered_df) / 143 * 100:.0f}% of dataset")
    col2.metric("Mean Ladder Score", f"{slice_mean:.3f}", f"{slice_mean - global_mean:+.3f} vs global")
    col3.metric("Top Country in Filter", f"{top_row['Country name']}", f"#{top_row['Rank']} · {top_row['Ladder score']:.3f}")
    col4.metric(
        "Countries Scoring > 6.0",
        f"{above_6} ({share_6:.1f}%)",
        f"Low: {low_row['Ladder score']:.2f} ({low_row['ISO3']})",
        delta_color="off",
    )


def render_global_tab(filtered_df: pd.DataFrame) -> None:
    """Render interactive choropleth map and regional distribution breakdown."""
    fig_map = px.choropleth(
        filtered_df,
        locations="ISO3",
        color="Ladder score",
        hover_name="Country name",
        hover_data={
            "ISO3": False,
            "Rank": True,
            "Region": True,
            "Ladder score": ":.3f",
            "Whisker width": ":.3f",
            "Segment": True,
        },
        color_continuous_scale="Viridis",
        range_color=(1.5, 7.8),
        title="2024 Global Happiness Scores (Cantril Ladder 0–10)",
    )
    fig_map.update_layout(margin=dict(l=0, r=0, t=45, b=0), height=470)
    st.plotly_chart(fig_map, use_container_width=True)

    left, right = st.columns([1.2, 1])
    with left:
        reg_order = (
            filtered_df.groupby("Region")["Ladder score"].mean().sort_values(ascending=True).index.tolist()
        )
        fig_box = px.box(
            filtered_df,
            x="Ladder score",
            y="Region",
            color="Region",
            points="all",
            hover_name="Country name",
            category_orders={"Region": reg_order},
            title="Score Distribution by Region",
        )
        fig_box.update_layout(showlegend=False, height=430, margin=dict(l=0, r=10, t=45, b=0))
        st.plotly_chart(fig_box, use_container_width=True)

    with right:
        st.subheader("Regional Summary Table")
        reg_table = compute_regional_summary(filtered_df)
        st.dataframe(reg_table.style.format("{:.3f}", subset=["Mean", "Median", "Std_Dev", "Min", "Max", "Range", "Share_Above_6 (%)"]), use_container_width=True)


def render_comparator_tab(df: pd.DataFrame, df_factors: pd.DataFrame) -> None:
    """Render side-by-side country radar chart and additive pillar breakdown."""
    available = df_factors["Country name"].tolist()
    defaults = [c for c in ["Finland", "United States", "Brazil", "India"] if c in available]
    selected = st.multiselect(
        "Select 2 to 5 countries to compare across the 6 structural pillars:",
        options=available,
        default=defaults,
        max_selections=5,
    )
    if not selected:
        st.info("Select at least one country with factor data to view comparisons.")
        return

    comp_df = df_factors[df_factors["Country name"].isin(selected)].copy()
    max_vals = df_factors[PILLAR_COLS].max()

    c1, c2 = st.columns([1, 1.15])
    with c1:
        fig_radar = go.Figure()
        theta = [SHORT_LABELS[col] for col in PILLAR_COLS]
        for _, row in comp_df.iterrows():
            r_vals = [float(row[col] / max_vals[col]) for col in PILLAR_COLS]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=r_vals + [r_vals[0]],
                    theta=theta + [theta[0]],
                    fill="toself",
                    name=f"{row['Country name']} (#{row['Rank']})",
                    opacity=0.65,
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Relative Pillar Profile (Normalized vs. 2024 Global Max)",
            height=450,
            margin=dict(l=40, r=40, t=55, b=20),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with c2:
        melted = comp_df.melt(
            id_vars=["Country name", "Rank", "Ladder score"],
            value_vars=FACTOR_COLS,
            var_name="Component",
            value_name="Contribution",
        )
        melted["Component"] = melted["Component"].map(SHORT_LABELS)
        fig_stack = px.bar(
            melted,
            x="Contribution",
            y="Country name",
            color="Component",
            orientation="h",
            title="Additive Component Breakdown (Sum = Ladder Score)",
            category_orders={"Country name": comp_df.sort_values("Ladder score", ascending=True)["Country name"].tolist()},
        )
        fig_stack.update_layout(height=450, margin=dict(l=0, r=10, t=55, b=20))
        st.plotly_chart(fig_stack, use_container_width=True)

    comp_display = comp_df[["Rank", "Country name", "Region", "Ladder score", "Whisker width"] + FACTOR_COLS].rename(columns=SHORT_LABELS)
    st.dataframe(comp_display, use_container_width=True, hide_index=True)


def render_drivers_tab(filtered_factors: pd.DataFrame, data: dict[str, object]) -> None:
    """Render interactive factor scatter explorer, OLS/CV diagnostics, and residual outliers."""
    tests = data["tests"]
    coef_table = data["coef_table"]
    cv_df = data["cv_df"]
    residuals_df = data["residuals_df"]
    vif_df = data["vif_df"]

    st.info(
        f"Regional Kruskal-Wallis test: **H = {tests['kruskal_stat']:.2f}** "
        f"(**p = {tests['kruskal_p']:.2e}**, effect size $\\eta^2_H = {tests['kruskal_eta_sq']:.3f}$). "
        f"Leak-free OLS (6 pillars, excluding Dystopia + residual): **$R^2 = {data['ols_model'].rsquared:.3f}$**."
    )

    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        chosen_factor = st.selectbox(
            "Explore relationship with Ladder score:",
            options=FACTOR_COLS,
            format_func=lambda c: SHORT_LABELS[c],
        )
        fig_scatter = px.scatter(
            filtered_factors,
            x=chosen_factor,
            y="Ladder score",
            color="Region",
            hover_name="Country name",
            hover_data={"Rank": True, "Ladder score": ":.3f"},
            trendline="ols",
            trendline_scope="overall",
            title=f"Ladder Score vs. {SHORT_LABELS[chosen_factor]}",
            labels={chosen_factor: SHORT_LABELS[chosen_factor]},
        )
        fig_scatter.update_layout(height=440, margin=dict(l=0, r=10, t=45, b=0))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_right:
        fig_beta = px.bar(
            coef_table.sort_values("Std_Beta", ascending=True),
            x="Std_Beta",
            y="Pillar",
            orientation="h",
            color=coef_table.sort_values("Std_Beta", ascending=True)["p_value"].apply(
                lambda p: "Significant (p < 0.05)" if p < 0.05 else "Not Significant"
            ),
            color_discrete_map={"Significant (p < 0.05)": "#2B7BBA", "Not Significant": "#9E9E9E"},
            title="Standardized OLS Effects (No Leakage)",
            labels={"Std_Beta": "Standardized Beta", "color": "Significance"},
        )
        fig_beta.update_layout(height=440, margin=dict(l=0, r=10, t=45, b=0), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_beta, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("5-Fold Cross-Validation Benchmark")
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
        st.subheader("Multicollinearity Check (VIF)")
        st.dataframe(vif_df, use_container_width=True, hide_index=True)
    with c2:
        outliers = pd.concat([residuals_df.nsmallest(7, "Residual"), residuals_df.nlargest(7, "Residual")]).sort_values("Residual")
        fig_res = px.bar(
            outliers,
            x="Residual",
            y="Country name",
            orientation="h",
            color=outliers["Residual"] > 0,
            color_discrete_map={True: "#1B9E77", False: "#D95F52"},
            hover_data=["Region", "Ladder score", "Predicted score"],
            title="Top Overperformers vs. Underperformers (OLS Residuals)",
        )
        fig_res.update_layout(showlegend=False, height=430, margin=dict(l=0, r=10, t=45, b=0))
        st.plotly_chart(fig_res, use_container_width=True)


def render_segments_and_simulator_tab(df: pd.DataFrame, df_factors: pd.DataFrame, data: dict[str, object]) -> None:
    """Render K-Means country segments and interactive what-if score simulator."""
    clustered_df = data["clustered_df"]
    cluster_profiles = data["cluster_profiles"]
    pca_var = data["pca_var"]
    ols_model = data["ols_model"]

    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        fig_pca = px.scatter(
            clustered_df,
            x="PC1",
            y="PC2",
            color="Segment",
            hover_name="Country name",
            hover_data={"Rank": True, "Region": True, "Ladder score": ":.3f", "PC1": False, "PC2": False},
            title=f"Country Segments in PCA Space (k = 3, Silhouette = {data['sil_score']:.3f})",
            labels={
                "PC1": f"PC1 ({pca_var[0] * 100:.1f}% var. — Prosperity & Support)",
                "PC2": f"PC2 ({pca_var[1] * 100:.1f}% var. — Generosity & Trust)",
            },
            color_discrete_map={
                "Tier 1: High-Prosperity & High-Trust": "#1B9E77",
                "Tier 2: Solid Foundations, Lower Trust": "#386CB0",
                "Tier 3: Developing & Vulnerable": "#D95F52",
            },
        )
        fig_pca.update_layout(height=430, margin=dict(l=0, r=10, t=45, b=0))
        st.plotly_chart(fig_pca, use_container_width=True)

    with c_right:
        st.subheader("Segment KPI Profiles (Mean Values)")
        st.dataframe(cluster_profiles.style.format("{:.3f}", subset=[c for c in cluster_profiles.columns if c != "Countries"]), use_container_width=True)

    st.divider()
    st.subheader("What-If Happiness Score Simulator (OLS Model, No Dystopia Leakage)")
    baseline_country = st.selectbox(
        "Initialize sliders from an existing country (optional):",
        options=["Global Median"] + df_factors["Country name"].tolist(),
    )
    if baseline_country == "Global Median":
        defaults = df_factors[PILLAR_COLS].median()
    else:
        defaults = df_factors.loc[df_factors["Country name"] == baseline_country, PILLAR_COLS].iloc[0]

    slider_cols = st.columns(3)
    inputs: dict[str, float] = {}
    for idx, col in enumerate(PILLAR_COLS):
        col_min = 0.0
        col_max = float(np.ceil(df_factors[col].max() * 10) / 10)
        with slider_cols[idx % 3]:
            inputs[col] = st.slider(
                SHORT_LABELS[col],
                min_value=col_min,
                max_value=col_max,
                value=float(round(defaults[col], 3)),
                step=0.01,
            )

    intercept = float(ols_model.params["const"])
    predicted_score = intercept + sum(float(ols_model.params[col]) * inputs[col] for col in PILLAR_COLS)
    predicted_score_clipped = float(np.clip(predicted_score, 0.0, 10.0))
    est_rank = int((df["Ladder score"] > predicted_score_clipped).sum()) + 1
    global_mean = float(df["Ladder score"].mean())

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Ladder Score", f"{predicted_score_clipped:.3f}", f"{predicted_score_clipped - global_mean:+.3f} vs global mean")
    m2.metric("Estimated 2024 Rank", f"#{est_rank} / {len(df)}")
    if baseline_country != "Global Median":
        actual = float(df_factors.loc[df_factors["Country name"] == baseline_country, "Ladder score"].iloc[0])
        m3.metric(f"Delta vs. {baseline_country} Actual ({actual:.3f})", f"{predicted_score_clipped - actual:+.3f}")
    else:
        m3.metric("Model 5-Fold CV RMSE", f"±{data['cv_df'].loc[data['cv_df']['Model'] == 'OLS Linear Regression', 'CV_RMSE_Mean'].iloc[0]:.3f}")


def main() -> None:
    """Run the interactive Streamlit dashboard."""
    data = load_all_analytics()
    df: pd.DataFrame = data["df"]
    df_factors: pd.DataFrame = data["df_factors"]

    st.title("World Happiness Report 2024 — Executive Analytics Dashboard")
    st.caption(
        "Interactive BI exploration of 143 countries: regional disparities, additive decompositions, "
        "non-parametric tests, leak-free OLS/Ridge modeling, and K-Means segmentation."
    )

    with st.sidebar:
        st.header("Filters & Export")
        all_regions = sorted(df["Region"].unique().tolist())
        selected_regions = st.multiselect("World Regions", options=all_regions, default=all_regions)

        slider_min = float(np.floor(df["Ladder score"].min() * 100) / 100)
        slider_max = float(np.ceil(df["Ladder score"].max() * 100) / 100)
        score_range = st.slider(
            "Ladder Score Range",
            min_value=slider_min,
            max_value=slider_max,
            value=(slider_min, slider_max),
            step=0.01,
        )

        all_segments = df["Segment"].unique().tolist()
        selected_segments = st.multiselect("Well-Being Segments", options=all_segments, default=all_segments)

    mask = (
        df["Region"].isin(selected_regions)
        & df["Ladder score"].between(score_range[0], score_range[1])
        & df["Segment"].isin(selected_segments)
    )
    filtered_df = df[mask].copy()
    filtered_factors = df_factors[df_factors["Country name"].isin(filtered_df["Country name"])].copy()

    with st.sidebar:
        st.download_button(
            label="Download Filtered CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="whr2024_filtered.csv",
            mime="text/csv",
        )

    if filtered_df.empty:
        st.warning("No countries match the current sidebar filters. Adjust your selections to continue.")
        st.stop()

    render_kpi_row(filtered_df, global_mean=float(df["Ladder score"].mean()))

    tab1, tab2, tab3, tab4 = st.tabs([
        "Global Overview & Map",
        "Country Comparator",
        "Drivers, Regression & Outliers",
        "Segments & What-If Simulator",
    ])

    with tab1:
        render_global_tab(filtered_df)
    with tab2:
        render_comparator_tab(df, df_factors)
    with tab3:
        if len(filtered_factors) < 5:
            st.warning("Expand filters to include at least 5 countries with factor data for trendlines.")
        else:
            render_drivers_tab(filtered_factors, data)
    with tab4:
        render_segments_and_simulator_tab(df, df_factors, data)


if __name__ == "__main__":
    main()
