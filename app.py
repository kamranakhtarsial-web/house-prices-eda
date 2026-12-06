"""Interactive Streamlit EDA Dashboard for House Price Prediction (house_prediction.csv)."""

from __future__ import annotations

import html
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "house_prediction.csv"

st.set_page_config(
    page_title="House Price Prediction — EDA Explorer",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin: 0 0 0.85rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.28);
        color: #E2E8F0;
    }
    .pill-accent { border-color: rgba(56, 189, 248, 0.48); color: #7DD3FC; }
    .pill-green { border-color: rgba(52, 211, 153, 0.48); color: #6EE7B7; }
    .pill-amber { border-color: rgba(251, 191, 36, 0.48); color: #FDE68A; }
    .kpi-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.6rem;
    }
    .kpi-card.kpi-green { border-top-color: #10B981; }
    .kpi-card.kpi-amber { border-top-color: #F59E0B; }
    .kpi-card.kpi-purple { border-top-color: #A78BFA; }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.22rem;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
        padding: 0.55rem 1rem;
    }
</style>
"""


@st.cache_data(show_spinner="Loading house_prediction.csv...")
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the residential property dataset once."""
    return pd.read_csv(path)


def classify_features(df: pd.DataFrame) -> dict[str, list[str]]:
    """Split dataset columns safely across Pandas 2.x and 3.x dtypes."""
    numerical = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    temporal = [c for c in numerical if "Yr" in c or "Year" in c]
    discrete = [c for c in numerical if df[c].nunique(dropna=False) < 25 and c not in temporal and c != "Id"]
    continuous = [c for c in numerical if c not in discrete + temporal and c != "Id"]
    null_cols = [c for c in df.columns if df[c].isna().sum() > 0]
    return {
        "numerical": numerical,
        "categorical": categorical,
        "temporal": temporal,
        "discrete": discrete,
        "continuous": continuous,
        "nulls": null_cols,
    }


def render_kpi_card(label: str, value: str, subtitle: str = "", variant: str = "") -> str:
    """Return HTML markup for a styled KPI card."""
    cls = f"kpi-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def render_sidebar(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar filters and return filtered DataFrame."""
    with st.sidebar:
        st.markdown("## 🏡 House EDA Controls")
        st.caption("Filter the 1,460 residential property records interactively.")

        yrs = sorted(df["YrSold"].dropna().unique().tolist())
        selected_yrs = st.multiselect("Sale Year (YrSold)", options=yrs, default=yrs)

        qual_min, qual_max = int(df["OverallQual"].min()), int(df["OverallQual"].max())
        selected_qual = st.slider("Overall Quality (1–10)", qual_min, qual_max, (qual_min, qual_max))

        price_min, price_max = int(df["SalePrice"].min()), int(df["SalePrice"].max())
        selected_price = st.slider(
            "SalePrice Range ($)",
            min_value=price_min,
            max_value=price_max,
            value=(price_min, price_max),
            step=5000,
        )

        neighborhoods = sorted(df["Neighborhood"].dropna().unique().tolist())
        selected_hoods = st.multiselect(
            "Neighborhood (leave empty for all)",
            options=neighborhoods,
            default=[],
        )

        filtered = df[
            df["YrSold"].isin(selected_yrs)
            & df["OverallQual"].between(selected_qual[0], selected_qual[1])
            & df["SalePrice"].between(selected_price[0], selected_price[1])
        ]
        if selected_hoods:
            filtered = filtered[filtered["Neighborhood"].isin(selected_hoods)]

        st.divider()
        st.metric("Filtered Records", f"{len(filtered):,} / {len(df):,}")
        st.download_button(
            "Download Filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="house_prediction_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
        return filtered


def render_hero_and_kpis(raw_df: pd.DataFrame, df: pd.DataFrame, meta: dict[str, list[str]]) -> None:
    """Render top hero banner and 5 KPI cards."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🏡 House Price Prediction — Exploratory Data Analysis</div>
            <div class="hero-subtitle">
                Interactive Data Science Step 1 Dashboard analyzing completeness, temporal age trends,
                log-transformed distributions, outliers, and categorical drivers of <code>SalePrice</code>.
            </div>
            <div class="pill-row">
                <span class="status-pill pill-accent">Dataset: house_prediction.csv</span>
                <span class="status-pill">{len(raw_df):,} Rows &times; {raw_df.shape[1]} Columns</span>
                <span class="status-pill pill-green">{len(meta["numerical"])} Numerical ({len(meta["discrete"])} Discrete · {len(meta["continuous"])} Continuous · {len(meta["temporal"])} Temporal)</span>
                <span class="status-pill pill-amber">{len(meta["categorical"])} Categorical · {len(meta["nulls"])} Features w/ Nulls</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df.empty:
        return

    median_price = float(df["SalePrice"].median())
    mean_price = float(df["SalePrice"].mean())
    median_area = float(df["GrLivArea"].median())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(render_kpi_card("Active Records", f"{len(df):,}", f"of {len(raw_df):,} properties"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Median SalePrice", f"${median_price:,.0f}", "50th percentile", "kpi-green"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Mean SalePrice", f"${mean_price:,.0f}", "Average property value", "kpi-amber"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("Median Living Area", f"{median_area:,.0f} sq ft", "GrLivArea", "kpi-purple"), unsafe_allow_html=True)
    k5.markdown(render_kpi_card("Features w/ Nulls", str(len(meta["nulls"])), f"{df.shape[1]} total columns"), unsafe_allow_html=True)


def render_missingness_tab(df: pd.DataFrame, meta: dict[str, list[str]]) -> None:
    """Tab 1: Feature architecture & missing values vs. median SalePrice."""
    st.subheader("Dataset Architecture & Missingness Analysis")

    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        null_rows = []
        for col in meta["nulls"]:
            miss_cnt = int(df[col].isna().sum())
            null_rows.append({
                "Feature": col,
                "Missing Count": miss_cnt,
                "Missing %": round((miss_cnt / max(len(df), 1)) * 100.0, 2),
            })
        null_df = pd.DataFrame(null_rows).sort_values("Missing %", ascending=False)

        chart = (
            alt.Chart(null_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X("Missing %:Q", title="Missing Percentage (%)"),
                y=alt.Y("Feature:N", sort="-x", title=None),
                color=alt.Color("Missing %:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["Feature", "Missing Count", "Missing %"],
            )
            .properties(height=420, title=f"{len(null_df)} Features Containing Missing Values")
        )
        st.altair_chart(chart, width="stretch")

    with c2:
        st.markdown("#### Missingness Impact on Median `SalePrice`")
        chosen_null = st.selectbox("Select a feature with missing entries", options=null_df["Feature"].tolist())
        flag = np.where(df[chosen_null].isna(), "Missing (1)", "Present (0)")
        impact_df = (
            pd.DataFrame({"Group": flag, "SalePrice": df["SalePrice"]})
            .groupby("Group", as_index=False)
            .agg(Median_SalePrice=("SalePrice", "median"), Count=("SalePrice", "count"))
        )

        impact_chart = (
            alt.Chart(impact_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, width=70)
            .encode(
                x=alt.X("Group:N", title=None),
                y=alt.Y("Median_SalePrice:Q", title="Median SalePrice ($)"),
                color=alt.Color("Group:N", scale=alt.Scale(domain=["Present (0)", "Missing (1)"], range=["#38BDF8", "#F59E0B"]), legend=None),
                tooltip=["Group", alt.Tooltip("Median_SalePrice:Q", format="$,.0f"), "Count"],
            )
            .properties(height=270, title=f"{chosen_null}: Present vs. Missing Median Price")
        )
        st.altair_chart(impact_chart, width="stretch")
        st.dataframe(impact_df, width="stretch", hide_index=True)

    with st.expander("Explore Feature Groupings & Sample Records"):
        g1, g2, g3, g4 = st.columns(4)
        g1.markdown(f"**Temporal ({len(meta['temporal'])})**\n\n" + ", ".join(f"`{c}`" for c in meta["temporal"]))
        g2.markdown(f"**Discrete ({len(meta['discrete'])})**\n\n" + ", ".join(f"`{c}`" for c in meta["discrete"][:10]) + "…")
        g3.markdown(f"**Continuous ({len(meta['continuous'])})**\n\n" + ", ".join(f"`{c}`" for c in meta["continuous"][:10]) + "…")
        g4.markdown(f"**Categorical ({len(meta['categorical'])})**\n\n" + ", ".join(f"`{c}`" for c in meta["categorical"][:10]) + "…")
        st.dataframe(df.head(25), width="stretch", hide_index=True)


def render_numerical_tab(df: pd.DataFrame, meta: dict[str, list[str]]) -> None:
    """Tab 2: Temporal trends, discrete medians, continuous distributions & log transforms."""
    st.subheader("Temporal Trends, Distributions & Log Transforms")

    t1, t2 = st.columns(2, gap="large")
    with t1:
        yr_df = df.groupby("YrSold", as_index=False)["SalePrice"].median().rename(columns={"SalePrice": "Median_SalePrice"})
        yr_chart = (
            alt.Chart(yr_df)
            .mark_line(point=alt.OverlayMarkDef(size=80, color="#38BDF8"), strokeWidth=3, color="#38BDF8")
            .encode(
                x=alt.X("YrSold:O", title="Year Sold"),
                y=alt.Y("Median_SalePrice:Q", title="Median SalePrice ($)", scale=alt.Scale(zero=False)),
                tooltip=["YrSold", alt.Tooltip("Median_SalePrice:Q", format="$,.0f")],
            )
            .properties(height=280, title="Median SalePrice Across Sale Years (2006–2010)")
        )
        st.altair_chart(yr_chart, width="stretch")

    with t2:
        year_cols = [c for c in meta["temporal"] if c != "YrSold"]
        chosen_yr = st.selectbox("Inspect Property Age vs. SalePrice", options=year_cols, index=0)
        age_df = df[[chosen_yr, "YrSold", "SalePrice"]].dropna().copy()
        age_df["Elapsed_Years"] = age_df["YrSold"] - age_df[chosen_yr]
        age_chart = (
            alt.Chart(age_df)
            .mark_circle(size=42, opacity=0.55, color="#38BDF8")
            .encode(
                x=alt.X("Elapsed_Years:Q", title=f"Elapsed Years (YrSold - {chosen_yr})"),
                y=alt.Y("SalePrice:Q", title="SalePrice ($)"),
                tooltip=[chosen_yr, "YrSold", "Elapsed_Years", alt.Tooltip("SalePrice:Q", format="$,.0f")],
            )
            .properties(height=235, title=f"SalePrice vs. Elapsed Age ({chosen_yr})")
        )
        st.altair_chart(age_chart, width="stretch")

    st.divider()
    d_col, c_col = st.columns(2, gap="large")
    with d_col:
        st.markdown("#### Discrete Feature Impact")
        disc_feat = st.selectbox("Discrete Numerical Feature", options=meta["discrete"], index=meta["discrete"].index("OverallQual") if "OverallQual" in meta["discrete"] else 0)
        disc_df = (
            df.groupby(disc_feat, as_index=False)
            .agg(Median_SalePrice=("SalePrice", "median"), Count=("SalePrice", "count"))
        )
        disc_chart = (
            alt.Chart(disc_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#10B981")
            .encode(
                x=alt.X(f"{disc_feat}:O", title=disc_feat),
                y=alt.Y("Median_SalePrice:Q", title="Median SalePrice ($)"),
                tooltip=[disc_feat, alt.Tooltip("Median_SalePrice:Q", format="$,.0f"), "Count"],
            )
            .properties(height=290, title=f"{disc_feat} vs. Median SalePrice")
        )
        st.altair_chart(disc_chart, width="stretch")

    with c_col:
        st.markdown("#### Continuous Distribution & `np.log` Skew Check")
        cont_opts = [c for c in meta["continuous"] if c != "SalePrice"]
        cont_feat = st.selectbox("Continuous Numerical Feature", options=cont_opts, index=cont_opts.index("GrLivArea") if "GrLivArea" in cont_opts else 0)
        use_log = st.checkbox("Apply np.log Transform (positive values)", value=True)

        work = df[[cont_feat, "SalePrice"]].dropna().copy()
        if use_log:
            work = work[(work[cont_feat] > 0) & (work["SalePrice"] > 0)].copy()
            work["X_Val"] = np.log(work[cont_feat])
            work["Y_Val"] = np.log(work["SalePrice"])
            x_title = f"log({cont_feat})"
            y_title = "log(SalePrice)"
        else:
            work["X_Val"] = work[cont_feat]
            work["Y_Val"] = work["SalePrice"]
            x_title = cont_feat
            y_title = "SalePrice ($)"

        skew_val = float(work["X_Val"].skew()) if len(work) > 2 else 0.0
        st.caption(f"Distribution Skewness ({x_title}): **{skew_val:.2f}** | Records plotted: **{len(work):,}**")

        scatter_chart = (
            alt.Chart(work)
            .mark_circle(size=40, opacity=0.55, color="#F59E0B")
            .encode(
                x=alt.X("X_Val:Q", title=x_title),
                y=alt.Y("Y_Val:Q", title=y_title, scale=alt.Scale(zero=False)),
                tooltip=[cont_feat, alt.Tooltip("SalePrice:Q", format="$,.0f")],
            )
            .properties(height=255, title=f"{x_title} vs. {y_title}")
        )
        st.altair_chart(scatter_chart, width="stretch")


def render_categorical_tab(df: pd.DataFrame, meta: dict[str, list[str]]) -> None:
    """Tab 3: Categorical cardinality, category price breakdown & numerical correlations."""
    st.subheader("Categorical Drivers & Target Correlations")

    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        cat_default = meta["categorical"].index("Neighborhood") if "Neighborhood" in meta["categorical"] else 0
        cat_feat = st.selectbox(f"Select Categorical Feature ({len(meta['categorical'])} total)", options=meta["categorical"], index=cat_default)
        cat_df = (
            df.assign(**{cat_feat: df[cat_feat].fillna("Missing")})
            .groupby(cat_feat, as_index=False)
            .agg(Median_SalePrice=("SalePrice", "median"), Count=("SalePrice", "count"))
            .sort_values("Median_SalePrice", ascending=False)
        )
        cat_chart = (
            alt.Chart(cat_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X("Median_SalePrice:Q", title="Median SalePrice ($)"),
                y=alt.Y(f"{cat_feat}:N", sort="-x", title=None),
                color=alt.Color("Median_SalePrice:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
                tooltip=[cat_feat, alt.Tooltip("Median_SalePrice:Q", format="$,.0f"), "Count"],
            )
            .properties(height=420, title=f"{cat_feat}: Median SalePrice ({len(cat_df)} Categories)")
        )
        st.altair_chart(cat_chart, width="stretch")

    with right:
        corr_series = (
            df[meta["numerical"]]
            .drop(columns=["Id"], errors="ignore")
            .corr(numeric_only=True)["SalePrice"]
            .drop(labels=["SalePrice"], errors="ignore")
            .dropna()
        )
        top_corr = (
            corr_series.reindex(corr_series.abs().sort_values(ascending=False).head(15).index)
            .reset_index()
        )
        top_corr.columns = ["Feature", "Correlation"]

        corr_chart = (
            alt.Chart(top_corr)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X("Correlation:Q", title="Pearson Correlation with SalePrice", scale=alt.Scale(domain=[-1, 1])),
                y=alt.Y("Feature:N", sort="-x", title=None),
                color=alt.condition(alt.datum.Correlation > 0, alt.value("#38BDF8"), alt.value("#F43F5E")),
                tooltip=["Feature", alt.Tooltip("Correlation:Q", format=".3f")],
            )
            .properties(height=420, title="Top 15 Numerical Correlations with SalePrice")
        )
        st.altair_chart(corr_chart, width="stretch")


def render_summary_tab(df: pd.DataFrame, meta: dict[str, list[str]]) -> None:
    """Tab 4: Descriptive statistics, categorical cardinality table & profiling link."""
    st.subheader("Automated Summary Statistics & Data Dictionary")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Numerical Summary (`df.describe()`)")
        num_cols = [c for c in meta["numerical"] if c != "Id"]
        st.dataframe(df[num_cols].describe().T.round(2), width="stretch", height=380)

    with c2:
        st.markdown(f"#### Categorical Cardinality ({len(meta['categorical'])} Columns)")
        card_df = pd.DataFrame([
            {
                "Feature": c,
                "Unique Categories": int(df[c].nunique(dropna=True)),
                "Missing": int(df[c].isna().sum()),
                "Most Frequent": str(df[c].mode().iloc[0]) if not df[c].mode().empty else "N/A",
            }
            for c in meta["categorical"]
        ]).sort_values("Unique Categories", ascending=False)
        st.dataframe(card_df, width="stretch", hide_index=True, height=380)

    profile_html = BASE_DIR / "House_Prediction.html"
    if profile_html.is_file():
        st.info(
            f"Full `ydata_profiling` report is available locally at `{profile_html.name}` "
            f"({profile_html.stat().st_size / (1024 * 1024):.1f} MB)."
        )


def main() -> None:
    """Render the Streamlit House Price Prediction EDA dashboard."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    if not DATA_PATH.is_file():
        st.error(f"Dataset not found at `{DATA_PATH}`.")
        return

    raw_df = load_dataset(DATA_PATH)
    meta = classify_features(raw_df)
    filtered_df = render_sidebar(raw_df)
    render_hero_and_kpis(raw_df, filtered_df, meta)

    if filtered_df.empty:
        st.warning("No records match the current sidebar filters. Adjust your filter selection.")
        return

    tab_miss, tab_num, tab_cat, tab_summary = st.tabs([
        "📊 Dataset & Missingness",
        "📈 Numerical, Temporal & Log",
        "🏷️ Categorical & Correlations",
        "📄 Summary & Cardinality",
    ])

    with tab_miss:
        render_missingness_tab(filtered_df, meta)
    with tab_num:
        render_numerical_tab(filtered_df, meta)
    with tab_cat:
        render_categorical_tab(filtered_df, meta)
    with tab_summary:
        render_summary_tab(filtered_df, meta)


if __name__ == "__main__":
    main()
