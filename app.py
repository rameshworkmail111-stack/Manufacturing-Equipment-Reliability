from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page & Project Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Manufacturing Reliability | Team HUB-05",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

TEAM_INFO = {
    "project_name": "Manufacturing Reliability",
    "use_case": "UC03 · Equipment Inspection Early Warning",
    "team_id": "HUB-05",
    "members": [
        {
            "no": 1,
            "name": "Kondaveti Tejaswanth",
            "sections": "§1–2 · Data Load, Profiling, Cleaning & Eligibility",
        },
        {
            "no": 2,
            "name": "K. Bonishira Akshaya",
            "sections": "§3, §5, §5b · Features, Split, Models, Downtime & Uncertainty",
        },
        {
            "no": 3,
            "name": "Chindanur Nakul Sriraj",
            "sections": "§4, §6 · Evidence Ablation & Operating Groups",
        },
        {
            "no": 4,
            "name": "Valle Ramesh",
            "sections": "§7–10 · Ranked Queue, Error Analysis, Prototype & Report",
        },
    ],
}

COST_ASSUMPTIONS = {
    "Inspection Capacity (CAP)": "10% of eligible observations",
    "Missed Stop Cost (C_MISS)": "100 units",
    "False Alert Cost (C_FALSE)": "5 units",
    "Inspection Cost (C_INSP)": "1 unit",
}

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f3460 100%);
        color: #f8fafc;
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid #334155;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.14);
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.65rem;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-team { background: #2563eb; color: #ffffff; }
    .badge-proj { background: #0d9488; color: #ffffff; }
    .badge-defer { background: #d97706; color: #ffffff; }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0.1rem 0 0.25rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.95rem;
        margin: 0 0 0.85rem 0;
    }
    .team-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
        padding-top: 0.75rem;
        font-size: 0.84rem;
        color: #e2e8f0;
    }
    .team-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 6px;
        padding: 0.22rem 0.55rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    .member-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.6rem;
    }
    .note-box {
        background: #fffbeb;
        border-left: 4px solid #d97706;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        font-size: 0.9rem;
        color: #78350f;
        margin: 0.75rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


@st.cache_data
def load_readiness() -> pd.DataFrame:
    df = pd.read_csv(OUT / "readiness_record.csv")
    df.columns = ["Metric", "Value"]
    return df


@st.cache_data
def load_cleaned_summary() -> dict:
    df = pd.read_csv(
        OUT / "cleaned_observations.csv.gz",
        usecols=["status", "plant", "family", "ts", "y"],
        low_memory=False,
    )
    status_counts = df["status"].value_counts().to_dict()
    valid_ts = df["ts"].dropna()
    by_plant = (
        df[df["status"] != "unresolved"]
        .groupby("plant", dropna=True)
        .agg(observations=("y", "size"), stop_rate=("y", "mean"))
        .reset_index()
        .sort_values("plant")
    )
    by_family = (
        df[df["status"] != "unresolved"]
        .groupby("family", dropna=True)
        .agg(observations=("y", "size"), stop_rate=("y", "mean"))
        .reset_index()
        .sort_values("family")
    )
    return {
        "total_reconciled": int(len(df)),
        "status_counts": status_counts,
        "min_date": str(valid_ts.min()),
        "max_date": str(valid_ts.max()),
        "by_plant": by_plant,
        "by_family": by_family,
    }


@st.cache_data
def load_sponsor_report() -> str:
    return (ROOT / "Sponsor_Report.md").read_text(encoding="utf-8")


@st.cache_resource
def load_numpy_models() -> dict:
    """Extract imputer, scaler, and linear weights into pure NumPy for version-safe inference."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fm = joblib.load(OUT / "models" / "failure_model.pkl")
        dm = joblib.load(OUT / "models" / "downtime_model.pkl")

    def extract_linear_pipeline(pipe):
        steps = list(pipe.named_steps.values())
        imp, sc, est = steps[0], steps[1], steps[2]
        coef = np.asarray(est.coef_, dtype=float).ravel()
        intercept = float(np.asarray(est.intercept_, dtype=float).ravel()[0])
        return {
            "features": list(pipe.feature_names_in_),
            "medians": np.asarray(imp.statistics_, dtype=float),
            "means": np.asarray(sc.mean_, dtype=float),
            "scales": np.asarray(sc.scale_, dtype=float),
            "coef": coef,
            "intercept": intercept,
        }

    return {
        "failure": extract_linear_pipeline(fm),
        "downtime": extract_linear_pipeline(dm),
    }


def predict_numpy(model_dict: dict, row_values: dict, is_classifier: bool = False):
    feats = model_dict["features"]
    x = np.array([row_values.get(f, np.nan) for f in feats], dtype=float)
    x_imp = np.where(np.isnan(x), model_dict["medians"], x)
    x_scaled = (x_imp - model_dict["means"]) / model_dict["scales"]
    contrib = x_scaled * model_dict["coef"]
    logit = float(np.sum(contrib) + model_dict["intercept"])
    if is_classifier:
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))))
        return prob, contrib, feats
    return max(0.0, logit), contrib, feats


def render_kpi(col, label: str, value: str, sub: str = ""):
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Load Core Datasets
# ---------------------------------------------------------------------------
readiness_df = load_readiness()
strategy_df = load_csv("strategy_comparison_test.csv")
model_val_df = load_csv("model_comparison_validation.csv")
ablation_df = load_csv("evidence_ablation_validation.csv")
downtime_val_df = load_csv("downtime_model_comparison_validation.csv")
downtime_df = load_csv("downtime_model_comparison_test.csv")
groups_df = load_csv("operating_groups.csv")
segment_df = load_csv("error_by_segment.csv")
queue_df = load_csv("inspection_queue_test_period.csv")
scored_df = load_csv("scored_test_observations.csv")
missed_df = load_csv("worst_missed_stops.csv")
unresolved_df = load_csv("unresolved_investigation_table.csv")
audit_df = load_csv("reconciliation_audit_table.csv")
cleaned_summary = load_cleaned_summary()
models_np = load_numpy_models()
ready_map = dict(zip(readiness_df["Metric"], readiness_df["Value"]))

# ---------------------------------------------------------------------------
# Sidebar: Project & Team HUB-05 Details
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### ⚙️ {TEAM_INFO['project_name']}")
    st.caption(TEAM_INFO["use_case"])
    st.info(f"**Team ID:** `{TEAM_INFO['team_id']}`  \n**Release Decision:** `DEFER`")

    st.markdown("#### Team Members")
    for m in TEAM_INFO["members"]:
        st.markdown(
            f"**{m['no']}. {m['name']}**  \n"
            f"<span style='font-size:0.8rem;color:#64748b;'>{m['sections']}</span>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Cost & Capacity Assumptions")
    for k, v in COST_ASSUMPTIONS.items():
        st.markdown(f"- **{k}:** {v}")

    st.divider()
    st.markdown("#### Dataset Snapshot")
    st.markdown(
        f"- **Raw Delivered:** 500,000 objects\n"
        f"- **Reconciled Rows:** {cleaned_summary['total_reconciled']:,}\n"
        f"- **Date Span:** {cleaned_summary['min_date']} → {cleaned_summary['max_date']}\n"
        f"- **Test Window:** {scored_df['ts'].min()} → {scored_df['ts'].max()}"
    )

# ---------------------------------------------------------------------------
# Hero Header Banner
# ---------------------------------------------------------------------------
member_pills = "".join(
    f"<span class='team-pill'><b>{m['no']}.</b> {m['name']}</span>"
    for m in TEAM_INFO["members"]
)
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badges">
            <span class="badge badge-team">TEAM ID: {TEAM_INFO['team_id']}</span>
            <span class="badge badge-proj">PROJECT: {TEAM_INFO['project_name'].upper()}</span>
            <span class="badge badge-defer">RECOMMENDATION: DEFER</span>
        </div>
        <div class="hero-title">{TEAM_INFO['project_name']} — Inspection Early Warning Dashboard</div>
        <div class="hero-sub">
            24-hour unplanned stop risk scoring, expected downtime forecasting, evidence ablation & planner inspection queue
        </div>
        <div class="team-strip">
            <span style="font-weight:700;align-self:center;margin-right:4px;">Team {TEAM_INFO['team_id']}:</span>
            {member_pills}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_queue, tab_models, tab_groups, tab_sim, tab_team = st.tabs(
    [
        "📊 Executive Overview",
        "🛠️ Inspection Queue",
        "🧪 Models & Ablation",
        "🏭 Operating Groups & Errors",
        "🎛️ Live Risk Simulator",
        "👥 Team HUB-05 & Report",
    ]
)

# ===========================================================================
# TAB 1: Executive Overview
# ===========================================================================
with tab_overview:
    st.subheader("Executive Reliability & Readiness Summary")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    collapsed_cnt = int((audit_df["audit_type"] == "collapsed_redelivery").sum())
    render_kpi(c1, "Delivered Objects", "500,000", f"{collapsed_cnt:,} exact re-deliveries collapsed")
    render_kpi(
        c2,
        "Eligible (Full)",
        f"{cleaned_summary['status_counts'].get('eligible', 0):,}",
        f"+{cleaned_summary['status_counts'].get('eligible_missing_evidence', 0):,} missing evidence",
    )
    render_kpi(c3, "Test Eligible", f"{len(scored_df):,}", f"{scored_df['ts'].min()} → {scored_df['ts'].max()}")
    render_kpi(c4, "Inspection Queue", f"{len(queue_df):,}", f"{len(queue_df)/len(scored_df):.1%} used (≤10% cap, p≥5.71%)")
    uncertain_cnt = int(queue_df["state"].str.contains("UNCERTAIN", na=False).sum())
    render_kpi(c5, "Flagged UNCERTAIN", f"{uncertain_cnt:,}", f"{uncertain_cnt / len(queue_df):.1%} of queue")
    render_kpi(c6, "Test ROC-AUC", str(ready_map.get("Test ROC-AUC", "—")), f"Unseen equip: {ready_map.get('Unseen-equipment ROC-AUC', '—')}")

    st.markdown(
        f"""
        <div class="note-box">
            <b>Why DEFER?</b> On labelled test observations, the Logistic Regression queue achieves cost
            <b>{int(float(ready_map.get('Test cost · model (labelled)', 0))):,}</b> vs
            <b>{int(float(ready_map.get('Test cost · best rule', 0))):,}</b> for the vibration rule (-0.1%).
            Evaluating the actual operational queue on known outcomes gives
            <b>{int(float(ready_map.get('Test cost · op queue (known)', 0))):,}</b> (with {ready_map.get('Selected with unknown outcome', 0)} selected rows having unknown outcomes).
            This does not clear the 2% pilot-release bar. Data is simulated; results do not prove inspections prevent stops.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        st.markdown("#### Held-Out Test Cost by Strategy (Lower is Better)")
        strat_plot = strategy_df.sort_values("total_cost", ascending=False).copy()
        strat_plot["highlight"] = strat_plot["model"].apply(
            lambda m: "Selected Model" if "Logistic" in m else "Baseline / Rule"
        )
        fig_cost = px.bar(
            strat_plot,
            x="total_cost",
            y="model",
            orientation="h",
            color="highlight",
            text="total_cost",
            color_discrete_map={"Selected Model": "#2563eb", "Baseline / Rule": "#94a3b8"},
            labels={"total_cost": "Simulated Total Cost", "model": ""},
        )
        fig_cost.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_cost.update_layout(
            height=360,
            margin=dict(l=10, r=60, t=20, b=20),
            legend_title_text="",
            xaxis=dict(range=[0, strat_plot["total_cost"].max() * 1.15]),
        )
        st.plotly_chart(fig_cost, width="stretch")

    with col_right:
        st.markdown("#### Data Reconciliation Breakdown")
        recon_df = pd.DataFrame(
            [
                {"Category": "Eligible (complete)", "Count": cleaned_summary["status_counts"].get("eligible", 0)},
                {
                    "Category": "Eligible (missing evidence)",
                    "Count": cleaned_summary["status_counts"].get("eligible_missing_evidence", 0),
                },
                {"Category": "Unresolved (investigation)", "Count": cleaned_summary["status_counts"].get("unresolved", 0)},
                {"Category": "Re-deliveries collapsed", "Count": 500000 - cleaned_summary["total_reconciled"]},
            ]
        )
        fig_recon = px.pie(
            recon_df,
            names="Category",
            values="Count",
            hole=0.45,
            color_discrete_sequence=["#0d9488", "#3b82f6", "#f59e0b", "#64748b"],
        )
        fig_recon.update_traces(textinfo="percent+value")
        fig_recon.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_recon, width="stretch")

    col_p, col_f, col_r = st.columns([1, 1, 1.2])
    with col_p:
        st.markdown("#### Eligible Observations by Plant")
        fig_plant = px.bar(
            cleaned_summary["by_plant"],
            x="plant",
            y="observations",
            color="stop_rate",
            color_continuous_scale="YlOrRd",
            labels={"observations": "Observations", "plant": "Plant", "stop_rate": "Stop Rate"},
        )
        fig_plant.update_layout(height=300, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_plant, width="stretch")

    with col_f:
        st.markdown("#### Eligible Observations by Family")
        fig_fam = px.bar(
            cleaned_summary["by_family"],
            x="family",
            y="observations",
            color="stop_rate",
            color_continuous_scale="Blues",
            text="observations",
            labels={"observations": "Observations", "family": "Equipment Family", "stop_rate": "Stop Rate"},
        )
        fig_fam.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_fam.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=15, b=10),
            yaxis=dict(range=[0, cleaned_summary["by_family"]["observations"].max() * 1.18]),
        )
        st.plotly_chart(fig_fam, width="stretch")

    with col_r:
        st.markdown("#### Readiness Record")
        st.dataframe(readiness_df, width="stretch", hide_index=True, height=300)


# ===========================================================================
# TAB 2: Inspection Queue (Interactive Planner View)
# ===========================================================================
with tab_queue:
    st.subheader("Equipment Inspection Queue — Decision Period (10% Capacity)")
    st.caption(
        "Amber-highlighted rows are flagged **UNCERTAIN – review evidence** (missing sensor, malformed image, "
        "ignored instruction note, or model disagreement). Operator notes containing instructions were ignored."
    )

    f1, f2, f3, f4, f5 = st.columns(5)
    plants = sorted(queue_df["plant"].dropna().unique().tolist())
    families = sorted(queue_df["family"].dropna().unique().tolist())
    groups = sorted(queue_df["group_name"].dropna().unique().tolist())
    states = sorted(queue_df["state"].dropna().unique().tolist())

    sel_plants = f1.multiselect("Plant", plants, default=plants)
    sel_families = f2.multiselect("Equipment Family", families, default=families)
    sel_groups = f3.multiselect("Operating Group", groups, default=groups)
    sel_states = f4.multiselect("State", states, default=states)
    min_risk = f5.slider(
        "Min 24h Stop Risk (%)",
        min_value=int(np.floor(queue_df["risk"].min() * 100)),
        max_value=int(np.ceil(queue_df["risk"].max() * 100)),
        value=int(np.floor(queue_df["risk"].min() * 100)),
    )

    search_col1, search_col2 = st.columns([2, 1])
    search_q = search_col1.text_input("Search by Equipment ID, Record ID, or Driver", placeholder="e.g. EQ007954 or vibration")
    max_rows = search_col2.selectbox("Rows to display", [100, 250, 500, 1000, len(queue_df)], index=1)

    q_filt = queue_df[
        queue_df["plant"].isin(sel_plants)
        & queue_df["family"].isin(sel_families)
        & queue_df["group_name"].isin(sel_groups)
        & queue_df["state"].isin(sel_states)
        & (queue_df["risk"] * 100 >= min_risk)
    ].copy()

    if search_q.strip():
        pat = search_q.strip().lower()
        q_filt = q_filt[
            q_filt["equipment_id"].str.lower().str.contains(pat, na=False)
            | q_filt["record_id"].str.lower().str.contains(pat, na=False)
            | q_filt["why"].str.lower().str.contains(pat, na=False)
        ]

    qc1, qc2, qc3, qc4 = st.columns(4)
    render_kpi(qc1, "Filtered Queue Items", f"{len(q_filt):,}", f"of {len(queue_df):,} total")
    mean_risk = f"{q_filt['risk'].mean():.1%}" if len(q_filt) else "—"
    render_kpi(qc2, "Mean 24h Stop Risk", mean_risk, "Filtered selection")
    tot_dt = f"{q_filt['exp_downtime'].sum():,.1f} h" if len(q_filt) else "0.0 h"
    render_kpi(qc3, "Total Expected Downtime", tot_dt, "Risk × conditional hours")
    unc_f = int(q_filt["state"].str.contains("UNCERTAIN", na=False).sum())
    render_kpi(qc4, "Uncertain Items", f"{unc_f:,}", "Require planner review")

    st.download_button(
        label="⬇️ Download Filtered Queue (CSV)",
        data=q_filt.to_csv(index=False).encode("utf-8"),
        file_name="hub05_filtered_inspection_queue.csv",
        mime="text/csv",
    )

    display_df = q_filt.head(max_rows).copy()
    display_df["risk_pct"] = (display_df["risk"] * 100).round(1)
    display_df["interval_10_90"] = display_df.apply(
        lambda r: f"{min(r['dt_lo'], r['dt_hi']):.1f}–{max(r['dt_lo'], r['dt_hi']):.1f} h",
        axis=1,
    )
    display_df["uncertainty_reason"] = display_df["uncertainty_reason"].fillna("")

    display_df["state_display"] = display_df["state"].apply(
        lambda s: f"⚠️ {s}" if "UNCERTAIN" in str(s) else f"✅ {s}"
    )

    show_cols = [
        "rank",
        "record_id",
        "equipment_id",
        "plant",
        "family",
        "ts",
        "risk_pct",
        "exp_downtime",
        "hours_if_stop",
        "interval_10_90",
        "group_name",
        "why",
        "state_display",
        "uncertainty_reason",
    ]
    rename_map = {
        "rank": "Rank",
        "record_id": "Record",
        "equipment_id": "Equipment",
        "plant": "Plant",
        "family": "Family",
        "ts": "Date",
        "risk_pct": "Stop Risk 24h (%)",
        "exp_downtime": "Expected Downtime (h)",
        "hours_if_stop": "Hours if Stop (h)",
        "interval_10_90": "10–90% Range",
        "group_name": "Operating Group",
        "why": "Main Drivers",
        "state_display": "State",
        "uncertainty_reason": "Uncertainty Reason",
    }
    styled_tbl = display_df[show_cols].rename(columns=rename_map)

    st.dataframe(
        styled_tbl,
        width="stretch",
        hide_index=True,
        height=420,
        column_config={
            "Stop Risk 24h (%)": st.column_config.ProgressColumn(
                "Stop Risk 24h (%)",
                format="%.1f%%",
                min_value=0.0,
                max_value=100.0,
            ),
            "Expected Downtime (h)": st.column_config.NumberColumn(format="%.2f h"),
            "Hours if Stop (h)": st.column_config.NumberColumn(format="%.2f h"),
        },
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Risk vs. Expected Downtime (Filtered Queue)")
        if len(q_filt) > 0:
            fig_q = px.scatter(
                q_filt.head(1500),
                x="risk",
                y="exp_downtime",
                color="state",
                hover_data=["record_id", "equipment_id", "plant", "family", "group_name"],
                color_discrete_map={"INSPECT": "#0d9488", "UNCERTAIN – review evidence": "#d97706"},
                labels={"risk": "Predicted 24h Stop Risk", "exp_downtime": "Expected Downtime (h)", "state": "State"},
            )
            fig_q.update_layout(height=340, margin=dict(l=10, r=10, t=15, b=10))
            st.plotly_chart(fig_q, width="stretch")

    with ch2:
        st.markdown("#### Uncertainty Reasons Breakdown")
        unc_reasons = (
            queue_df["uncertainty_reason"]
            .dropna()
            .value_counts()
            .reset_index()
        )
        unc_reasons.columns = ["Reason", "Count"]
        fig_unc = px.bar(
            unc_reasons.sort_values("Count"),
            x="Count",
            y="Reason",
            orientation="h",
            text="Count",
            color_discrete_sequence=["#d97706"],
        )
        fig_unc.update_traces(textposition="outside")
        fig_unc.update_layout(
            height=340,
            margin=dict(l=10, r=40, t=15, b=10),
            xaxis=dict(range=[0, unc_reasons["Count"].max() * 1.18]),
        )
        st.plotly_chart(fig_unc, width="stretch")


# ===========================================================================
# TAB 3: Models & Evidence Ablation
# ===========================================================================
with tab_models:
    st.subheader("Validation Model Benchmarks, Evidence Ablation & Downtime Forecasting")

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown("#### Validation Failure Models — ROC-AUC vs. Cost")
        fig_m = px.bar(
            model_val_df.sort_values("roc_auc"),
            x="roc_auc",
            y="model",
            orientation="h",
            color="total_cost",
            color_continuous_scale="Blues_r",
            text="roc_auc",
            labels={"roc_auc": "Validation ROC-AUC", "model": "", "total_cost": "Val Cost"},
        )
        fig_m.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_m.update_layout(
            height=370,
            margin=dict(l=10, r=50, t=15, b=10),
            xaxis=dict(range=[0.45, 0.74]),
        )
        st.plotly_chart(fig_m, width="stretch")

    with m_col2:
        st.markdown("#### Evidence Ablation Study (Validation)")
        abl_plot = ablation_df.sort_values("roc_auc").copy()
        fig_a = px.bar(
            abl_plot,
            x="roc_auc",
            y="model",
            orientation="h",
            color="pr_auc",
            color_continuous_scale="Teal",
            text="roc_auc",
            labels={"roc_auc": "Validation ROC-AUC", "model": "Evidence Set", "pr_auc": "PR-AUC"},
        )
        fig_a.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_a.update_layout(
            height=370,
            margin=dict(l=10, r=50, t=15, b=10),
            xaxis=dict(range=[0.45, 0.74]),
        )
        st.plotly_chart(fig_a, width="stretch")

    st.markdown("#### Detailed Validation Model Comparison")
    st.dataframe(model_val_df, width="stretch", hide_index=True)

    d_col1, d_col2 = st.columns([1.15, 1])
    with d_col1:
        st.markdown("#### Evidence Ablation Metrics Table (Full Validation Set + Valid-Patch Subset)")
        st.dataframe(ablation_df, width="stretch", hide_index=True)
    with d_col2:
        st.markdown("#### Downtime Selection (Validation) & Held-Out Test Evaluation")
        st.caption("Model selected on validation MAE, then evaluated once on held-out test.")
        st.dataframe(downtime_val_df, width="stretch", hide_index=True)
        st.dataframe(downtime_df, width="stretch", hide_index=True)
        fig_dt = px.bar(
            downtime_df,
            x="model",
            y=["MAE", "RMSE"],
            barmode="group",
            labels={"value": "Error (Hours)", "model": "", "variable": "Metric"},
            color_discrete_sequence=["#2563eb", "#0d9488"],
        )
        fig_dt.update_layout(height=230, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_dt, width="stretch")


# ===========================================================================
# TAB 4: Operating Groups & Error Analysis
# ===========================================================================
with tab_groups:
    st.subheader("Operating Groups, Segment Diagnostics & Unresolved Records")

    g1, g2 = st.columns([1.1, 1])
    with g1:
        st.markdown("#### Operating Group Profiles (K-Means + Unstable Group)")
        st.dataframe(groups_df, width="stretch", hide_index=True)

        fig_grp = px.bar(
            groups_df,
            x="group_name",
            y=["stop_rate", "missing_evidence_share"],
            barmode="group",
            labels={"value": "Share / Rate", "group_name": "Operating Group", "variable": "Metric"},
            color_discrete_sequence=["#dc2626", "#f59e0b"],
        )
        fig_grp.update_layout(height=300, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_grp, width="stretch")

    with g2:
        st.markdown("#### Test ROC-AUC by Plant, Family, Status & Group")
        fig_seg = px.bar(
            segment_df.sort_values("roc_auc"),
            x="roc_auc",
            y="segment",
            orientation="h",
            color="stop_rate",
            color_continuous_scale="RdYlGn_r",
            text="roc_auc",
            labels={"roc_auc": "Test ROC-AUC", "segment": "", "stop_rate": "Stop Rate"},
        )
        fig_seg.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_seg.update_layout(
            height=450,
            margin=dict(l=10, r=45, t=15, b=10),
            xaxis=dict(range=[0.5, 0.76]),
        )
        st.plotly_chart(fig_seg, width="stretch")

    st.divider()
    e1, e2 = st.columns(2)

    with e1:
        st.markdown("#### Worst Missed Stops (Outside 10% Inspection Cap)")
        st.dataframe(missed_df.head(50), width="stretch", hide_index=True, height=320)

    with e2:
        st.markdown("#### Unresolved Records & Reconciliation Audit")
        audit_counts = audit_df["audit_type"].value_counts().reset_index()
        audit_counts.columns = ["Audit Type", "Records"]
        unres_counts = unresolved_df["unresolved_reason"].value_counts().reset_index()
        unres_counts.columns = ["Reason", "Records"]
        fig_unres = px.bar(
            unres_counts.sort_values("Records"),
            x="Records",
            y="Reason",
            orientation="h",
            text="Records",
            color_discrete_sequence=["#64748b"],
        )
        fig_unres.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_unres.update_layout(
            height=220,
            margin=dict(l=10, r=50, t=10, b=10),
            xaxis=dict(range=[0, unres_counts["Records"].max() * 1.18]),
        )
        st.plotly_chart(fig_unres, width="stretch")
        st.dataframe(audit_counts, width="stretch", hide_index=True)
        st.dataframe(unresolved_df.head(50), width="stretch", hide_index=True, height=180)


# ===========================================================================
# TAB 5: Live Risk & Downtime Simulator
# ===========================================================================
with tab_sim:
    st.subheader("Live 24h Stop Risk & Downtime Simulator")
    st.caption(
        "Runs live inference directly on the trained `failure_model.pkl` (Logistic Regression) and "
        "`downtime_model.pkl` (Linear Regression) pipelines saved by Team HUB-05."
    )

    fail_m = models_np["failure"]
    dt_m = models_np["downtime"]
    med_map = dict(zip(fail_m["features"], fail_m["medians"]))

    preset_mode = st.radio(
        "Preset operating scenario",
        ["Typical Baseline (Medians)", "High-Vibration Alert", "Thermal & History Spike"],
        horizontal=True,
    )

    if preset_mode == "High-Vibration Alert":
        def_temp, def_vib, def_press, def_load = 74.0, 4.4, 5.7, 68.0
        def_prev_stop, def_stops5, def_has_patch = 1, 2, 1
    elif preset_mode == "Thermal & History Spike":
        def_temp, def_vib, def_press, def_load = 81.5, 3.9, 5.4, 78.0
        def_prev_stop, def_stops5, def_has_patch = 1, 3, 1
    else:
        def_temp = float(round(med_map["temperature_c_lag1"], 1))
        def_vib = float(round(med_map["vibration_mm_s"], 2))
        def_press = float(round(med_map["pressure_bar"], 2))
        def_load = float(round(med_map["load_pct"], 1))
        def_prev_stop, def_stops5, def_has_patch = 0, 1, 0

    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        st.markdown("**Current Sensor Telemetry**")
        temperature_c = st.slider("Temperature (°C)", 40.0, 100.0, def_temp, 0.5)
        vibration_mm_s = st.slider("Vibration (mm/s)", 0.5, 7.0, def_vib, 0.05)
        pressure_bar = st.slider("Pressure (bar)", 3.5, 9.0, def_press, 0.05)
        load_pct = st.slider("Load (%)", 20.0, 100.0, def_load, 0.5)
        operating_hours = st.number_input("Operating Hours", 0, 15000, int(med_map["operating_hours"]), 100)

    with s_col2:
        st.markdown("**Recent Trend & Stop History**")
        temp_delta = st.slider("Temp change vs last reading (°C)", -15.0, 20.0, 0.5 if preset_mode != "Typical Baseline (Medians)" else 0.2, 0.5)
        vib_delta = st.slider("Vibration change vs last reading (mm/s)", -2.0, 2.5, 0.35 if preset_mode != "Typical Baseline (Medians)" else 0.02, 0.05)
        prev_stop = st.selectbox("Stop in previous window?", [0, 1], index=def_prev_stop)
        stops_last5 = st.slider("Stops in last 5 windows", 0, 5, def_stops5)
        hours_since_prev = st.slider("Hours since previous observation", 1.0, 72.0, 24.0, 1.0)

    with s_col3:
        st.markdown("**Data Quality & Inspection Patch**")
        n_missing = st.slider("Missing sensor count", 0, 4, 0)
        dow = st.slider("Day of week (0=Mon .. 6=Sun)", 0, 6, 3)
        has_patch = st.selectbox("Inspection image patch available?", [0, 1], index=def_has_patch)
        patch_mean = st.slider("Image patch mean intensity", 100.0, 175.0, float(round(med_map["patch_mean"], 1)), 0.5, disabled=(has_patch == 0))
        patch_grad = st.slider("Image patch edge gradient", 40.0, 75.0, float(round(med_map["patch_grad"], 1)), 0.5, disabled=(has_patch == 0))

    # Construct the exact 31 features expected by the pipelines
    sim_row = dict(med_map)
    sim_row.update(
        {
            "vibration_mm_s": vibration_mm_s,
            "pressure_bar": pressure_bar,
            "load_pct": load_pct,
            "operating_hours": float(operating_hours),
            "n_missing": float(n_missing),
            "temperature_c_lag1": temperature_c - temp_delta,
            "temperature_c_diff1": temp_delta,
            "temperature_c_roll3": temperature_c - 0.5 * temp_delta,
            "temperature_c_dev": temperature_c - med_map["temperature_c_lag1"],
            "vibration_mm_s_lag1": vibration_mm_s - vib_delta,
            "vibration_mm_s_diff1": vib_delta,
            "vibration_mm_s_roll3": vibration_mm_s - 0.5 * vib_delta,
            "vibration_mm_s_dev": vibration_mm_s - med_map["vibration_mm_s"],
            "pressure_bar_lag1": pressure_bar,
            "pressure_bar_diff1": 0.0,
            "pressure_bar_roll3": pressure_bar,
            "pressure_bar_dev": pressure_bar - med_map["pressure_bar"],
            "load_pct_lag1": load_pct,
            "load_pct_diff1": 0.0,
            "load_pct_roll3": load_pct,
            "load_pct_dev": load_pct - med_map["load_pct"],
            "prev_stop": float(prev_stop),
            "stops_last5": float(stops_last5),
            "hours_since_prev": float(hours_since_prev),
            "dow": float(dow),
            "has_patch": float(has_patch),
            "patch_mean": float(patch_mean) if has_patch else med_map["patch_mean"],
            "patch_grad": float(patch_grad) if has_patch else med_map["patch_grad"],
        }
    )

    pred_risk, contrib, feat_names = predict_numpy(fail_m, sim_row, is_classifier=True)
    pred_hrs_if_stop, _, _ = predict_numpy(dt_m, sim_row, is_classifier=False)
    pred_exp_dt = pred_risk * pred_hrs_if_stop

    cutoff_risk = float(queue_df["risk"].min())
    rec_action = "INSPECT (Above 10% Queue Cutoff)" if pred_risk >= cutoff_risk else "MONITOR (Below 10% Cutoff)"
    if n_missing > 0:
        rec_action += " · UNCERTAIN (Missing Sensor)"

    st.divider()
    r1, r2, r3, r4 = st.columns(4)
    render_kpi(r1, "Predicted 24h Stop Risk", f"{pred_risk:.1%}", f"Queue 10% cutoff: {cutoff_risk:.1%}")
    render_kpi(r2, "Expected Downtime", f"{pred_exp_dt:.2f} h", "Risk × conditional hours")
    render_kpi(r3, "Hours If Stop Occurs", f"{pred_hrs_if_stop:.2f} h", "Linear Regression estimate")
    render_kpi(r4, "Queue Recommendation", "INSPECT" if pred_risk >= cutoff_risk else "MONITOR", rec_action)

    contrib_df = (
        pd.DataFrame({"Feature": feat_names, "Logit Contribution": contrib})
        .assign(abs_c=lambda d: d["Logit Contribution"].abs())
        .sort_values("abs_c", ascending=False)
        .head(10)
        .sort_values("Logit Contribution")
    )
    fig_c = px.bar(
        contrib_df,
        x="Logit Contribution",
        y="Feature",
        orientation="h",
        color="Logit Contribution",
        color_continuous_scale=["#0d9488", "#e2e8f0", "#dc2626"],
        title="Top 10 Feature Contributions to Predicted Stop Risk (Log-Odds Space)",
    )
    fig_c.update_layout(height=340, margin=dict(l=10, r=20, t=40, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_c, width="stretch")


# ===========================================================================
# TAB 6: Team HUB-05, Diagnostic Figures & Sponsor Report
# ===========================================================================
with tab_team:
    st.subheader(f"Project: {TEAM_INFO['project_name']} · Team {TEAM_INFO['team_id']}")

    t_left, t_right = st.columns([1, 1.35])
    with t_left:
        st.markdown("#### Team Roster & Workstream Ownership")
        st.markdown(f"**Team ID:** `{TEAM_INFO['team_id']}`  \n**Project Name:** `{TEAM_INFO['project_name']}`")
        for m in TEAM_INFO["members"]:
            st.markdown(
                f"""
                <div class="member-card">
                    <b>{m['no']}. {m['name']}</b><br>
                    <span style="font-size:0.85rem;color:#475569;">{m['sections']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with t_right:
        st.markdown("#### Sponsor Report (`Sponsor_Report.md`)")
        st.markdown(load_sponsor_report())

    st.divider()
    st.markdown("#### Notebook Diagnostic Figures (`outputs/figs/`)")
    fig_files = sorted((OUT / "figs").glob("*.png"))
    if fig_files:
        fig_cols = st.columns(2)
        for idx, img_path in enumerate(fig_files):
            with fig_cols[idx % 2]:
                st.image(str(img_path), caption=img_path.name, width="stretch")
