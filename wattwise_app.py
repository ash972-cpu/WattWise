"""
WattWise: Smart Energy Anomaly Detection & Bill Optimizer for Campuses and SMEs
AKTU BCS-754 Startup & Entrepreneurial Activity Prototype
Authors: Ashish Kumar Mishra & Kotish Trivedi | CSE (Data Science), BBDITM Lucknow
"""

import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import precision_score, recall_score, f1_score

# ---------------------------------------------------------------------------
# PAGE CONFIG & CUSTOM CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WattWise | Smart Energy Anomaly Detection & Bill Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
      }
      section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
      }
      .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #0f172a 60%, #064e3b 100%);
        border: 1px solid rgba(96, 165, 250, 0.25);
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 18px;
      }
      .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
      }
      .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
      }
      .kpi-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
      }
      .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 6px;
      }
      .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
      }
      .kpi-delta {
        font-size: 0.80rem;
        margin-top: 6px;
      }
      .wa-phone {
        background: #0b141a;
        border: 1px solid #233138;
        border-radius: 16px;
        padding: 16px;
        max-width: 440px;
      }
      .wa-header {
        display: flex;
        align-items: center;
        gap: 10px;
        border-bottom: 1px solid #233138;
        padding-bottom: 10px;
        margin-bottom: 12px;
      }
      .wa-badge {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: #10b981;
        color: #052e16;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
      }
      .wa-bubble {
        background: #1f2c34;
        border-left: 4px solid #ef4444;
        border-radius: 10px;
        padding: 12px 14px;
        font-size: 0.90rem;
        line-height: 1.45;
        color: #e9edef;
      }
      .wa-time {
        text-align: right;
        font-size: 0.72rem;
        color: #8696a0;
        margin-top: 6px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 1. SYNTHETIC INDIAN CAMPUS LOAD SIMULATOR (30 DAYS = 720 HOURLY INTERVALS)
# ---------------------------------------------------------------------------
@st.cache_data
def generate_campus_dataset(days: int = 30, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic 30-day Indian academic block smart-meter dataset (IST)
    with weekday lecture peaks (08:30-17:00), low overnight baseloads, weekend
    reductions, 24 labeled synthetic faults (overnight HVAC leaks & afternoon
    compressor surges), and 3 transient sensor dropouts for imputation testing.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-11-01 00:00:00", periods=days * 24, freq="h")
    hours = timestamps.hour.values
    dow = timestamps.dayofweek.values
    is_weekend = (dow >= 5).astype(int)

    # Smooth diurnal Indian campus load profile (kW)
    base_curve = (
        17.5
        + 52.0 * np.exp(-0.5 * ((hours - 12.2) / 3.1) ** 2)
        - 16.0 * is_weekend * np.exp(-0.5 * ((hours - 12.5) / 3.5) ** 2)
    )
    noise = rng.normal(0.0, 1.35, size=len(timestamps))
    actual_kw = np.clip(base_curve + noise, 10.0, None)
    true_fault = np.zeros(len(timestamps), dtype=int)
    fault_type = np.array(["Normal"] * len(timestamps), dtype=object)

    # Inject 24 realistic labeled faults across the 30 days
    # 12 overnight HVAC/lighting leaks (02:00-03:00) + 12 afternoon compressor surges (14:00)
    overnight_days = [1, 3, 6, 9, 12, 14, 17, 19, 22, 24, 27, 29]
    surge_days = [0, 4, 7, 10, 13, 15, 18, 20, 23, 25, 28, 29]

    for d in overnight_days:
        idx = d * 24 + 2  # 02:00 IST
        if idx < len(actual_kw):
            actual_kw[idx] += rng.uniform(17.5, 22.0)
            true_fault[idx] = 1
            fault_type[idx] = "Overnight HVAC Waste"

    for d in surge_days:
        idx = d * 24 + 14  # 14:00 IST
        if idx < len(actual_kw):
            actual_kw[idx] += rng.uniform(20.0, 25.0)
            true_fault[idx] = 1
            fault_type[idx] = "Equipment / Compressor Surge"

    # Simulate 3 short sensor dropouts (NaN) to demonstrate gap imputation
    dropout_indices = [55, 210, 480]
    for idx in dropout_indices:
        if idx < len(actual_kw) and true_fault[idx] == 0:
            actual_kw[idx] = np.nan

    power_factor = np.clip(rng.normal(0.92, 0.025, size=len(timestamps)), 0.80, 0.99)
    # Lower power factor slightly during compressor surges
    power_factor = np.where(fault_type == "Equipment / Compressor Surge", power_factor - 0.08, power_factor)
    apparent_kva = actual_kw / power_factor

    df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "block_name": "Academic Block B",
            "actual_kw": np.round(actual_kw, 2),
            "apparent_kva": np.round(apparent_kva, 2),
            "power_factor": np.round(power_factor, 3),
            "true_fault": true_fault,
            "fault_label": fault_type,
        }
    )
    return df


# ---------------------------------------------------------------------------
# 2. ETL, BASELINE FORECASTING & ISOLATION FOREST ANOMALY ENGINE
# ---------------------------------------------------------------------------
def run_wattwise_pipeline(
    raw_df: pd.DataFrame,
    base_tariff: float = 8.50,
    tod_surcharge_pct: float = 15.0,
    contamination: float = 0.04,
    co2_factor: float = 0.71,
):
    t0 = time.perf_counter()
    df = raw_df.copy()

    # Schema normalization & IST timestamp sorting
    df["timestamp_ist"] = pd.to_datetime(df["timestamp_ist"])
    df = df.sort_values("timestamp_ist").drop_duplicates(subset=["timestamp_ist"]).reset_index(drop=True)

    # Count & impute transient gaps up to 3 hours
    missing_before = int(df["actual_kw"].isna().sum())
    df["actual_kw"] = df["actual_kw"].interpolate(method="linear", limit=3).bfill().ffill()
    if "power_factor" not in df.columns:
        df["power_factor"] = 0.92
    df["power_factor"] = df["power_factor"].interpolate(method="linear", limit=3).fillna(0.92)
    if "apparent_kva" not in df.columns:
        df["apparent_kva"] = df["actual_kw"] / df["power_factor"]
    df["apparent_kva"] = df["apparent_kva"].interpolate(method="linear", limit=3).bfill().ffill()

    # Cyclical Feature Engineering (sin/cos of hour/24 + Fourier harmonics + weekend)
    df["hour"] = df["timestamp_ist"].dt.hour
    df["dayofweek"] = df["timestamp_ist"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["h_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["h_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    # Calendar-aware baseline load forecaster (Fourier Ridge — fast & dependency-free)
    harmonics = []
    for k in (1, 2, 3, 4):
        harmonics.append(np.sin(2 * np.pi * k * df["hour"] / 24.0))
        harmonics.append(np.cos(2 * np.pi * k * df["hour"] / 24.0))
        harmonics.append(df["is_weekend"] * np.sin(2 * np.pi * k * df["hour"] / 24.0))
        harmonics.append(df["is_weekend"] * np.cos(2 * np.pi * k * df["hour"] / 24.0))
    X_base = np.column_stack(harmonics + [df["is_weekend"].values])

    # Fit robust baseline using median-trimmed points so anomalies don't skew baseline
    q90 = df.groupby(["hour", "is_weekend"])["actual_kw"].transform(lambda s: s.quantile(0.88))
    clean_mask = df["actual_kw"] <= q90
    forecaster = Ridge(alpha=1.0)
    forecaster.fit(X_base[clean_mask], df.loc[clean_mask, "actual_kw"])
    df["expected_kw"] = np.round(np.clip(forecaster.predict(X_base), 8.0, None), 2)
    df["residual_kw"] = np.round(df["actual_kw"] - df["expected_kw"], 2)

    # Unsupervised Anomaly Detection — Isolation Forest (exact report hyperparameters)
    X_iso = df[["actual_kw", "residual_kw", "h_sin", "h_cos"]]
    clf = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    raw_flag = clf.fit_predict(X_iso)  # -1 = anomaly
    df["anomaly_score"] = np.round(clf.decision_function(X_iso), 4)

    # Flag only positive excess-load anomalies (wastage / surges)
    df["is_anomaly"] = ((raw_flag == -1) & (df["residual_kw"] > 6.0)).astype(int)

    # Severity classification
    def classify_severity(row):
        if row["is_anomaly"] == 0:
            return "Normal"
        if row["residual_kw"] >= 18.0 or (17 <= row["hour"] <= 22 and row["residual_kw"] >= 12.0):
            return "Critical"
        if row["residual_kw"] >= 12.0:
            return "High"
        return "Warning"

    df["severity"] = df.apply(classify_severity, axis=1)

    # UPERC Time-of-Day Tariff Engine (17:00-22:00 Peak Surcharge)
    df["is_peak_tod"] = ((df["hour"] >= 17) & (df["hour"] <= 22)).astype(int)
    tod_mult = np.where(df["is_peak_tod"] == 1, 1.0 + (tod_surcharge_pct / 100.0), 1.0)
    df["effective_rate_inr"] = np.round(base_tariff * tod_mult, 2)
    df["total_cost_inr"] = np.round(df["actual_kw"] * df["effective_rate_inr"], 2)

    excess_kwh = np.maximum(df["residual_kw"], 0.0)
    df["excess_kwh"] = np.where(df["is_anomaly"] == 1, excess_kwh, 0.0)
    df["est_loss_inr"] = np.round(df["excess_kwh"] * df["effective_rate_inr"], 2)
    df["avoidable_co2_kg"] = np.round(df["excess_kwh"] * co2_factor, 2)

    # Human-readable cause hint
    def infer_cause(row):
        if row["is_anomaly"] == 0:
            return "Normal Operation"
        if row["hour"] < 6 or row["hour"] >= 22:
            return "Idle Overnight HVAC / Lighting Left ON"
        if 17 <= row["hour"] <= 22:
            return "Peak-Hour ToD Tariff Overrun"
        return "Abnormal Equipment / Compressor Surge"

    df["suspected_cause"] = df.apply(infer_cause, axis=1)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return df, missing_before, latency_ms


# ---------------------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ WattWise Control Panel")
    st.caption("UPERC Tariff & ML Configuration")

    data_mode = st.radio(
        "Telemetry Data Source",
        ["30-Day Simulated Campus Dataset", "Upload Smart-Meter CSV"],
        index=0,
    )

    uploaded_df = None
    if data_mode == "Upload Smart-Meter CSV":
        up = st.file_uploader("Upload CSV (`timestamp_ist`, `actual_kw`)", type=["csv"])
        if up is not None:
            try:
                uploaded_df = pd.read_csv(up)
                if not {"timestamp_ist", "actual_kw"}.issubset(uploaded_df.columns):
                    st.error("CSV must contain `timestamp_ist` and `actual_kw` columns.")
                    uploaded_df = None
                else:
                    st.success(f"Loaded {len(uploaded_df)} interval rows.")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    st.divider()
    base_tariff = st.slider("Base Energy Rate (₹ / kWh)", 5.0, 14.0, 8.50, 0.25)
    tod_surcharge = st.slider("ToD Peak Surcharge 17:00–22:00 (%)", 0, 30, 15, 1)
    sanctioned_kva = st.number_input("Sanctioned Demand Limit (kVA)", min_value=50, max_value=500, value=100, step=10)
    contamination = st.slider("Isolation Forest Contamination", 0.01, 0.10, 0.04, 0.005)
    co2_factor = st.number_input("CEA Grid Factor (kg CO₂/kWh)", value=0.71, step=0.01, format="%.2f")

    st.divider()
    st.caption("AKTU BCS-754 | CSE (Data Science)\nBBDITM, Lucknow (2026–27)")

# Load & run pipeline
source_df = uploaded_df if uploaded_df is not None else generate_campus_dataset()
df, missing_imputed, latency_ms = run_wattwise_pipeline(
    source_df,
    base_tariff=base_tariff,
    tod_surcharge_pct=tod_surcharge,
    contamination=contamination,
    co2_factor=co2_factor,
)
anomalies_df = df[df["is_anomaly"] == 1].copy()

# ---------------------------------------------------------------------------
# HERO HEADER & KPI ROW
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-title">⚡ WattWise — Smart Energy Anomaly Detection &amp; Bill Optimizer</div>
      <p class="hero-sub">
        Hardware-agnostic ML telemetry analytics for Indian Campuses &amp; SMEs &nbsp;|&nbsp;
        Prophet/Harmonic Baseline + Isolation Forest + UPERC Time-of-Day Tariff Engine
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

total_kwh = df["actual_kw"].sum()
total_bill = df["total_cost_inr"].sum()
waste_kwh = anomalies_df["excess_kwh"].sum()
waste_inr = anomalies_df["est_loss_inr"].sum()
avoided_co2 = anomalies_df["avoidable_co2_kg"].sum()
peak_kva = df["apparent_kva"].max()

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(
        f"""<div class="kpi-card">
          <div class="kpi-label">Total Consumption</div>
          <div class="kpi-value">{total_kwh:,.0f} kWh</div>
          <div class="kpi-delta" style="color:#60a5fa;">Est. Bill: ₹{total_bill:,.0f}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""<div class="kpi-card">
          <div class="kpi-label">Anomalies Detected</div>
          <div class="kpi-value" style="color:#f87171;">{len(anomalies_df)} Events</div>
          <div class="kpi-delta" style="color:#fbbf24;">{int((anomalies_df['severity']=='Critical').sum())} Critical · {missing_imputed} Gaps Imputed</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""<div class="kpi-card">
          <div class="kpi-label">Avoidable Waste</div>
          <div class="kpi-value" style="color:#34d399;">₹{waste_inr:,.0f}</div>
          <div class="kpi-delta" style="color:#94a3b8;">{waste_kwh:,.1f} kWh excess draw</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""<div class="kpi-card">
          <div class="kpi-label">CO₂ Reduction Potential</div>
          <div class="kpi-value" style="color:#2dd4bf;">{avoided_co2:,.1f} kg</div>
          <div class="kpi-delta" style="color:#94a3b8;">UN SDG 7 &amp; 13 (Scope 2)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c5:
    kva_color = "#f87171" if peak_kva > sanctioned_kva else "#34d399"
    kva_note = "Exceeds Limit!" if peak_kva > sanctioned_kva else f"Within {sanctioned_kva} kVA"
    st.markdown(
        f"""<div class="kpi-card">
          <div class="kpi-label">Peak Demand / Latency</div>
          <div class="kpi-value" style="color:{kva_color};">{peak_kva:.1f} kVA</div>
          <div class="kpi-delta" style="color:#94a3b8;">{kva_note} · {latency_ms} ms</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------------------------
# MAIN TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Live Load & Anomalies",
        "🚨 Alert Log & WhatsApp Preview",
        "💰 UPERC Tariff & ROI Optimizer",
        "🧪 Model Validation & Export",
    ]
)

# === TAB 1: INTERACTIVE LOAD CURVE ===
with tab1:
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    unique_dates = sorted(df["timestamp_ist"].dt.date.unique())
    with col_ctrl1:
        view_mode = st.radio(
            "Chart Window",
            ["Single Day (24-Hour Zoom)", "Full Dataset (30-Day Overview)"],
            horizontal=True,
        )
    with col_ctrl2:
        if view_mode == "Single Day (24-Hour Zoom)":
            # Default to a day that has an anomaly for immediate visual impact
            anom_dates = sorted(anomalies_df["timestamp_ist"].dt.date.unique())
            default_idx = unique_dates.index(anom_dates[0]) if anom_dates else 0
            selected_day = st.selectbox("Select Date", unique_dates, index=default_idx)
            plot_df = df[df["timestamp_ist"].dt.date == selected_day]
        else:
            plot_df = df

    plot_anom = plot_df[plot_df["is_anomaly"] == 1]

    fig = go.Figure()

    # Highlight 17:00-22:00 Peak ToD Tariff Window on Single Day view
    if view_mode == "Single Day (24-Hour Zoom)" and len(plot_df) > 0:
        d_str = str(selected_day)
        fig.add_vrect(
            x0=f"{d_str} 17:00:00",
            x1=f"{d_str} 22:00:00",
            fillcolor="rgba(251, 191, 36, 0.16)",
            line_width=0,
            annotation_text="Peak ToD Window (+15%)",
            annotation_position="top left",
            annotation_font_color="#fbbf24",
        )

    fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp_ist"],
            y=plot_df["expected_kw"],
            mode="lines",
            name="Forecasted Baseline (kW)",
            line=dict(color="#94a3b8", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp_ist"],
            y=plot_df["actual_kw"],
            mode="lines+markers" if view_mode == "Single Day (24-Hour Zoom)" else "lines",
            name="Metered Load (kW)",
            line=dict(color="#38bdf8", width=2.5),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_anom["timestamp_ist"],
            y=plot_anom["actual_kw"],
            mode="markers",
            name="Detected Anomaly",
            marker=dict(color="#ef4444", size=12, symbol="circle", line=dict(color="#ffffff", width=1.5)),
            customdata=np.stack(
                [plot_anom["residual_kw"], plot_anom["est_loss_inr"], plot_anom["suspected_cause"]], axis=-1
            )
            if len(plot_anom) > 0
            else None,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Metered: %{y:.1f} kW<br>"
                "Excess: +%{customdata[0]:.1f} kW<br>"
                "Est. Loss: ₹%{customdata[1]:.2f}<br>"
                "Cause: %{customdata[2]}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        height=440,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        xaxis_title="Timestamp (IST)",
        yaxis_title="Electrical Load (kW)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Tip for Viva Demo: Switch between **Single Day** (showing the shaded 17:00–22:00 UPERC Peak Tariff Window) "
        "and **Full Dataset** to demonstrate how residual-conditioned Isolation Forest catches subtle overnight HVAC leaks "
        "(~36 kW) without triggering false alarms on normal 70 kW midday lecture peaks."
    )

# === TAB 2: ALERTS & WHATSAPP PREVIEW ===
with tab2:
    left_col, right_col = st.columns([1.6, 1.0])

    with left_col:
        st.subheader("Flagged Anomaly Event Log")
        sev_filter = st.multiselect(
            "Filter by Severity",
            ["Critical", "High", "Warning"],
            default=["Critical", "High", "Warning"],
        )
        filtered_anom = anomalies_df[anomalies_df["severity"].isin(sev_filter)]
        display_cols = [
            "timestamp_ist",
            "actual_kw",
            "expected_kw",
            "residual_kw",
            "severity",
            "est_loss_inr",
            "suspected_cause",
        ]
        st.dataframe(
            filtered_anom[display_cols].rename(
                columns={
                    "timestamp_ist": "Timestamp (IST)",
                    "actual_kw": "Actual (kW)",
                    "expected_kw": "Expected (kW)",
                    "residual_kw": "Excess (+kW)",
                    "severity": "Severity",
                    "est_loss_inr": "Est. Loss (₹)",
                    "suspected_cause": "Suspected Cause",
                }
            ),
            use_container_width=True,
            height=380,
        )

    with right_col:
        st.subheader("WhatsApp Alert Preview")
        if len(filtered_anom) > 0:
            top_event = filtered_anom.sort_values("est_loss_inr", ascending=False).iloc[0]
            ts_str = top_event["timestamp_ist"].strftime("%d %b %Y, %H:%M IST")
            projected_shift_loss = top_event["est_loss_inr"] * 6  # if left unresolved for 6 hours
            st.markdown(
                f"""
                <div class="wa-phone">
                  <div class="wa-header">
                    <div class="wa-badge">W</div>
                    <div>
                      <div style="font-weight:700;color:#fff;">WattWise Energy Bot</div>
                      <div style="font-size:0.75rem;color:#34d399;">● Automated Alert Service</div>
                    </div>
                  </div>
                  <div class="wa-bubble">
                    <b>🚨 {top_event['severity'].upper()} LOAD ANOMALY</b><br><br>
                    <b>Facility:</b> {top_event.get('block_name', 'Academic Block B')}<br>
                    <b>Time:</b> {ts_str}<br>
                    <b>Observed:</b> {top_event['actual_kw']:.1f} kW (Expected {top_event['expected_kw']:.1f} kW)<br>
                    <b>Excess Draw:</b> +{top_event['residual_kw']:.1f} kW<br>
                    <b>Cause:</b> {top_event['suspected_cause']}<br><br>
                    <b>💸 Immediate Loss:</b> ₹{top_event['est_loss_inr']:,.0f}/hr<br>
                    <b>⚠️ If left ON 6 hrs:</b> ~₹{projected_shift_loss:,.0f} avoidable loss<br><br>
                    <i>Reply 1 to acknowledge or inspect HVAC/compressor panel.</i>
                    <div class="wa-time">{top_event['timestamp_ist'].strftime('%H:%M')} ✓✓</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.success("No anomalies matching the selected severity filter.")

# === TAB 3: TARIFF & ROI OPTIMIZER ===
with tab3:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Monthly Cost Composition (₹)")
        peak_extra_cost = (
            df["actual_kw"] * np.where(df["is_peak_tod"] == 1, base_tariff * (tod_surcharge / 100.0), 0.0)
        ).sum()
        base_energy_cost = total_bill - peak_extra_cost - waste_inr

        pie_fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Normal Base Energy", "ToD Peak Surcharge", "Avoidable Anomaly Waste"],
                    values=[max(base_energy_cost, 0), max(peak_extra_cost, 0), max(waste_inr, 0)],
                    hole=0.52,
                    marker=dict(colors=["#2563eb", "#f59e0b", "#ef4444"]),
                )
            ]
        )
        pie_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    with col_b:
        st.subheader("WattWise SaaS Payback Calculator")
        monthly_bill_input = st.number_input(
            "Typical Monthly Campus / SME Electricity Bill (₹)",
            min_value=25000,
            max_value=2500000,
            value=212500,
            step=10000,
        )
        expected_saving_pct = st.slider("Conservative Avoidable Savings (%)", 5, 20, 10, 1)
        selected_tier = st.selectbox(
            "WattWise Subscription Plan",
            [
                ("Starter — ₹1,999/month", 1999),
                ("Growth (Core) — ₹3,999/month", 3999),
                ("Campus Pro — ₹7,999/month", 7999),
            ],
            index=1,
            format_func=lambda x: x[0],
        )
        monthly_savings = monthly_bill_input * (expected_saving_pct / 100.0)
        net_monthly_gain = monthly_savings - selected_tier[1]
        annual_savings = net_monthly_gain * 12
        roi_multiple = monthly_savings / selected_tier[1]

        st.metric("Estimated Monthly Bill Savings", f"₹{monthly_savings:,.0f}")
        st.metric("Net Annual Savings (After SaaS Fee)", f"₹{annual_savings:,.0f}", f"{roi_multiple:.1f}x ROI")
        st.caption(
            f"At {expected_saving_pct}% savings on a ₹{monthly_bill_input:,.0f} bill, "
            f"WattWise pays for itself in roughly {max(1, int(round(30 / roi_multiple)))} days."
        )

# === TAB 4: MODEL VALIDATION & EXPORT ===
with tab4:
    st.subheader("Prototype Model Benchmark & Data Export")
    if "true_fault" in df.columns:
        y_true = df["true_fault"].astype(int).values
        y_pred = df["is_anomaly"].astype(int).values
        prec = precision_score(y_true, y_pred, zero_division=0) * 100
        rec = recall_score(y_true, y_pred, zero_division=0) * 100
        f1 = f1_score(y_true, y_pred, zero_division=0) * 100
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{prec:.1f}%")
        m2.metric("Recall", f"{rec:.1f}%")
        m3.metric("F1-Score", f"{f1:.1f}%")
        m4.metric("TP / FP / FN", f"{tp} / {fp} / {fn}")
    else:
        st.info("Uploaded custom CSV has no ground-truth `true_fault` column; unsupervised scoring ran cleanly.")

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download Anomaly Report (CSV)",
            data=anomalies_df.to_csv(index=False).encode("utf-8"),
            file_name="wattwise_anomaly_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ Download 30-Day Sample Smart-Meter CSV",
            data=source_df.to_csv(index=False).encode("utf-8"),
            file_name="campus_load_30days.csv",
            mime="text/csv",
            use_container_width=True,
        )