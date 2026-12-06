import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.surrogate_model import MultiTargetSurrogate, add_physics_features  # noqa: F401

# =======================================================================
# 1. PAGE CONFIGURATION & CONTROL ROOM STYLING
# =======================================================================
st.set_page_config(
    page_title="RNPP VVER-1200 Core Digital Twin",
    layout="wide",
    initial_sidebar_state="expanded",
)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["mathtext.fontset"] = "dejavusans"

import urllib.request

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_vver1200_surrogate.joblib")
MODEL_URL = "https://github.com/oytijjo1234-creator/vver1200-digital-twin/releases/download/v1.0/best_vver1200_surrogate.joblib"


@st.cache_resource
def load_vver_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        tmp_path = MODEL_PATH + ".tmp"
        with st.spinner("Downloading VVER-1200 surrogate model (first boot only)..."):
            urllib.request.urlretrieve(MODEL_URL, tmp_path)
        os.replace(tmp_path, MODEL_PATH)
    return joblib.load(MODEL_PATH)


def inject_control_room_css():
    st.markdown(
        """
        <style>
        .main-header-box {
            background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            border-left: 5px solid #38bdf8;
            border-radius: 10px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }
        .power-strip {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background-color: #0f172a;
            padding: 16px 20px;
            border-radius: 10px;
            margin: 14px 0;
            border: 1px solid #334155;
        }
        .power-col {
            text-align: center;
            width: 48%;
        }
        .power-divider {
            width: 1px;
            height: 54px;
            background-color: #334155;
        }
        .kpi-card {
            background-color: #0f172a;
            padding: 15px 16px;
            border-radius: 10px;
            border: 1px solid #1e293b;
            color: #f8fafc;
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 700;
            color: #94a3b8;
            letter-spacing: 0.6px;
            text-transform: uppercase;
        }
        .kpi-value {
            font-size: 26px;
            font-weight: 700;
            margin: 6px 0 2px 0;
            color: #f8fafc;
        }
        .kpi-sub {
            font-size: 13px;
            font-weight: 600;
        }
        .margin-track {
            width: 100%;
            height: 7px;
            background-color: #1e293b;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_control_room_css()

try:
    model = load_vver_model()
except Exception as e:
    st.error(f"Failed to load AI Surrogate Model: {e}")
    st.stop()


def format_temp(temp_k: float, unit: str) -> str:
    if unit == "Celsius (°C)":
        return f"{temp_k - 273.15:.1f} °C"
    return f"{temp_k:.1f} K"


def format_delta_temp(delta_k: float, unit: str) -> str:
    if unit == "Celsius (°C)":
        return f"{delta_k:+.1f} °C"
    return f"{delta_k:+.1f} K"


def render_margin_bar(label: str, ratio_0_to_1: float, color_hex: str, detail_text: str):
    clamped = float(np.clip(ratio_0_to_1, 0.0, 1.0)) * 100.0
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <div style="display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1;">
                <span><b>{label}</b></span>
                <span>{detail_text}</span>
            </div>
            <div class="margin-track">
                <div style="width:{clamped:.1f}%; height:100%; background-color:{color_hex};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _k_uo2_vec(t_arr: np.ndarray, bu_mwd: float) -> np.ndarray:
    t_safe = np.maximum(t_arr, 273.15)
    phonon = 7.54 + 0.0276 * t_safe + 0.05 * bu_mwd
    return (100.0 / phonon) + (6710.0 / (t_safe ** 2.5)) * np.exp(-16349.0 / t_safe)


def _solve_centerline_vec(t_surf_arr: np.ndarray, q_z_arr: np.ndarray, bu_mwd: float) -> np.ndarray:
    out_tc = np.empty_like(t_surf_arr)
    for idx in range(len(t_surf_arr)):
        t_s = float(t_surf_arr[idx])
        target = (float(q_z_arr[idx]) / (4.0 * np.pi)) * 0.905611
        lo, hi = t_s, 3800.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            grid = np.linspace(t_s, mid, 40)
            integral_val = float(np.trapezoid(_k_uo2_vec(grid, bu_mwd), grid))
            if integral_val < target:
                lo = mid
            else:
                hi = mid
        out_tc[idx] = 0.5 * (lo + hi)
    return out_tc


def compute_theoretical_profile(
    q_kw_m: float, tin_k: float, mdot_kg_s: float, z_arr: np.ndarray, bu_mwd: float
):
    r_fuel = 0.00380
    r_clad_in = 0.00390
    r_clad_out = 0.00455
    l_core = 3.73
    h_tilde = 4.10
    d_h = 0.01060
    k_clad = 17.5
    cp_water = 5650.0
    k_water = 0.54
    mu_water = 8.6e-5
    pr_water = 0.89
    p_mpa = 16.2
    t_sat = 621.55

    flow_area = (np.sqrt(3.0) / 2.0) * (0.01275 ** 2) - np.pi * (r_clad_out ** 2)
    q_avg_w = q_kw_m * 1000.0

    shape_factor = (h_tilde / l_core) * np.sin(np.pi * l_core / (2.0 * h_tilde))
    q_peak = q_avg_w / ((2.0 / np.pi) * shape_factor)
    q_z = np.maximum(q_peak * np.cos(np.pi * (z_arr - l_core / 2.0) / h_tilde), 500.0)
    heat_flux = np.maximum(q_z / (2.0 * np.pi * r_clad_out), 1000.0)

    int_power = (q_peak * h_tilde / np.pi) * (
        np.sin(np.pi * (z_arr - l_core / 2.0) / h_tilde)
        + np.sin(np.pi * l_core / (2.0 * h_tilde))
    )
    t_bulk = np.minimum(tin_k + int_power / (max(mdot_kg_s, 1e-4) * cp_water), t_sat)

    g_mass = mdot_kg_s / flow_area
    vel = (mdot_kg_s / 735.0) / flow_area
    re = np.maximum((735.0 * vel * d_h) / mu_water, 1000.0)
    nu = 0.023 * (re ** 0.8) * (pr_water ** 0.4)
    h_conv = nu * (k_water / d_h)

    subcooling = np.maximum(t_sat - t_bulk, 0.0)
    flow_penalty = np.minimum(1.0, (mdot_kg_s / 0.18) ** 1.8)
    q_chf = np.maximum(
        (0.85 + 0.12 * (g_mass / 1000.0))
        * (1.0 + 0.020 * subcooling)
        * flow_penalty
        * 1e6,
        0.25e6,
    )
    dnbr_th = np.clip(q_chf / heat_flux, 0.45, 8.0)

    t_clad_th = np.where(
        (dnbr_th < 1.30) | (mdot_kg_s < 0.12),
        t_bulk + heat_flux / (220.0 + mdot_kg_s * 600.0),
        np.where(
            (t_bulk + heat_flux / h_conv) > t_sat,
            t_sat
            + 22.65
            * np.sqrt(np.maximum(heat_flux / 1e6, 0.01))
            * np.exp(-p_mpa / 8.7),
            t_bulk + heat_flux / h_conv,
        ),
    )
    t_clad_th = np.clip(t_clad_th, 580.0, 1580.0)

    h_gap_th = 5800.0 + bu_mwd * 70.0
    t_clad_in_th = t_clad_th + (q_z * np.log(r_clad_out / r_clad_in)) / (
        2.0 * np.pi * k_clad
    )
    t_fuel_surf_th = t_clad_in_th + q_z / (2.0 * np.pi * r_fuel * h_gap_th)
    t_center_th = np.clip(
        _solve_centerline_vec(t_fuel_surf_th, q_z, bu_mwd), 620.0, 3120.0
    )
    t_center_th = np.clip(np.maximum(t_center_th, t_clad_th + 20.0), 620.0, 3120.0)

    return t_clad_th, t_center_th, dnbr_th


# =======================================================================
# 2. SIDEBAR: CONSOLE SETTINGS, BASELINE SNAPSHOT & MODEL SPECS
# =======================================================================
with st.sidebar:
    st.markdown("### Console Settings")
    temp_unit = st.radio(
        "Primary Temperature Unit",
        ("Kelvin (K)", "Celsius (°C)"),
        horizontal=True,
    )
    show_secondary_temp = st.checkbox(
        r"Show dual $\text{K} / ^\circ\text{C}$ sub-readout", value=True
    )
    enable_alarm_audio = st.checkbox("Enable SCRAM audio alert", value=True)
    k_radial = st.slider(
        "Radial Peaking Factor (K_r)",
        1.00,
        1.50,
        1.35,
        0.05,
        help="1.00 = Core-average fuel pin | 1.35 = TVS-2M Hot-Channel peaking",
    )

    st.markdown("---")
    st.markdown("### Baseline Comparison")
    if "baseline_state" not in st.session_state:
        st.session_state["baseline_state"] = None

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        save_baseline_clicked = st.button("Save Baseline", use_container_width=True)
    with b_col2:
        clear_baseline_clicked = st.button("Clear", use_container_width=True)

    if clear_baseline_clicked:
        st.session_state["baseline_state"] = None

    st.markdown("---")
    st.markdown("### Surrogate Model Spec")
    st.markdown(r"- **Algorithm:** Multi-Output XGBoost")
    st.markdown(r"- **Corpus:** $60,000$ Physics-Informed States")
    st.markdown(r"- **Geometry:** VVER-1200 TVS-2M Hot Pin")
    st.markdown(r"- **Pressure:** $16.2\ \text{MPa}$ ($T_{\text{sat}} \approx 621.6\ \text{K}$)")

    st.markdown("---")
    st.markdown("### Regulatory Safety Thresholds")
    st.markdown(r"- $\text{DNBR}_{\min} \ge 1.30$")
    st.markdown(r"- $T_{\text{clad,out}} < 1473.15\ \text{K}\ (1200.0\ ^\circ\text{C})$")
    st.markdown(r"- $T_{\text{center}} < 3073.15\ \text{K}\ (2800.0\ ^\circ\text{C})$")


# =======================================================================
# 3. HEADER & OPERATING CONTROL PANEL
# =======================================================================
st.markdown(
    """
    <div class="main-header-box">
        <div style="font-size: 25px; font-weight: 700; color: #f8fafc;">
            Rooppur NPP VVER-1200 Core Digital Twin
        </div>
        <div style="font-size: 13px; color: #94a3b8; margin-top: 4px;">
            Physics-Informed AI Surrogate Console for <b>TVS-2M Hot-Channel</b> Thermal-Hydraulics, Burnup Degradation, and DNB Margin Diagnostics
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("#### Reactor Operating Controls & Transient Scenario Selector")

scenario = st.selectbox(
    "Operating Scenario Preset",
    (
        "1. Nominal Baseload Operation (Fresh Fuel, Safe)",
        "2. High Burnup Core Peak (End-of-Cycle Thermal Stress)",
        "3. Severe Flow Reduction / Pump Trip (DNB Margin Threat)",
        "4. Custom Manual Exploration",
    ),
    label_visibility="collapsed",
)

if "1." in scenario:
    def_q, def_tin, def_mdot, def_z, def_bu = 16.5, 571.4, 0.35, 1.86, 0.0
elif "2." in scenario:
    def_q, def_tin, def_mdot, def_z, def_bu = 24.5, 572.0, 0.35, 2.20, 45.0
elif "3." in scenario:
    def_q, def_tin, def_mdot, def_z, def_bu = 28.0, 575.0, 0.08, 2.20, 15.0
else:
    def_q, def_tin, def_mdot, def_z, def_bu = 18.0, 571.4, 0.35, 1.86, 20.0

c_in1, c_in2, c_in3 = st.columns([2, 2, 1.5])

with c_in1:
    st.markdown(r"**Core Average Linear Heat Rate, $q'_{\text{avg}}\ (\text{kW/m})$**")
    q_avg = st.slider(
        "q_avg", 10.0, 36.0, float(def_q), 0.5, label_visibility="collapsed"
    )

    st.markdown(
        r"**Coolant Mass Flow Rate, $\dot{m}\ (\text{kg/s})$** *(Trip Watch: $\dot{m} < 0.15\ \text{kg/s}$)*"
    )
    m_dot = st.slider(
        "m_dot", 0.05, 0.45, float(def_mdot), 0.01, label_visibility="collapsed"
    )

with c_in2:
    st.markdown(r"**Coolant Inlet Temperature, $T_{\text{in}}\ (\text{K})$**")
    t_in = st.slider(
        "t_in", 560.0, 582.0, float(def_tin), 0.5, label_visibility="collapsed"
    )

    st.markdown(r"**Axial Core Height, $z\ (\text{m})$**")
    z_pos = st.slider(
        "z_pos", 0.10, 3.65, float(def_z), 0.05, label_visibility="collapsed"
    )

with c_in3:
    st.markdown(r"**Fuel Burnup, $Bu\ (\text{MWd/kgU})$**")
    burnup = st.slider(
        "burnup", 0.0, 60.0, float(def_bu), 1.0, label_visibility="collapsed"
    )
    st.markdown(
        r"<span style='font-size:12px; color:#94a3b8;'>Higher burnup degrades $\text{UO}_2$ thermal conductivity $k(T, Bu)$ while increasing gap conductance $h_{\text{gap}}$.</span>",
        unsafe_allow_html=True,
    )


# =======================================================================
# 4. REAL-TIME CORE POWER OUTPUT SCALING
# =======================================================================
TOTAL_FUEL_PINS = 163 * 312
CORE_ACTIVE_LENGTH = 3.73
THERMAL_EFFICIENCY = 0.375

P_thermal_MWt = (q_avg * CORE_ACTIVE_LENGTH * TOTAL_FUEL_PINS) / 1000.0
P_electrical_MWe = P_thermal_MWt * THERMAL_EFFICIENCY

st.markdown(
    f"""
    <div class="power-strip">
        <div class="power-col">
            <div class="kpi-label">Estimated Core Thermal Power</div>
            <div style="color: #f87171; font-size: 28px; font-weight: 700; margin: 4px 0;">
                {P_thermal_MWt:,.1f} <span style="font-size: 15px;">MWt</span>
            </div>
            <div style="color: #64748b; font-size: 12px;">VVER-1200 Nominal Reference: 3,200 MWt</div>
        </div>
        <div class="power-divider"></div>
        <div class="power-col">
            <div class="kpi-label">Estimated Gross Electrical Output</div>
            <div style="color: #4ade80; font-size: 28px; font-weight: 700; margin: 4px 0;">
                {P_electrical_MWe:,.1f} <span style="font-size: 15px;">MWe</span>
            </div>
            <div style="color: #64748b; font-size: 12px;">AES-2006 Reference Cycle Efficiency (η ≈ 37.5%)</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =======================================================================
# 5. UNIFIED EVALUATION PIPELINE (SINGLE SOURCE OF TRUTH)
# =======================================================================
N_Z = 35
z_profile = np.linspace(0.08, 3.68, N_Z)

insert_idx = int(np.argmin(np.abs(z_profile - z_pos)))
z_profile[insert_idx] = float(z_pos)
z_profile = np.unique(np.round(z_profile, 6))
z_profile.sort()
active_idx = int(np.argmin(np.abs(z_profile - float(z_pos))))
N_Z_ACTUAL = len(z_profile)

raw_q_hot = q_avg * k_radial
if raw_q_hot > 50.0:
    st.warning(
        f"Hot-channel linear heat rate ({raw_q_hot:.1f} kW/m = {q_avg:.1f} × {k_radial:.2f}) exceeds the 50.0 kW/m surrogate ceiling and is capped at 50.0 kW/m."
    )
q_hot_avg = float(np.clip(raw_q_hot, 10.0, 50.0))
batch_eval = np.column_stack([
    np.full(N_Z_ACTUAL, q_hot_avg),
    np.full(N_Z_ACTUAL, t_in),
    np.full(N_Z_ACTUAL, m_dot),
    z_profile,
    np.full(N_Z_ACTUAL, burnup),
])

t0 = time.perf_counter()
batch_preds = model.predict(batch_eval)
latency_ms = (time.perf_counter() - t0) * 1000.0

T_MELT_LIMIT = 3073.15
T_CLAD_LIMIT = 1473.15
DNBR_LIMIT = 1.30

t_clad_profile = np.clip(batch_preds[:, 0], 580.0, 1580.0)
t_center_profile = np.clip(batch_preds[:, 1], 620.0, 3120.0)
t_center_profile = np.clip(np.maximum(t_center_profile, t_clad_profile + 20.0), 620.0, 3120.0)
dnbr_profile = np.clip(batch_preds[:, 2], 0.45, 8.0)

t_clad_pred = float(t_clad_profile[active_idx])
t_center_pred = float(t_center_profile[active_idx])
dnbr_pred = float(dnbr_profile[active_idx])

if save_baseline_clicked:
    st.session_state["baseline_state"] = {
        "q_avg": q_avg,
        "t_in": t_in,
        "m_dot": m_dot,
        "z_pos": z_pos,
        "burnup": burnup,
        "t_clad": t_clad_pred,
        "t_center": t_center_pred,
        "dnbr": dnbr_pred,
    }

margin_melt = T_MELT_LIMIT - t_center_pred
margin_clad = T_CLAD_LIMIT - t_clad_pred
is_critical = (
    (dnbr_pred < DNBR_LIMIT)
    or (t_clad_pred >= T_CLAD_LIMIT)
    or (t_center_pred >= T_MELT_LIMIT)
)

R_hole_mm, R_fuel_mm, R_gap_mm, R_clad_mm = 0.60, 3.80, 3.90, 4.55
k_clad = 17.5
h_gap = 5800.0 + (burnup * 70.0)

shape_factor_ui = (4.10 / 3.73) * np.sin(np.pi * 3.73 / (2.0 * 4.10))
q_peak_ui = (q_hot_avg * 1e3) / ((2.0 / np.pi) * shape_factor_ui)
q_z_W = q_peak_ui * np.cos(np.pi * (z_profile - 1.865) / 4.10)
q_z_W = np.maximum(q_z_W, 500.0)

delta_T_clad_z = (q_z_W * np.log(R_clad_mm / R_gap_mm)) / (2.0 * np.pi * k_clad)
delta_T_gap_z = q_z_W / (2.0 * np.pi * (R_fuel_mm * 1e-3) * h_gap)

t_clad_in_profile = t_clad_profile + delta_T_clad_z
t_fuel_surf_profile = t_clad_in_profile + delta_T_gap_z
t_gap_mean_profile = (t_fuel_surf_profile + t_clad_in_profile) / 2.0

t_clad_in_local = float(t_clad_in_profile[active_idx])
t_fuel_surf_local = float(t_fuel_surf_profile[active_idx])
t_gap_mean_local = float(t_gap_mean_profile[active_idx])

t_clad_th_prof, t_center_th_prof, dnbr_th_prof = compute_theoretical_profile(
    q_hot_avg, t_in, m_dot, z_profile, burnup
)
err_clad_prof = np.abs(t_clad_profile - t_clad_th_prof)
err_center_prof = np.abs(t_center_profile - t_center_th_prof)
err_dnbr_prof = np.abs(dnbr_profile - dnbr_th_prof)

err_clad_local = float(err_clad_prof[active_idx])
err_center_local = float(err_center_prof[active_idx])
err_dnbr_local = float(err_dnbr_prof[active_idx])


# =======================================================================
# 6. SAFETY STATUS BANNER & SCRAM ALERT
# =======================================================================
if is_critical:
    alert_css = """
    <style>
    .stApp::before {
        content: ""; position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
        background-color: rgba(239, 68, 68, 0.28); animation: pulseAlert 0.9s infinite alternate;
        z-index: 99999; pointer-events: none;
    }
    @keyframes pulseAlert {
        0% { background-color: rgba(239, 68, 68, 0.05); }
        100% { background-color: rgba(239, 68, 68, 0.42); }
    }
    </style>
    """
    st.markdown(alert_css, unsafe_allow_html=True)
    if enable_alarm_audio:
        st.markdown(
            '<audio autoplay loop><source src="https://assets.mixkit.co/active_storage/sfx/991/991-preview.mp3" type="audio/mpeg"></audio>',
            unsafe_allow_html=True,
        )
    st.error(
        "SAFETY LIMIT BREACH DETECTED: Protective SCRAM & Core Cooling Advisory Active."
    )
else:
    st.success(
        "NOMINAL OPERATING STATE: Predicted thermal-hydraulic parameters remain within safety bounds."
    )


# =======================================================================
# 7. DYNAMIC SAFETY METRIC CARDS, BASELINE DELTA & LIMIT PROXIMITY
# =======================================================================
st.markdown("#### Core Safety Margins & Surrogate Telemetry")

mc1, mc2, mc3, mc4 = st.columns(4)

with mc1:
    clad_alert = t_clad_pred >= T_CLAD_LIMIT
    clad_primary = format_temp(t_clad_pred, temp_unit)
    clad_secondary = format_temp(
        t_clad_pred, "Celsius (°C)" if temp_unit == "Kelvin (K)" else "Kelvin (K)"
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left: 4px solid {'#ef4444' if clad_alert else '#38bdf8'};">
            <div class="kpi-label">Outer Cladding Temp</div>
            <div class="kpi-value">{clad_primary}</div>
            <div class="kpi-sub" style="color:{'#f87171' if clad_alert else '#38bdf8'};">
                {clad_secondary if show_secondary_temp else ('LIMIT BREACH' if clad_alert else 'Within Limit')}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(r"$$\mathbf{T_{\text{clad,out}}}$$")

with mc2:
    melt_alert = t_center_pred >= T_MELT_LIMIT
    center_primary = format_temp(t_center_pred, temp_unit)
    center_secondary = format_temp(
        t_center_pred, "Celsius (°C)" if temp_unit == "Kelvin (K)" else "Kelvin (K)"
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left: 4px solid {'#ef4444' if melt_alert else '#f97316'};">
            <div class="kpi-label">Fuel Centerline Temp</div>
            <div class="kpi-value">{center_primary}</div>
            <div class="kpi-sub" style="color:{'#f87171' if melt_alert else '#fb923c'};">
                {center_secondary if show_secondary_temp else ('MELT LIMIT BREACH' if melt_alert else 'Within Limit')}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(r"$$\mathbf{T_{\text{center}}}$$")

with mc3:
    dnb_alert = dnbr_pred < DNBR_LIMIT
    dnb_color = (
        "#ef4444" if dnb_alert else ("#eab308" if dnbr_pred < 1.60 else "#22c55e")
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left: 4px solid {dnb_color};">
            <div class="kpi-label">DNB Ratio (DNBR)</div>
            <div class="kpi-value">{dnbr_pred:.2f}</div>
            <div class="kpi-sub" style="color:{dnb_color};">
                {'CRITICAL (< 1.30)' if dnb_alert else 'Margin Available (≥ 1.30)'}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(r"$$\mathbf{\text{DNBR} = \frac{q''_{\text{CHF}}}{q''}}$$")

with mc4:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left: 4px solid #a855f7;">
            <div class="kpi-label">Inference Latency</div>
            <div class="kpi-value">{latency_ms:.2f} ms</div>
            <div class="kpi-sub" style="color:#c084fc;">XGBoost Surrogate Batch</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(r"$$\mathbf{\tau_{\text{inference}}}$$")

if st.session_state["baseline_state"] is not None:
    base = st.session_state["baseline_state"]
    d_clad = t_clad_pred - base["t_clad"]
    d_center = t_center_pred - base["t_center"]
    d_dnbr = dnbr_pred - base["dnbr"]
    st.info(
        rf"**Delta vs. Saved Baseline** "
        rf"($q'={base['q_avg']:.1f}\ \text{{kW/m}}$, $\dot{{m}}={base['m_dot']:.2f}\ \text{{kg/s}}$, $Bu={base['burnup']:.0f}\ \text{{MWd/kgU}}$, $z={base['z_pos']:.2f}\ \text{{m}}$): "
        rf"**$\Delta T_{{\text{{clad,out}}}} = {format_delta_temp(d_clad, temp_unit)}$** | "
        rf"**$\Delta T_{{\text{{center}}}} = {format_delta_temp(d_center, temp_unit)}$** | "
        rf"**$\Delta \text{{DNBR}} = {d_dnbr:+.2f}$**"
    )

with st.expander("Safety Limit Proximity & Remaining Thermal Margin", expanded=False):
    pm1, pm2, pm3 = st.columns(3)
    with pm1:
        render_margin_bar(
            "Cladding Limit Load",
            t_clad_pred / T_CLAD_LIMIT,
            "#ef4444" if clad_alert else "#38bdf8",
            f"Margin: {margin_clad:.1f} K",
        )
    with pm2:
        render_margin_bar(
            "Fuel Melt Limit Load",
            t_center_pred / T_MELT_LIMIT,
            "#ef4444" if melt_alert else "#f97316",
            f"Margin: {margin_melt:.1f} K",
        )
    with pm3:
        dnb_usage = DNBR_LIMIT / max(dnbr_pred, 0.01)
        render_margin_bar(
            "DNBR Threshold Ratio (1.30 / DNBR)",
            dnb_usage,
            "#ef4444" if dnb_alert else "#22c55e",
            f"ΔDNBR: {dnbr_pred - DNBR_LIMIT:+.2f}",
        )


# =======================================================================
# 8. AUTONOMOUS DIAGNOSTICS & ROOT CAUSE ANALYSIS
# =======================================================================
st.markdown("#### Causal Diagnostics & Reactor Protection Advisory")


def get_safety_diagnosis():
    reasons = []
    if dnbr_pred < DNBR_LIMIT:
        reasons.append({
            "level": "CRITICAL",
            "title": "DNB Margin Violation (Boiling Crisis Risk)",
            "badge": "SCRAM RECOMMENDED",
            "trigger_math": rf"\text{{DNBR}} = {dnbr_pred:.2f} < 1.30",
            "operational_cause": rf"Low coolant mass flow ($\dot{{m}} = {m_dot:.2f}\ \text{{kg/s}}$) or elevated heat flux reducing critical heat flux ($q''_{{\text{{CHF}}}}$) margin.",
            "physics_mechanism": r"Transition from nucleate boiling toward vapor blanketing degrades convective heat transfer ($h_{\text{conv}}$) and accelerates cladding heating.",
            "mitigation_action": "Initiate reactor trip (SCRAM), confirm control rod insertion, and verify emergency core cooling readiness.",
        })
    if t_clad_pred >= T_CLAD_LIMIT:
        reasons.append({
            "level": "CRITICAL",
            "title": "Cladding Temperature Limit Exceeded",
            "badge": "OXIDATION RISK",
            "trigger_math": rf"T_{{\text{{clad,out}}}} = {t_clad_pred:.1f}\ \text{{K}} \ge 1473.15\ \text{{K}}",
            "operational_cause": r"Sustained post-CHF heat retention across the $\text{E110}$ ($\text{Zr-1\%Nb}$) cladding wall.",
            "physics_mechanism": r"Elevated zirconium temperature accelerates exothermic steam-zirconium oxidation ($\text{Zr} + 2\text{H}_2\text{O} \rightarrow \text{ZrO}_2 + 2\text{H}_2$) and hydrogen generation.",
            "mitigation_action": "Verify core reflood/cooling injection and monitor core exit temperatures closely.",
        })
    if t_center_pred >= T_MELT_LIMIT:
        reasons.append({
            "level": "CRITICAL",
            "title": "Fuel Centerline Melting Threshold Reached",
            "badge": "CORE DAMAGE RISK",
            "trigger_math": rf"T_{{\text{{center}}}} = {t_center_pred:.1f}\ \text{{K}} \ge 3073.15\ \text{{K}}",
            "operational_cause": rf"High local linear heat generation ($q'_{{\text{{avg}}}} = {q_avg:.1f}\ \text{{kW/m}}$) combined with radial thermal resistance.",
            "physics_mechanism": r"$\text{UO}_2$ thermal conductivity $k(T, Bu)$ decreases with temperature and burnup, steepening the radial conduction gradient.",
            "mitigation_action": "Enforce immediate reactivity shutdown and boration/cooling mitigation.",
        })
    elif burnup > 40.0 and margin_melt < 800:
        reasons.append({
            "level": "WARNING",
            "title": "High-Burnup Thermal Conductivity Degradation",
            "badge": "BURNUP ADVISORY",
            "trigger_math": rf"Bu = {burnup:.1f}\ \text{{MWd/kgU}}, \quad \Delta T_{{\text{{melt}}}} = {margin_melt:.1f}\ \text{{K}}",
            "operational_cause": r"Accumulated irradiation damage and fission product buildup in $\text{UO}_2$ pellets.",
            "physics_mechanism": r"Phonon scattering lowers $k(T, Bu)$ at high burnup, partially offset by increased gap conductance $h_{\text{gap}}$.",
            "mitigation_action": "Apply conservative power ramp rates and monitor fuel integrity margins.",
        })
    if not reasons:
        reasons.append({
            "level": "NOMINAL",
            "title": "Subcooled Forced Convection Regime",
            "badge": "WITHIN DESIGN BASIS",
            "trigger_math": rf"\text{{DNBR}} = {dnbr_pred:.2f} \ge 1.30, \quad T_{{\text{{clad,out}}}} = {t_clad_pred:.1f}\ \text{{K}}",
            "operational_cause": r"Inlet temperature ($T_{\text{in}}$), coolant mass flow ($\dot{m}$), and linear heat rate ($q'_{\text{avg}}$) operating inside nominal bounds.",
            "physics_mechanism": r"Forced convective heat transfer maintains cladding below critical thresholds with positive safety margin.",
            "mitigation_action": "Continue routine core monitoring and verify steady-state thermal-hydraulic telemetry.",
        })
    return reasons


for diag in get_safety_diagnosis():
    with st.container(border=True):
        col_hdr1, col_hdr2 = st.columns([3.5, 1.2])
        with col_hdr1:
            st.markdown(f"**{diag['title']}**")
        with col_hdr2:
            if diag["level"] == "CRITICAL":
                st.error(diag["badge"])
            elif diag["level"] == "WARNING":
                st.warning(diag["badge"])
            else:
                st.success(diag["badge"])
        st.markdown(f"**Condition:** $${diag['trigger_math']}$$")
        c_diag1, c_diag2, c_diag3 = st.columns(3)
        with c_diag1:
            st.markdown("**Operational Cause**")
            st.markdown(diag["operational_cause"])
        with c_diag2:
            st.markdown("**Governing Physics**")
            st.markdown(diag["physics_mechanism"])
        with c_diag3:
            st.markdown("**Recommended Action**")
            st.info(diag["mitigation_action"])


if "crit_acknowledged" not in st.session_state:
    st.session_state["crit_acknowledged"] = False
if "prev_is_critical" not in st.session_state:
    st.session_state["prev_is_critical"] = False

if st.session_state["prev_is_critical"] and not is_critical:
    st.session_state["crit_acknowledged"] = False
st.session_state["prev_is_critical"] = is_critical


def render_parameter_impact_table(q_val, tin_val, mdot_val, z_val, bu_val):
    flow_status = "CRITICAL LOW" if mdot_val < 0.12 else ("WATCH" if mdot_val < 0.15 else "NOMINAL")
    power_status = "HIGH LOAD" if q_val >= 26.0 else ("ELEVATED" if q_val >= 22.0 else "NOMINAL")
    bu_status = "HIGH BURNUP" if bu_val >= 40.0 else ("MODERATE" if bu_val >= 20.0 else "FRESH/LOW")

    st.markdown(
        rf"""
| Parameter | Current Value | Role & Thermal-Hydraulic Effect |
| :--- | :---: | :--- |
| Coolant Mass Flow ($\dot{{m}}$) | ${mdot_val:.2f}\ \text{{kg/s}}$ (`{flow_status}`) | Governs convective cooling and $\text{{CHF}}$ margin. Low $\dot{{m}}$ lowers $\text{{DNBR}}$ and can trigger post-$\text{{CHF}}$ cladding heatup. |
| Core / Hot-Pin Heat Rate ($q'_{{\text{{avg}}}} / q'_{{\text{{hot}}}}$) | ${q_val:.1f} / {q_hot_avg:.1f}\ \text{{kW/m}}$ ($K_r={k_radial:.2f}$, `{power_status}`) | Drives local heat flux ($q''$) and radial temperature drop across $\text{{UO}}_2$, gap, and cladding. |
| Fuel Burnup ($Bu$) | ${bu_val:.1f}\ \text{{MWd/kgU}}$ (`{bu_status}`) | Degrades $\text{{UO}}_2$ thermal conductivity $k(T, Bu)$ while increasing gap conductance $h_{{\text{{gap}}}}$. |
| Inlet Temperature ($T_{{\text{{in}}}}$) | ${tin_val:.1f}\ \text{{K}}$ | Sets core inlet enthalpy and coolant subcooling margin ($T_{{\text{{sat}}}} - T_{{\text{{bulk}}}}$). |
| Axial Height ($z$) | ${z_val:.2f}\ \text{{m}}$ | Determines local chopped-cosine power shape and cumulative coolant enthalpy rise. |
"""
    )


@st.dialog("AI Reactor Alert & Diagnostic Pop-Up")
def ai_alert_dialog(diag_list, q_val, tin_val, mdot_val, z_val, bu_val):
    st.error("ALERT ACTIVE: Reactor parameter crossed a safety threshold.")
    st.markdown(
        rf"**Alert Snapshot:** $q'_{{\text{{avg}}}} = {q_val:.1f}\ \text{{kW/m}}$ ($K_r = {k_radial:.2f} \Rightarrow q'_{{\text{{hot,avg}}}} = {q_hot_avg:.1f}\ \text{{kW/m}}$), "
        rf"$T_{{\text{{in}}}} = {tin_val:.1f}\ \text{{K}}$, $\dot{{m}} = {mdot_val:.2f}\ \text{{kg/s}}$, "
        rf"$z = {z_val:.2f}\ \text{{m}}$, $Bu = {bu_val:.1f}\ \text{{MWd/kgU}}$"
    )

    st.markdown("#### 1. Parameter-Wise Impact")
    render_parameter_impact_table(q_val, tin_val, mdot_val, z_val, bu_val)

    st.markdown("#### 2. Problem Cause & How to Recover")
    for item in diag_list:
        if item["level"] != "NOMINAL":
            with st.container(border=True):
                st.markdown(f"**{item['title']}** — `{item['badge']}`")
                st.markdown(f"**Condition:** $${item['trigger_math']}$$")
                st.markdown(f"**Why It Happened:** {item['operational_cause']} {item['physics_mechanism']}")
                st.markdown(f"**Action Required:** {item['mitigation_action']}")

    if st.button("Acknowledge Alert & Close", use_container_width=True):
        st.session_state["crit_acknowledged"] = True


if is_critical and not st.session_state["crit_acknowledged"]:
    ai_alert_dialog(get_safety_diagnosis(), q_avg, t_in, m_dot, z_pos, burnup)

# =======================================================================
# 9. VISUALIZATION SUITE (3D COCKPIT, RADIAL, AXIAL, SWEEP, ERROR, AUDIT)
# =======================================================================
tab_3d, tab_radial, tab_axial, tab_sweep, tab_error, tab_audit = st.tabs([
    "3D Hot-Channel Visualizer",
    "1D Radial Profile",
    "Core Axial Distribution",
    "Sensitivity Sweep",
    "ML vs Theory Error",
    "Safety Audit & Export",
])

with tab_3d:
    st.markdown(rf"#### TVS-2M Fuel Pin Cutaway & Slice Telemetry ($z = {z_pos:.2f}\ \text{{m}}$)")

    col_3d_view, col_telemetry = st.columns([1.55, 1])

    with col_3d_view:
        theta_res = 20
        theta_3d = np.linspace(0.0, 1.5 * np.pi, theta_res)
        Z_mesh, THETA_mesh = np.meshgrid(z_profile, theta_3d)

        T_MIN_GLOBAL = float(np.min(t_clad_profile)) - 10.0
        T_MAX_GLOBAL = float(np.max(t_center_profile)) + 20.0

        fig_3d = go.Figure()

        X_f = R_fuel_mm * np.cos(THETA_mesh)
        Y_f = R_fuel_mm * np.sin(THETA_mesh)
        T_fuel_mesh = np.tile(t_fuel_surf_profile, (theta_res, 1))
        text_fuel = np.array([
            [f"<b>UO₂ Pellet Rim</b><br>z = {Z_mesh[r_i, c_i]:.2f} m<br>T = {T_fuel_mesh[r_i, c_i]:.1f} K ({T_fuel_mesh[r_i, c_i]-273.15:.1f} °C)"
             for c_i in range(Z_mesh.shape[1])]
            for r_i in range(Z_mesh.shape[0])
        ])
        fig_3d.add_trace(
            go.Surface(
                x=X_f,
                y=Y_f,
                z=Z_mesh,
                surfacecolor=T_fuel_mesh,
                text=text_fuel,
                hoverinfo="text",
                colorscale="Turbo",
                cmin=T_MIN_GLOBAL,
                cmax=T_MAX_GLOBAL,
                showscale=False,
                name="Pellet Rim",
            )
        )

        X_c = R_clad_mm * np.cos(THETA_mesh)
        Y_c = R_clad_mm * np.sin(THETA_mesh)
        T_clad_mesh = np.tile(t_clad_profile, (theta_res, 1))
        text_clad = np.array([
            [f"<b>E110 Cladding Outer</b><br>z = {Z_mesh[r_i, c_i]:.2f} m<br>T = {T_clad_mesh[r_i, c_i]:.1f} K ({T_clad_mesh[r_i, c_i]-273.15:.1f} °C)"
             for c_i in range(Z_mesh.shape[1])]
            for r_i in range(Z_mesh.shape[0])
        ])
        fig_3d.add_trace(
            go.Surface(
                x=X_c,
                y=Y_c,
                z=Z_mesh,
                surfacecolor=T_clad_mesh,
                text=text_clad,
                hoverinfo="text",
                colorscale="Turbo",
                cmin=T_MIN_GLOBAL,
                cmax=T_MAX_GLOBAL,
                colorbar=dict(
                    title=dict(text="T (K)", font=dict(color="white", size=11)),
                    x=0.92,
                    thickness=14,
                    len=0.65,
                    tickfont=dict(color="white"),
                ),
                name="Clad Outer",
            )
        )

        r_cut = np.linspace(0.0, R_clad_mm, 15)
        R_cut_mesh, Z_cut_mesh = np.meshgrid(r_cut, z_profile)
        T_cut_field = np.zeros_like(R_cut_mesh)

        denom_ann_3d = (
            1.0
            - (R_hole_mm / R_fuel_mm) ** 2
            - 2.0 * (R_hole_mm / R_fuel_mm) ** 2 * np.log(R_fuel_mm / R_hole_mm)
        )
        for i in range(N_Z_ACTUAL):
            tc = t_center_profile[i]
            tfs = t_fuel_surf_profile[i]
            tci = t_clad_in_profile[i]
            tco = t_clad_profile[i]
            for j in range(15):
                rv = r_cut[j]
                if rv <= R_hole_mm:
                    T_cut_field[i, j] = tc
                elif rv <= R_fuel_mm:
                    num_ann = (
                        1.0
                        - (rv / R_fuel_mm) ** 2
                        + 2.0 * (R_hole_mm / R_fuel_mm) ** 2 * np.log(rv / R_fuel_mm)
                    )
                    T_cut_field[i, j] = tfs + (tc - tfs) * (num_ann / denom_ann_3d)
                elif rv <= R_gap_mm:
                    T_cut_field[i, j] = tfs - (tfs - tci) * (
                        (rv - R_fuel_mm) / (R_gap_mm - R_fuel_mm)
                    )
                else:
                    T_cut_field[i, j] = tci - (tci - tco) * (
                        (rv - R_gap_mm) / (R_clad_mm - R_gap_mm)
                    )

        text_cut = np.empty(T_cut_field.shape, dtype=object)
        for i in range(T_cut_field.shape[0]):
            for j in range(T_cut_field.shape[1]):
                rv = R_cut_mesh[i, j]
                zv = Z_cut_mesh[i, j]
                tv = T_cut_field[i, j]
                zone = "Central Bore (Annular)" if rv <= R_hole_mm else ("UO₂ Fuel Pellet" if rv <= R_fuel_mm else ("Helium Gap" if rv <= R_gap_mm else "E110 Cladding"))
                text_cut[i, j] = f"<b>{zone}</b><br>r = {rv:.2f} mm | z = {zv:.2f} m<br>T = {tv:.1f} K ({tv-273.15:.1f} °C)"

        fig_3d.add_trace(
            go.Surface(
                x=R_cut_mesh,
                y=np.zeros_like(R_cut_mesh),
                z=Z_cut_mesh,
                surfacecolor=T_cut_field,
                text=text_cut,
                hoverinfo="text",
                colorscale="Turbo",
                cmin=T_MIN_GLOBAL,
                cmax=T_MAX_GLOBAL,
                showscale=False,
                name="Cut-Face",
            )
        )

        th_ring = np.linspace(0, 2 * np.pi, 40)
        fig_3d.add_trace(
            go.Scatter3d(
                x=R_clad_mm * np.cos(th_ring),
                y=R_clad_mm * np.sin(th_ring),
                z=np.full_like(th_ring, z_pos),
                mode="lines",
                line=dict(color="#38bdf8", width=5),
                name=f"Active Slice Plane (z = {z_pos:.2f} m)",
                hovertemplate=f"<b>Active Slice</b><br>z = {z_pos:.2f} m<extra></extra>",
            )
        )

        if is_critical:
            hot_idx = int(np.argmax(t_center_profile))
            fig_3d.add_trace(
                go.Scatter3d(
                    x=[0],
                    y=[0],
                    z=[z_profile[hot_idx]],
                    mode="markers+text",
                    marker=dict(
                        size=11,
                        color="#ef4444",
                        symbol="diamond",
                        line=dict(width=2, color="white"),
                    ),
                    text=["HOTSPOT"],
                    textposition="middle right",
                    textfont=dict(color="#ef4444", size=12, family="Arial Black"),
                    name="Hotspot",
                    hovertemplate="<b>HOTSPOT</b><br>z = %{z:.2f} m<br>Peak T_center<extra></extra>",
                )
            )

        fig_3d.update_layout(
            scene=dict(
                xaxis=dict(
                    title="x (mm)",
                    range=[-5.5, 5.5],
                    backgroundcolor="#0f172a",
                    gridcolor="#334155",
                ),
                yaxis=dict(
                    title="y (mm)",
                    range=[-5.5, 5.5],
                    backgroundcolor="#0f172a",
                    gridcolor="#334155",
                ),
                zaxis=dict(
                    title="z (m)",
                    range=[0, 3.73],
                    backgroundcolor="#0f172a",
                    gridcolor="#334155",
                ),
                aspectratio=dict(x=1, y=1, z=2.4),
                camera=dict(eye=dict(x=1.65, y=1.35, z=0.85)),
            ),
            margin=dict(l=0, r=0, b=0, t=0),
            height=580,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(
            fig_3d,
            use_container_width=True,
            config={"displayModeBar": False, "scrollZoom": True},
        )

    with col_telemetry:
        alt_unit = "Celsius (°C)" if temp_unit == "Kelvin (K)" else "Kelvin (K)"
        with st.container(border=True):
            st.markdown(rf"**SLICE TELEMETRY ($z = {z_pos:.2f}\ \text{{m}}$)**")

            with st.container(border=True):
                c1, c2 = st.columns([2.2, 1.3])
                c1.markdown(r"**1. Annular Inner Bore ($r \le 0.60\ \text{mm}$)**")
                c2.markdown(f"**{format_temp(t_center_pred, temp_unit)}**")
                c1.markdown(r"$\text{UO}_2\ \text{Pellet Center}\ (T_{\text{center}})$")
                c2.markdown(format_temp(t_center_pred, alt_unit))

            with st.container(border=True):
                c1, c2 = st.columns([2.2, 1.3])
                c1.markdown(r"**2. Pellet Rim ($r = 3.80\ \text{mm}$)**")
                c2.markdown(f"**{format_temp(t_fuel_surf_local, temp_unit)}**")
                c1.markdown(r"$\text{Pellet Outer Boundary}\ (T_{\text{fuel,surf}})$")
                c2.markdown(format_temp(t_fuel_surf_local, alt_unit))

            with st.container(border=True):
                c1, c2 = st.columns([2.2, 1.3])
                c1.markdown(r"**3. Helium Gap ($100\ \mu\text{m}$)**")
                c2.markdown(f"**{format_temp(t_gap_mean_local, temp_unit)}**")
                c1.markdown(r"$\text{Mean Gap}\ (3.80 - 3.90\ \text{mm})$")
                c2.markdown(format_temp(t_gap_mean_local, alt_unit))

            with st.container(border=True):
                c1, c2 = st.columns([2.2, 1.3])
                c1.markdown(r"**4. Clad Outer ($r = 4.55\ \text{mm}$)**")
                c2.markdown(f"**{format_temp(t_clad_pred, temp_unit)}**")
                c1.markdown(r"$\text{E110 Cladding Surface}\ (T_{\text{clad,out}})$")
                c2.markdown(format_temp(t_clad_pred, alt_unit))

            with st.container(border=True):
                st.markdown(r"**RADIAL TEMPERATURE DROP ($\Delta T$)**")
                st.markdown(
                    rf"**${t_center_pred - t_clad_pred:.1f}\ \text{{K}}$** across pin cross-section"
                )
                st.markdown(
                    rf"Gap conductance $h_{{\text{{gap}}}} = {h_gap:.0f}\ \text{{W}}/(\text{{m}}^2\cdot\text{{K}})$"
                )


with tab_radial:
    st.markdown(rf"#### 1D Radial Temperature Profile at $z = {z_pos:.2f}\ \text{{m}}$")
    st.markdown(
        r"Radial zones: $0.00 \le r \le 0.60\ \text{mm}$ (Central Bore) | $0.60 < r \le 3.80\ \text{mm}$ (Annular $\text{UO}_2$ pellet) | $3.80 < r \le 3.90\ \text{mm}$ ($\text{He}$ gap) | $3.90 < r \le 4.55\ \text{mm}$ ($\text{E110}$ cladding)."
    )

    r_bore = np.array([0.0, R_hole_mm])
    t_bore = np.array([t_center_pred, t_center_pred])

    r_f = np.linspace(R_hole_mm, R_fuel_mm, 40)
    denom_ann_1d = (
        1.0
        - (R_hole_mm / R_fuel_mm) ** 2
        - 2.0 * (R_hole_mm / R_fuel_mm) ** 2 * np.log(R_fuel_mm / R_hole_mm)
    )
    num_ann_1d = (
        1.0
        - (r_f / R_fuel_mm) ** 2
        + 2.0 * (R_hole_mm / R_fuel_mm) ** 2 * np.log(r_f / R_fuel_mm)
    )
    t_f = t_fuel_surf_local + (t_center_pred - t_fuel_surf_local) * (
        num_ann_1d / denom_ann_1d
    )

    r_gap = np.array([R_fuel_mm, R_gap_mm])
    t_gap = np.array([t_fuel_surf_local, t_clad_in_local])

    r_clad = np.linspace(R_gap_mm, R_clad_mm, 15)
    t_clad = np.linspace(t_clad_in_local, t_clad_pred, 15)

    fig1, ax1 = plt.subplots(figsize=(9, 4.2), dpi=150)
    ax1.plot(
        r_bore,
        t_bore,
        color="#991b1b",
        lw=2.0,
        linestyle="--",
        label=r"Central Bore ($0 \leq r \leq 0.60\ \mathrm{mm}$)",
    )
    ax1.plot(
        r_f,
        t_f,
        color="#ef4444",
        lw=2.5,
        label=r"Annular $\mathrm{UO_2}$ Pellet ($0.60 < r \leq 3.80\ \mathrm{mm}$)",
    )
    ax1.plot(
        r_gap,
        t_gap,
        color="#f59e0b",
        lw=2.0,
        linestyle="--",
        label=r"Helium Gap ($3.80 < r \leq 3.90\ \mathrm{mm}$)",
    )
    ax1.plot(
        r_clad,
        t_clad,
        color="#0ea5e9",
        lw=2.5,
        label=r"$\mathrm{E110}$ Cladding ($3.90 < r \leq 4.55\ \mathrm{mm}$)",
    )

    ax1.axhline(
        T_MELT_LIMIT,
        color="#7f1d1d",
        linestyle=":",
        lw=1.5,
        label=r"$\mathrm{UO_2}$ Melting Limit ($3073.15\ \mathrm{K}$)",
    )
    ax1.axhline(
        T_CLAD_LIMIT,
        color="#dc2626",
        linestyle="--",
        lw=1.5,
        label=r"$\mathrm{E110}$ Limit ($1473.15\ \mathrm{K}$)",
    )

    ax1.set_xlabel(
        r"Radial Distance from Centerline, $r\ (\mathrm{mm})$",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_ylabel(r"Temperature, $T\ (\mathrm{K})$", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    st.pyplot(fig1)
    plt.close(fig1)


with tab_axial:
    st.markdown(r"#### Axial Temperature Distribution Across Active Core ($0.08 \le z \le 3.68\ \text{m}$)")
    st.markdown(
        r"Evaluated along a single shared axial mesh anchored to the active inspection height $z$."
    )

    fig2, ax2 = plt.subplots(figsize=(9, 4.2), dpi=150)
    ax2.plot(
        z_profile,
        t_center_profile,
        color="#ef4444",
        lw=2.5,
        label=r"Centerline Temperature, $T_{\mathrm{center}}(z)$",
    )
    ax2.plot(
        z_profile,
        t_clad_profile,
        color="#0ea5e9",
        lw=2.5,
        label=r"Outer Cladding Temperature, $T_{\mathrm{clad,out}}(z)$",
    )
    ax2.axvline(
        z_pos,
        color="#64748b",
        linestyle="--",
        lw=1.5,
        label=rf"Inspection Height $z = {z_pos:.2f}\ \mathrm{{m}}$",
    )

    ax2.set_xlabel(r"Axial Core Height, $z\ (\mathrm{m})$", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel(r"Temperature, $T\ (\mathrm{K})$", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    st.pyplot(fig2)
    plt.close(fig2)


with tab_sweep:
    st.markdown("#### Single-Variable Parameter Sensitivity Sweep")
    st.markdown(
        r"Holds other operating inputs constant while sweeping one selected parameter across its domain at $z = "
        + f"{z_pos:.2f}"
        + r"\ \text{m}$."
    )

    sweep_var = st.selectbox(
        "Swept Parameter",
        (
            "Coolant Mass Flow Rate (kg/s)",
            "Average Linear Heat Rate (kW/m)",
            "Fuel Burnup (MWd/kgU)",
        ),
    )

    if sweep_var == "Coolant Mass Flow Rate (kg/s)":
        grid_vals = np.linspace(0.05, 0.45, 30)
        current_x = m_dot
        x_label = r"Coolant Mass Flow Rate, $\dot{m}\ (\mathrm{kg/s})$"
        sweep_X = np.column_stack([
            np.full(30, q_hot_avg),
            np.full(30, t_in),
            grid_vals,
            np.full(30, z_pos),
            np.full(30, burnup),
        ])
    elif sweep_var == "Average Linear Heat Rate (kW/m)":
        grid_vals = np.linspace(10.0, 36.0, 30)
        current_x = q_avg
        x_label = r"Average Linear Heat Rate, $q'_{\mathrm{avg}}\ (\mathrm{kW/m})$"
        sweep_X = np.column_stack([
            np.clip(grid_vals * k_radial, 10.0, 50.0),
            np.full(30, t_in),
            np.full(30, m_dot),
            np.full(30, z_pos),
            np.full(30, burnup),
        ])
    else:
        grid_vals = np.linspace(0.0, 60.0, 30)
        current_x = burnup
        x_label = r"Fuel Burnup, $Bu\ (\mathrm{MWd/kgU})$"
        sweep_X = np.column_stack([
            np.full(30, q_hot_avg),
            np.full(30, t_in),
            np.full(30, m_dot),
            np.full(30, z_pos),
            grid_vals,
        ])

    sweep_preds = model.predict(sweep_X)
    s_clad = np.clip(sweep_preds[:, 0], 580.0, 1580.0)
    s_center = np.clip(sweep_preds[:, 1], 620.0, 3120.0)
    s_center = np.clip(np.maximum(s_center, s_clad + 20.0), 620.0, 3120.0)
    s_dnbr = np.clip(sweep_preds[:, 2], 0.45, 8.0)

    sc1, sc2 = st.columns(2)
    with sc1:
        fig_s1, ax_s1 = plt.subplots(figsize=(6.5, 3.8), dpi=140)
        ax_s1.plot(
            grid_vals, s_center, color="#ef4444", lw=2.2, label=r"$T_{\mathrm{center}}\ (\mathrm{K})$"
        )
        ax_s1.plot(
            grid_vals, s_clad, color="#0ea5e9", lw=2.2, label=r"$T_{\mathrm{clad,out}}\ (\mathrm{K})$"
        )
        ax_s1.axvline(
            current_x,
            color="#eab308",
            linestyle="--",
            lw=1.4,
            label="Current Operating Point",
        )
        ax_s1.set_xlabel(x_label, fontsize=9.5, fontweight="bold")
        ax_s1.set_ylabel(r"Temperature, $T\ (\mathrm{K})$", fontsize=9.5, fontweight="bold")
        ax_s1.grid(True, linestyle=":", alpha=0.5)
        ax_s1.legend(loc="best", fontsize=8)
        st.pyplot(fig_s1)
        plt.close(fig_s1)

    with sc2:
        fig_s2, ax_s2 = plt.subplots(figsize=(6.5, 3.8), dpi=140)
        ax_s2.plot(grid_vals, s_dnbr, color="#22c55e", lw=2.2, label=r"$\mathrm{DNBR}$")
        ax_s2.axhline(
            DNBR_LIMIT,
            color="#ef4444",
            linestyle=":",
            lw=1.5,
            label=r"$\mathrm{DNBR}$ Limit ($1.30$)",
        )
        ax_s2.axvline(
            current_x,
            color="#eab308",
            linestyle="--",
            lw=1.4,
            label="Current Operating Point",
        )
        ax_s2.set_xlabel(x_label, fontsize=9.5, fontweight="bold")
        ax_s2.set_ylabel(r"$\mathrm{DNBR}\ (-)$", fontsize=9.5, fontweight="bold")
        ax_s2.grid(True, linestyle=":", alpha=0.5)
        ax_s2.legend(loc="best", fontsize=8)
        st.pyplot(fig_s2)
        plt.close(fig_s2)


with tab_error:
    st.markdown(
        rf"#### Real-Time ML Surrogate vs. Theoretical Reference & Error ($z = {z_pos:.2f}\ \text{{m}}$)"
    )
    st.markdown(
        r"Live comparison between ML surrogate inference and analytical/correlation reference across the active core height $z$."
    )

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        st.markdown(r"**Outer Clad Error, $\left|T_{\text{clad,ML}} - T_{\text{clad,Theory}}\right|$**")
        st.metric(
            label="Outer Clad Abs Error",
            value=f"{err_clad_local:.1f} K",
            delta=f"ML: {t_clad_pred:.1f} K vs Ref: {t_clad_th_prof[active_idx]:.1f} K",
            delta_color="off",
            label_visibility="collapsed",
        )
    with ec2:
        st.markdown(r"**Centerline Error, $\left|T_{\text{center,ML}} - T_{\text{center,Theory}}\right|$**")
        st.metric(
            label="Centerline Abs Error",
            value=f"{err_center_local:.1f} K",
            delta=f"ML: {t_center_pred:.1f} K vs Ref: {t_center_th_prof[active_idx]:.1f} K",
            delta_color="off",
            label_visibility="collapsed",
        )
    with ec3:
        st.markdown(r"**DNBR Error, $\left|\text{DNBR}_{\text{ML}} - \text{DNBR}_{\text{Theory}}\right|$**")
        st.metric(
            label="DNBR Abs Error",
            value=f"{err_dnbr_local:.3f}",
            delta=f"ML: {dnbr_pred:.2f} vs Ref: {dnbr_th_prof[active_idx]:.2f}",
            delta_color="off",
            label_visibility="collapsed",
        )

    target_metric = st.selectbox(
        "Select Metric for Live Comparison & Error Graph",
        (
            "Fuel Centerline Temperature (K)",
            "Outer Cladding Temperature (K)",
            "Departure from Nucleate Boiling Ratio (DNBR)",
        ),
    )

    if target_metric == "Fuel Centerline Temperature (K)":
        ml_arr, th_arr, err_arr, y_unit = (
            t_center_profile,
            t_center_th_prof,
            err_center_prof,
            r"Temperature, $T\ (\mathrm{K})$",
        )
    elif target_metric == "Outer Cladding Temperature (K)":
        ml_arr, th_arr, err_arr, y_unit = (
            t_clad_profile,
            t_clad_th_prof,
            err_clad_prof,
            r"Temperature, $T\ (\mathrm{K})$",
        )
    else:
        ml_arr, th_arr, err_arr, y_unit = (
            dnbr_profile,
            dnbr_th_prof,
            err_dnbr_prof,
            r"$\mathrm{DNBR}\ (-)$",
        )

    fig_err, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(9.2, 5.4),
        dpi=150,
        sharex=True,
        gridspec_kw={"height_ratios": [1.5, 1]},
    )

    ax_top.plot(
        z_profile, ml_arr, color="#ef4444", lw=2.4, label="ML Surrogate Prediction"
    )
    ax_top.plot(
        z_profile,
        th_arr,
        color="#38bdf8",
        lw=2.0,
        linestyle="--",
        label="Theoretical Reference",
    )
    ax_top.axvline(
        z_pos,
        color="#94a3b8",
        linestyle=":",
        lw=1.3,
        label=rf"Slice $z = {z_pos:.2f}\ \mathrm{{m}}$",
    )
    ax_top.set_ylabel(y_unit, fontsize=10, fontweight="bold")
    ax_top.grid(True, linestyle=":", alpha=0.5)
    ax_top.legend(loc="best", fontsize=8.5)

    ax_bot.fill_between(z_profile, 0, err_arr, color="#f59e0b", alpha=0.35)
    ax_bot.plot(
        z_profile,
        err_arr,
        color="#f59e0b",
        lw=2.2,
        label=r"Absolute Error $|\mathrm{ML} - \mathrm{Theory}|$",
    )
    ax_bot.axvline(z_pos, color="#94a3b8", linestyle=":", lw=1.3)
    ax_bot.set_xlabel(r"Axial Core Height, $z\ (\mathrm{m})$", fontsize=10, fontweight="bold")
    ax_bot.set_ylabel(r"Abs. Error $|\Delta|$", fontsize=10, fontweight="bold")
    ax_bot.grid(True, linestyle=":", alpha=0.5)
    ax_bot.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    st.pyplot(fig_err)
    plt.close(fig_err)


with tab_audit:
    st.markdown("#### Thermal-Hydraulic Safety Audit Sheet & State Export")

    audit_md = f"""
| Parameter | Symbol | Value | Unit | Evaluation |
| :--- | :---: | :---: | :---: | :--- |
| Core Average Linear Heat Rate | $q'_{{\\text{{avg}}}}$ | {q_avg:.2f} | $\\text{{kW/m}}$ | Core Power Basis |
| Radial Peaking Factor | $K_r$ | {k_radial:.2f} | $-$ | {'Hot-Channel Mode' if k_radial > 1.0 else 'Core-Average Pin'} |
| Hot-Channel Linear Heat Rate | $q'_{{\\text{{hot,avg}}}}$ | {q_hot_avg:.2f} | $\\text{{kW/m}}$ | Effective Pin Input |
| Coolant Inlet Temperature | $T_{{\\text{{in}}}}$ | {t_in:.1f} | $\\text{{K}}$ | Input Operating Point |
| Coolant Mass Flow Rate | $\\dot{{m}}$ | {m_dot:.2f} | $\\text{{kg/s}}$ | {'Low Flow Watch' if m_dot < 0.15 else 'Nominal Flow'} |
| Axial Inspection Height | $z$ | {z_pos:.2f} | $\\text{{m}}$ | Active Slice |
| Fuel Burnup | $Bu$ | {burnup:.1f} | $\\text{{MWd/kgU}}$ | Irradiation State |
| Outer Cladding Temperature | $T_{{\\text{{clad,out}}}}$ | {t_clad_pred:.1f} | $\\text{{K}}$ | {'VIOLATION' if clad_alert else 'OK (< 1473.15 K)'} |
| Fuel Centerline Temperature | $T_{{\\text{{center}}}}$ | {t_center_pred:.1f} | $\\text{{K}}$ | {'VIOLATION' if melt_alert else 'OK (< 3073.15 K)'} |
| Departure from Nucleate Boiling Ratio | $\\text{{DNBR}}$ | {dnbr_pred:.2f} | $-$ | {'VIOLATION' if dnb_alert else 'OK (≥ 1.30)'} |
"""
    st.markdown(audit_md)

    audit_df = pd.DataFrame([
        {"Parameter": "Average Linear Heat Rate (q'_avg)", "Value": round(q_avg, 2), "Unit": "kW/m", "Status": "Input Operating Point"},
        {"Parameter": "Coolant Inlet Temperature (T_in)", "Value": round(t_in, 1), "Unit": "K", "Status": "Input Operating Point"},
        {"Parameter": "Coolant Mass Flow Rate (m_dot)", "Value": round(m_dot, 2), "Unit": "kg/s", "Status": "Low Flow Watch" if m_dot < 0.15 else "Nominal Flow"},
        {"Parameter": "Axial Inspection Height (z)", "Value": round(z_pos, 2), "Unit": "m", "Status": "Active Slice"},
        {"Parameter": "Fuel Burnup (Bu)", "Value": round(burnup, 1), "Unit": "MWd/kgU", "Status": "Irradiation State"},
        {"Parameter": "Outer Cladding Temperature (T_clad,out)", "Value": round(t_clad_pred, 1), "Unit": "K", "Status": "VIOLATION" if clad_alert else "OK (< 1473.15 K)"},
        {"Parameter": "Fuel Centerline Temperature (T_center)", "Value": round(t_center_pred, 1), "Unit": "K", "Status": "VIOLATION" if melt_alert else "OK (< 3073.15 K)"},
        {"Parameter": "Minimum DNBR", "Value": round(dnbr_pred, 2), "Unit": "-", "Status": "VIOLATION" if dnb_alert else "OK (>= 1.30)"},
    ])

    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    snapshot_payload = {
        "timestamp_utc": timestamp_utc,
        "reactor": "Rooppur NPP VVER-1200 (TVS-2M)",
        "scenario": scenario,
        "inputs": {
            "q_prime_avg_kW_m": q_avg,
            "radial_peaking_factor_Kr": k_radial,
            "q_prime_hot_avg_kW_m": round(q_hot_avg, 2),
            "T_in_K": t_in,
            "m_dot_kg_s": m_dot,
            "z_m": z_pos,
            "burnup_MWd_kgU": burnup,
        },
        "derived_power": {
            "thermal_power_MWt": round(P_thermal_MWt, 2),
            "electrical_power_MWe": round(P_electrical_MWe, 2),
        },
        "predictions": {
            "T_clad_out_K": round(t_clad_pred, 2),
            "T_centerline_K": round(t_center_pred, 2),
            "DNBR": round(dnbr_pred, 3),
            "inference_latency_ms": round(latency_ms, 2),
        },
        "safety_status": "CRITICAL" if is_critical else "NOMINAL",
    }

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Audit CSV",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name=f"rnpp_vver1200_audit_z{z_pos:.2f}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Download State JSON",
            data=json.dumps(snapshot_payload, indent=2).encode("utf-8"),
            file_name=f"rnpp_vver1200_state_z{z_pos:.2f}.json",
            mime="application/json",
            use_container_width=True,
        )



