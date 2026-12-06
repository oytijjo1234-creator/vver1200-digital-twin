import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.surrogate_model import BASE_FEATURES, MultiTargetSurrogate, add_physics_features  # noqa: F401

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "vver1200_fuel_pin_data.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_vver1200_surrogate.joblib")
OUT_DIR = os.path.join(PROJECT_ROOT, "report_figures")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_COLS = ["T_clad_out", "T_centerline", "DNBR"]
LABELS = [
    r"$T_{\mathrm{clad,out}}$ (K)",
    r"$T_{\mathrm{centerline}}$ (K)",
    r"$\mathrm{DNBR}$ (-)",
]
MAE_UNITS = [" K", " K", ""]

FEATURE_LABELS = {
    "q_prime_avg": r"Hot-Pin Avg. Heat Rate, $q'_{\mathrm{hot,avg}}$",
    "T_in": r"Coolant Inlet Temp., $T_{\mathrm{in}}$",
    "m_dot": r"Coolant Mass Flow, $\dot{m}$",
    "z": r"Axial Core Height, $z$",
    "Burnup": r"Fuel Burnup, $Bu$",
    "axial_cosine": r"Axial Cosine Flux Shape",
    "dist_to_edge": r"Distance to Core Edge, $d_{\mathrm{edge}}$",
    "q_local_kw": r"Local Heat Rate, $q'(z)$ [kW/m]",
    "q_local_w": r"Local Heat Rate, $q'(z)$ [W/m]",
    "heat_flux_mw_m2": r"Surface Heat Flux, $q''$",
    "t_bulk_est": r"Coolant Bulk Temp., $T_{\mathrm{bulk}}$",
    "subcooling_est": r"Subcooling Margin, $\Delta T_{\mathrm{sub}}$",
    "power_to_flow": r"Power-to-Flow Ratio, $q' / \dot{m}$",
    "inv_flow": r"Inverse Mass Flow, $1 / \dot{m}$",
    "burnup_x_q_local": r"Burnup-Power Coupling, $Bu \cdot q'$",
    "is_low_flow_regime": r"Low-Flow Regime Flag ($\dot{m} < 0.12$)",
}

TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")

# Exact TVS-2M Constants
R_HOLE = 0.00060
R_FUEL = 0.00380
R_CLAD_IN = 0.00390
R_CLAD_OUT = 0.00455
L_CORE = 3.73
H_TILDE = 4.10
D_H = 0.01060
K_CLAD = 17.5
CP_WATER = 5650.0
K_WATER = 0.54
MU_WATER = 8.6e-5
PR_WATER = 0.89
P_MPA = 16.2
T_SAT = 621.55
FLOW_AREA = (np.sqrt(3.0) / 2.0) * (0.01275 ** 2) - np.pi * (R_CLAD_OUT ** 2)
ANNULAR_FACTOR = 1.0 - (2.0 * R_HOLE ** 2 / (R_FUEL ** 2 - R_HOLE ** 2)) * np.log(R_FUEL / R_HOLE)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def _k_uo2_vec(t_arr: np.ndarray, bu_mwd: float) -> np.ndarray:
    t_safe = np.maximum(t_arr, 273.15)
    phonon = 7.54 + 0.0276 * t_safe + 0.05 * bu_mwd
    return (100.0 / phonon) + (6710.0 / (t_safe ** 2.5)) * np.exp(-16349.0 / t_safe)


def _solve_centerline_vec(t_surf_arr: np.ndarray, q_z_arr: np.ndarray, bu_mwd: float) -> np.ndarray:
    out_tc = np.empty_like(t_surf_arr)
    for idx in range(len(t_surf_arr)):
        t_s = float(t_surf_arr[idx])
        target = (float(q_z_arr[idx]) / (4.0 * np.pi)) * ANNULAR_FACTOR
        lo, hi = t_s, 3800.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            grid = np.linspace(t_s, mid, 40)
            integral_val = float(TRAPZ(_k_uo2_vec(grid, bu_mwd), grid))
            if integral_val < target:
                lo = mid
            else:
                hi = mid
        out_tc[idx] = 0.5 * (lo + hi)
    return out_tc


def compute_theoretical_profile(q_kw_m, tin_k, mdot_kg_s, z_arr, bu_mwd):
    q_avg_w = q_kw_m * 1000.0
    shape_factor = (H_TILDE / L_CORE) * np.sin(np.pi * L_CORE / (2.0 * H_TILDE))
    q_peak = q_avg_w / ((2.0 / np.pi) * shape_factor)
    q_z = np.maximum(q_peak * np.cos(np.pi * (z_arr - L_CORE / 2.0) / H_TILDE), 500.0)
    heat_flux = np.maximum(q_z / (2.0 * np.pi * R_CLAD_OUT), 1000.0)

    int_power = (q_peak * H_TILDE / np.pi) * (
        np.sin(np.pi * (z_arr - L_CORE / 2.0) / H_TILDE)
        + np.sin(np.pi * L_CORE / (2.0 * H_TILDE))
    )
    t_bulk = np.minimum(tin_k + int_power / (max(mdot_kg_s, 1e-4) * CP_WATER), T_SAT)

    g_mass = mdot_kg_s / FLOW_AREA
    vel = (mdot_kg_s / 735.0) / FLOW_AREA
    re = np.maximum((735.0 * vel * D_H) / MU_WATER, 1000.0)
    nu = 0.023 * (re ** 0.8) * (PR_WATER ** 0.4)
    h_conv = nu * (K_WATER / D_H)

    subcooling = np.maximum(T_SAT - t_bulk, 0.0)
    flow_penalty = np.minimum(1.0, (mdot_kg_s / 0.18) ** 1.8)
    q_chf = np.maximum(
        (0.85 + 0.12 * (g_mass / 1000.0)) * (1.0 + 0.020 * subcooling) * flow_penalty * 1e6,
        0.25e6,
    )
    dnbr_th = np.clip(q_chf / heat_flux, 0.45, 8.0)

    is_post_chf = (dnbr_th < 1.30) | (mdot_kg_s < 0.12)
    is_snb = (~is_post_chf) & ((t_bulk + heat_flux / h_conv) > T_SAT)

    t_clad_th = np.where(
        is_post_chf,
        t_bulk + heat_flux / (220.0 + mdot_kg_s * 600.0),
        np.where(
            is_snb,
            T_SAT + 22.65 * np.sqrt(np.maximum(heat_flux / 1e6, 0.01)) * np.exp(-P_MPA / 8.7),
            t_bulk + heat_flux / h_conv,
        ),
    )
    t_clad_th = np.clip(t_clad_th, 580.0, 1580.0)

    h_gap_th = 5800.0 + bu_mwd * 70.0
    t_clad_in_th = t_clad_th + (q_z * np.log(R_CLAD_OUT / R_CLAD_IN)) / (2.0 * np.pi * K_CLAD)
    t_fuel_surf_th = t_clad_in_th + q_z / (2.0 * np.pi * R_FUEL * h_gap_th)
    t_center_th = np.clip(_solve_centerline_vec(t_fuel_surf_th, q_z, bu_mwd), 620.0, 3120.0)
    t_center_th = np.clip(np.maximum(t_center_th, t_clad_th + 20.0), 620.0, 3120.0)

    return t_clad_th, t_center_th, dnbr_th, t_bulk, t_clad_in_th, t_fuel_surf_th, is_post_chf, is_snb


def make_figure1_tvs2m_schematic():
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(15.8, 5.2), dpi=300,
        gridspec_kw={"width_ratios": [1.15, 1.25, 1.05], "wspace": 0.28},
    )

    # Panel (a): Concentric Annular Fuel Pin Cross-Section
    ax_a.set_facecolor("#e0f2fe")
    r_hole_v, r_fuel_v, r_gap_v, r_clad_v = 0.65, 3.55, 3.90, 4.55
    ax_a.add_patch(Circle((0, 0), r_clad_v, facecolor="#94a3b8", edgecolor="#1e293b", lw=1.4))
    ax_a.add_patch(Circle((0, 0), r_gap_v, facecolor="#fef08a", edgecolor="#a16207", lw=0.9))
    ax_a.add_patch(Circle((0, 0), r_fuel_v, facecolor="#ea9a77", edgecolor="#7c2d12", lw=1.1))
    ax_a.add_patch(Circle((0, 0), r_hole_v, facecolor="#ffffff", edgecolor="#7c2d12", lw=1.0, ls="--"))

    arrow_kw = dict(arrowstyle="->", color="#0f172a", lw=1.1, shrinkA=2, shrinkB=2)
    lbl_box = dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.94)
    ax_a.annotate("Central Bore\n($r_i = 0.60$ mm)", xy=(-0.45, 0.45), xytext=(-6.8, 5.35),
                  fontsize=8.2, fontweight="bold", ha="left", va="center", bbox=lbl_box, arrowprops=arrow_kw)
    ax_a.annotate("He Gap\n(0.10 mm)", xy=(3.72 * np.cos(0.65), 3.72 * np.sin(0.65)), xytext=(2.8, 5.35),
                  fontsize=8.2, fontweight="bold", ha="left", va="center", bbox=lbl_box, arrowprops=arrow_kw)
    ax_a.annotate(r"$\mathrm{UO_2}$ Pellet" + "\n($r_o = 3.80$ mm)", xy=(-2.0, -1.5), xytext=(-6.8, -5.45),
                  fontsize=8.2, fontweight="bold", ha="left", va="center", bbox=lbl_box, arrowprops=arrow_kw)
    ax_a.annotate("E110 Cladding\n($r = 4.55$ mm)", xy=(4.22 * np.cos(-0.65), 4.22 * np.sin(-0.65)), xytext=(1.5, -5.45),
                  fontsize=8.2, fontweight="bold", ha="left", va="center", bbox=lbl_box, arrowprops=arrow_kw)
    ax_a.text(-6.95, 0.0, "Coolant\n16.2\nMPa", fontsize=7.6, color="#0369a1", fontweight="bold", ha="left", va="center")

    ax_a.set_xlim(-7.2, 7.2)
    ax_a.set_ylim(-6.9, 6.9)
    ax_a.set_aspect("equal")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title("(a) TVS-2M Annular Pin Cross-Section", fontweight="bold", pad=10)

    # Panel (b): Exact Radial Temperature Profile at Nominal Hot Channel Mid-Core
    z_mid = np.array([1.865])
    tc_o, t_cen, _, t_blk, tc_i, t_fs, _, _ = compute_theoretical_profile(22.77, 571.4, 0.35, z_mid, 0.0)
    tc_o, t_cen, t_blk, tc_i, t_fs = tc_o[0], t_cen[0], t_blk[0], tc_i[0], t_fs[0]

    r_f = np.linspace(0.60, 3.80, 60)
    denom = 1.0 - (R_HOLE / R_FUEL) ** 2 - 2.0 * (R_HOLE / R_FUEL) ** 2 * np.log(R_FUEL / R_HOLE)
    num = 1.0 - (r_f / 3.80) ** 2 + 2.0 * (0.60 / 3.80) ** 2 * np.log(r_f / 3.80)
    t_f = t_fs + (t_cen - t_fs) * (num / denom)

    ax_b.axvspan(0.0, 0.60, color="#f8fafc", alpha=1.0, label="Bore")
    ax_b.axvspan(0.60, 3.80, color="#fed7aa", alpha=0.45, label=r"$\mathrm{UO_2}$ Pellet")
    ax_b.axvspan(3.80, 3.95, color="#fef08a", alpha=0.90, label="He Gap")
    ax_b.axvspan(3.95, 4.55, color="#cbd5e1", alpha=0.70, label="E110 Clad")
    ax_b.axvspan(4.55, 5.20, color="#bae6fd", alpha=0.55, label="Coolant")

    ax_b.plot([0.0, 0.60], [t_cen, t_cen], color="#dc2626", lw=2.2, ls="--")
    ax_b.plot(r_f, t_f, color="#dc2626", lw=2.5)
    ax_b.plot([3.80, 3.95], [t_fs, tc_i], color="#d97706", lw=2.2)
    ax_b.plot([3.95, 4.55], [tc_i, tc_o], color="#0284c7", lw=2.4)
    ax_b.plot([4.55, 5.10], [tc_o, t_blk], color="#0369a1", lw=2.0, ls=":")

    box_kw = dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.94)
    ax_b.annotate(rf"$T_{{\mathrm{{center}}}} = {t_cen:.0f}$ K", xy=(0.60, t_cen), xytext=(1.05, t_cen + 55),
                  fontsize=8.3, fontweight="bold", color="#991b1b", bbox=box_kw,
                  arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0))
    ax_b.annotate(rf"$T_{{\mathrm{{fuel,surf}}}} = {t_fs:.0f}$ K", xy=(3.80, t_fs), xytext=(1.95, t_fs + 230),
                  fontsize=8.2, color="#92400e", bbox=box_kw,
                  arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.0))
    ax_b.annotate(rf"$T_{{\mathrm{{clad,out}}}} = {tc_o:.0f}$ K", xy=(4.55, tc_o), xytext=(1.55, 745),
                  fontsize=8.2, color="#075985", bbox=box_kw,
                  arrowprops=dict(arrowstyle="->", color="#075985", lw=1.0))
    ax_b.annotate(rf"$T_{{\mathrm{{bulk}}}} = {t_blk:.0f}$ K", xy=(4.95, t_blk), xytext=(2.10, 485),
                  fontsize=8.2, color="#0369a1", bbox=box_kw,
                  arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.0))

    ax_b.set_xlim(0.0, 5.20)
    ax_b.set_ylim(430, t_cen + 220)
    ax_b.set_xlabel(r"Radial Position, $r$ (mm)")
    ax_b.set_ylabel(r"Temperature, $T$ (K)")
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", ncol=1, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    ax_b.set_title(r"(b) Exact Radial Profile ($z = 1.87$ m)", fontweight="bold", pad=10)

    # Panel (c): Axial Channel & Heat Transfer Regimes
    z_ax = np.linspace(0.0, L_CORE, 200)
    shape_f = (H_TILDE / L_CORE) * np.sin(np.pi * L_CORE / (2.0 * H_TILDE))
    q_norm = np.cos(np.pi * (z_ax - L_CORE / 2.0) / H_TILDE) / ((2.0 / np.pi) * shape_f)

    ax_c.axhspan(0.0, 1.35, color="#e0f2fe", alpha=0.65)
    ax_c.axhspan(1.35, 2.75, color="#fef9c3", alpha=0.60)
    ax_c.axhspan(2.75, L_CORE, color="#fee2e2", alpha=0.65)

    ax_c.add_patch(Rectangle((0.12, 0.0), 0.16, L_CORE, facecolor="#94a3b8", edgecolor="#1e293b", lw=1.2))
    ax_c.add_patch(Rectangle((0.155, 0.0), 0.09, L_CORE, facecolor="#ea9a77", edgecolor="none"))

    x_curve = 0.34 + 0.25 * (q_norm / q_norm.max())
    ax_c.plot(x_curve, z_ax, color="#1d4ed8", lw=2.3)

    ax_c.axhline(1.35, color="#475569", ls="--", lw=0.9)
    ax_c.axhline(2.75, color="#475569", ls="--", lw=0.9)

    ax_c.text(0.66, 0.67, "Single-Phase\nForced Convection", fontsize=8.0, fontweight="bold", color="#0369a1", va="center")
    ax_c.text(0.66, 2.05, "Subcooled\nNucleate Boiling", fontsize=8.0, fontweight="bold", color="#a16207", va="center")
    ax_c.text(0.66, 3.24, "DNB / Post-CHF\nRisk Zone", fontsize=8.0, fontweight="bold", color="#b91c1c", va="center")
    ax_c.text(0.46, 1.86, r"$q'(z)$", fontsize=9.0, fontweight="bold", color="#1d4ed8", ha="center",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#93c5fd", alpha=0.92))

    ax_c.annotate("", xy=(0.05, 0.68), xytext=(0.05, 0.06),
                  arrowprops=dict(arrowstyle="->", color="#0284c7", lw=2.2))
    ax_c.set_xlabel(r"Coolant Inlet ($\dot{m},\ T_{\mathrm{in}}$)  $\uparrow$  Upward Flow",
                    fontsize=8.8, fontweight="bold", color="#0369a1")

    ax_c.set_xlim(0.0, 1.28)
    ax_c.set_ylim(0.0, L_CORE)
    ax_c.set_xticks([])
    ax_c.set_ylabel(r"Axial Core Height, $z$ (m)")
    ax_c.set_title("(c) Axial Channel & Heat Transfer Regimes", fontweight="bold", pad=10)

    fig.savefig(os.path.join(OUT_DIR, "fig1_tvs2m_schematic.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def make_figure2_architecture_flowchart():
    fig, ax = plt.subplots(figsize=(15.2, 5.0), dpi=300)
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 36)
    ax.axis("off")

    ax.text(52, 33.8, "Physics-Informed Cascaded ML Digital Twin Architecture (VVER-1200 TVS-2M)",
            ha="center", va="center", fontsize=13.0, fontweight="bold", color="#0f172a")

    def draw_box(x, y, w, h, title, body, edge="#1e3a8a", face="#f8fafc", title_bg="#1e3a8a", header_h=4.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
                                    facecolor=face, edgecolor=edge, lw=1.6))
        ax.add_patch(FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.25,rounding_size=0.7",
                                    facecolor=title_bg, edgecolor=edge, lw=1.0))
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="white")
        ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center",
                fontsize=8.2, color="#1e293b", linespacing=1.55)

    draw_box(
        1.0, 2.5, 22.5, 27.0,
        "Stage 1: Physics Corpus",
        "1,000,000 TVS-2M States\n"
        r"Hexagonal $A_{\mathrm{flow}} = 7.57 \times 10^{-5}\ \mathrm{m}^2$" + "\n"
        r"Annular Bore ($F = 0.9056$)" + "\n"
        r"Hydraulic Dia. $D_h = 10.60$ mm" + "\n"
        "Dittus-Boelter & SNB\n"
        r"Fink $\mathrm{UO_2}$ Kirchhoff Integral",
        edge="#1e3a8a", title_bg="#1e3a8a",
    )

    draw_box(
        26.8, 2.5, 21.0, 27.0,
        "Stage 2: Physics Features",
        "16 Engineered Features\n"
        r"Axial Cosine & Local $q'(z)$" + "\n"
        r"Capped $T_{\mathrm{bulk}} \leq T_{\mathrm{sat}}$" + "\n"
        r"Subcooling Margin $\Delta T_{\mathrm{sub}}$" + "\n"
        r"Power-to-Flow ($q' / \dot{m}$)" + "\n"
        r"Low-Flow Flag ($\dot{m} < 0.12$)",
        edge="#0f766e", title_bg="#0f766e",
    )

    ax.add_patch(FancyBboxPatch((51.0, 2.0), 27.0, 28.0, boxstyle="round,pad=0.25,rounding_size=0.9",
                                facecolor="#f1f5f9", edgecolor="#334155", lw=1.6))
    ax.text(64.5, 28.4, "Stage 3: Cascaded Multi-Output XGBoost",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")

    draw_box(
        52.4, 15.8, 24.2, 10.6,
        "Stage 3A: Boundary Regressors",
        r"Predict $T_{\mathrm{clad,out}}^{\mathrm{ML}}$ & $\mathrm{DNBR}^{\mathrm{ML}}$" + "\n"
        "Early-Stopped XGBoost (Depth 9)",
        edge="#0369a1", face="#ffffff", title_bg="#0369a1", header_h=3.6,
    )
    draw_box(
        52.4, 3.0, 24.2, 10.6,
        "Stage 3B: Cascaded Centerline",
        r"$T_{\mathrm{center}}^{\mathrm{base}}(T_{\mathrm{clad,out}}^{\mathrm{ML}}) + \Delta T_{\mathrm{res}}$" + "\n"
        r"Bound: $T_{\mathrm{center}} \geq T_{\mathrm{clad,out}} + 20$ K",
        edge="#b91c1c", face="#ffffff", title_bg="#b91c1c", header_h=3.6,
    )

    draw_box(
        81.2, 2.5, 21.8, 27.0,
        "Stage 4: Digital Twin UI",
        "Streamlit + Plotly Console\n"
        "35-Node Unified Axial Mesh\n"
        r"Radial Peaking Control ($K_r$)" + "\n"
        "3D Cutaway + K / °C Hover\n"
        "Live ML vs. Physics Error\n"
        "Alert-Only AI Safety Pop-Up",
        edge="#334155", title_bg="#334155",
    )

    for (x1, y1, x2, y2) in [(23.8, 16.0, 26.5, 16.0), (48.1, 16.0, 50.7, 16.0), (78.3, 16.0, 80.9, 16.0)]:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5",
                                     color="#0f172a", lw=1.8))
    ax.add_patch(FancyArrowPatch((64.5, 15.5), (64.5, 13.9), arrowstyle="-|>,head_length=5,head_width=3.0",
                                 color="#b91c1c", lw=1.8))

    fig.savefig(os.path.join(OUT_DIR, "fig2_architecture_flowchart.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    make_figure1_tvs2m_schematic()
    make_figure2_architecture_flowchart()

    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    _, df_temp = train_test_split(df, test_size=0.20, random_state=42)
    _, df_test = train_test_split(df_temp, test_size=0.50, random_state=42)

    X_test = df_test[BASE_FEATURES].to_numpy()
    t0 = time.perf_counter()
    preds = model.predict(X_test)
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_35_ms = (total_ms / len(df_test)) * 35.0

    # Table 4
    print("\n=== TABLE 4: STAGE C OVERALL METRICS (Zero-Leakage Held-Out Test Set) ===")
    print(f"Total Rows: {len(df):,} | Test Rows: {len(df_test):,} | Avg 35-Node Batch Latency: {per_35_ms:.2f} ms\n")
    rows = []
    for idx, col in enumerate(TARGET_COLS):
        y_true = df_test[col].to_numpy()
        y_hat = preds[:, idx]
        mae = mean_absolute_error(y_true, y_hat)
        rmse = np.sqrt(mean_squared_error(y_true, y_hat))
        r2 = r2_score(y_true, y_hat)
        mape = np.mean(np.abs((y_true - y_hat) / np.maximum(np.abs(y_true), 1e-6))) * 100.0
        acc = 100.0 - mape
        max_e = np.max(np.abs(y_true - y_hat))
        rows.append((col, acc, r2, mae, rmse, max_e))
        print(f"| {col} | {acc:.3f}% | {r2:.5f} | {mae:.4f} | {rmse:.4f} | {max_e:.4f} |")

    # Table 5
    dnbr_true = df_test["DNBR"].to_numpy()
    mdot_true = df_test["m_dot"].to_numpy()
    tclad_true = df_test["T_clad_out"].to_numpy()

    mask_post = (dnbr_true < 1.30) | (mdot_true < 0.12)
    mask_snb = (~mask_post) & (tclad_true > T_SAT)
    mask_sp = (~mask_post) & (~mask_snb)

    print("\n=== TABLE 5: REGIME-STRATIFIED HELD-OUT ERROR BREAKDOWN ===")
    for name, m in [
        ("1. Single-Phase Forced Convection", mask_sp),
        ("2. Subcooled Nucleate Boiling", mask_snb),
        ("3. Post-CHF / Low-Flow Crisis", mask_post),
    ]:
        if np.sum(m) > 0:
            mae_cl = mean_absolute_error(df_test["T_clad_out"].to_numpy()[m], preds[m, 0])
            mae_ce = mean_absolute_error(df_test["T_centerline"].to_numpy()[m], preds[m, 1])
            mae_dn = mean_absolute_error(df_test["DNBR"].to_numpy()[m], preds[m, 2])
            print(f"| {name} | {int(np.sum(m)):,} | {mae_cl:.2f} K | {mae_ce:.2f} K | {mae_dn:.4f} |")

    # Table 6
    z_full = np.linspace(0.08, 3.68, 45)
    _, _, _, t_bulk_avg, _, _, _, _ = compute_theoretical_profile(16.87, 571.4, 0.35, z_full, 0.0)
    batch_hot = np.column_stack([
        np.full_like(z_full, 16.87 * 1.35),
        np.full_like(z_full, 571.4),
        np.full_like(z_full, 0.35),
        z_full,
        np.zeros_like(z_full),
    ])
    p_hot = model.predict(batch_hot)
    print("\n=== TABLE 6: NOMINAL VVER-1200 BENCHMARK OUTPUTS (q'_avg=16.87 kW/m, m_dot=0.35 kg/s) ===")
    print(f"Core-Average Coolant Outlet T_out     : {t_bulk_avg[-1]:.1f} K ({t_bulk_avg[-1] - 273.15:.1f} °C)")
    print(f"Hot-Channel Peak T_clad,out (K_r=1.35): {np.max(p_hot[:, 0]):.1f} K ({np.max(p_hot[:, 0]) - 273.15:.1f} °C)")
    print(f"Hot-Channel Peak T_center (K_r=1.35)  : {np.max(p_hot[:, 1]):.1f} K ({np.max(p_hot[:, 1]) - 273.15:.1f} °C)")
    print(f"Hot-Channel Minimum DNBR (K_r=1.35)   : {np.min(p_hot[:, 2]):.2f}")

    # Figure 3: Parity Plots
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=300, gridspec_kw={"wspace": 0.28})
    colors = ["#0284c7", "#dc2626", "#16a34a"]
    for i, ax in enumerate(axes):
        y_true = df_test[TARGET_COLS[i]].to_numpy()
        y_hat = preds[:, i]
        ax.scatter(y_true, y_hat, s=6, alpha=0.25, color=colors[i], edgecolors="none")
        lims = [min(y_true.min(), y_hat.min()), max(y_true.max(), y_hat.max())]
        ax.plot(lims, lims, "k--", lw=1.3, label=r"Ideal $y = x$")
        ax.set_xlabel(f"True Physics {LABELS[i]}", fontweight="bold")
        ax.set_ylabel(f"ML Predicted {LABELS[i]}", fontweight="bold")
        ax.set_title(f"{LABELS[i]}\n" + rf"$R^2 = {rows[i][2]:.5f}$,  MAE = {rows[i][3]:.3f}{MAE_UNITS[i]}",
                     fontweight="bold", pad=8)
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    fig.savefig(os.path.join(OUT_DIR, "fig3_parity_plots.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # Figure 4: Axial ML vs Physics Verification (Zero-Overlap Headroom + Realistic EOC Hot Channel)
    scenarios = [
        (r"Nominal Baseload Hot Channel ($K_r = 1.35$, BOL)", 16.5 * 1.35, 571.4, 0.35, 0.0),
        (r"High-Burnup EOC Hot Channel ($K_r = 1.35$, $Bu = 45$ MWd/kgU)", 18.5 * 1.35, 572.0, 0.35, 45.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7.2), dpi=300, sharex=True,
                             gridspec_kw={"wspace": 0.22, "hspace": 0.14})
    for col_i, (title, q_v, tin_v, m_v, bu_v) in enumerate(scenarios):
        batch = np.column_stack([
            np.full_like(z_full, q_v),
            np.full_like(z_full, tin_v),
            np.full_like(z_full, m_v),
            z_full,
            np.full_like(z_full, bu_v),
        ])
        p_ml = model.predict(batch)
        tc_th, tcen_th, *_ = compute_theoretical_profile(q_v, tin_v, m_v, z_full, bu_v)

        axes[0, col_i].plot(z_full, p_ml[:, 1], color="#dc2626", lw=2.3, label=r"$T_{\mathrm{center}}$ (ML)")
        axes[0, col_i].plot(z_full, tcen_th, color="#1e293b", lw=1.6, ls="--", label=r"$T_{\mathrm{center}}$ (Physics)")
        axes[0, col_i].plot(z_full, p_ml[:, 0], color="#0284c7", lw=2.3, label=r"$T_{\mathrm{clad,out}}$ (ML)")
        axes[0, col_i].plot(z_full, tc_th, color="#64748b", lw=1.6, ls=":", label=r"$T_{\mathrm{clad,out}}$ (Physics)")
        y_peak = float(max(p_ml[:, 1].max(), tcen_th.max()))
        axes[0, col_i].set_ylim(500.0, y_peak * 1.26)
        axes[0, col_i].set_title(title, fontweight="bold", pad=9)
        axes[0, col_i].set_ylabel(r"Temperature, $T$ (K)", fontweight="bold")
        axes[0, col_i].grid(True, ls=":", alpha=0.5)
        axes[0, col_i].legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95)

        err_cen = np.abs(p_ml[:, 1] - tcen_th)
        err_cld = np.abs(p_ml[:, 0] - tc_th)
        axes[1, col_i].plot(z_full, err_cen, color="#ea580c", lw=2.1, label=r"$|\Delta T_{\mathrm{center}}|$")
        axes[1, col_i].plot(z_full, err_cld, color="#0284c7", lw=2.1, label=r"$|\Delta T_{\mathrm{clad,out}}|$")
        err_peak = float(max(err_cen.max(), err_cld.max(), 5.0))
        axes[1, col_i].set_ylim(0.0, err_peak * 1.28)
        axes[1, col_i].set_xlabel(r"Axial Core Height, $z$ (m)", fontweight="bold")
        axes[1, col_i].set_ylabel(r"Abs. Error, $|\Delta T|$ (K)", fontweight="bold")
        axes[1, col_i].grid(True, ls=":", alpha=0.5)
        axes[1, col_i].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    fig.savefig(os.path.join(OUT_DIR, "fig4_axial_validation.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # Figure 5: Sensitivity Sweeps (Nominal Sub-DNB Hot Channel + Dual-Axis Burnup Sweep)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=300, gridspec_kw={"wspace": 0.28})

    # Left: Flow Starvation Sweep at Nominal VVER-1200 Hot Channel (16.87 * 1.35 = 22.8 kW/m)
    m_vals = np.linspace(0.05, 0.45, 50)
    X_m = np.column_stack([np.full(50, 16.87 * 1.35), np.full(50, 571.4), m_vals, np.full(50, 2.0), np.full(50, 15.0)])
    p_m = model.predict(X_m)
    ax1.plot(m_vals, p_m[:, 2], color="#16a34a", lw=2.4, label=r"Predicted $\mathrm{DNBR}$")
    ax1.axhline(1.30, color="#dc2626", ls="--", lw=1.6, label=r"Regulatory Limit ($\mathrm{DNBR} = 1.30$)")
    ax1.axvline(0.12, color="#f59e0b", ls=":", lw=1.7, label=r"Low-Flow Regime ($\dot{m} = 0.12$ kg/s)")
    ax1.axvline(0.35, color="#64748b", ls="-.", lw=1.2, alpha=0.75, label=r"Nominal Flow ($\dot{m} = 0.35$ kg/s)")
    ax1.set_xlabel(r"Coolant Mass Flow Rate, $\dot{m}$ (kg/s)", fontweight="bold")
    ax1.set_ylabel(r"$\mathrm{DNBR}$ (-)", fontweight="bold")
    ax1.set_title(r"Flow Starvation Sweep (Hot Pin: $22.8$ kW/m, $z = 2.0$ m)", fontweight="bold", pad=9)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    # Right: Burnup Thermal Sweep at Sub-DNB Hot Channel (24.5 kW/m, m_dot = 0.35 kg/s) with Dual Y-Axes
    bu_vals = np.linspace(0.0, 60.0, 50)
    X_bu = np.column_stack([np.full(50, 24.5), np.full(50, 571.4), np.full(50, 0.35), np.full(50, 2.0), bu_vals])
    p_bu = model.predict(X_bu)
    l1 = ax2.plot(bu_vals, p_bu[:, 1], color="#dc2626", lw=2.4, label=r"$T_{\mathrm{center}}$ (Left Axis)")
    ax2.set_xlabel(r"Fuel Burnup, $Bu$ (MWd/kgU)", fontweight="bold")
    ax2.set_ylabel(r"Fuel Centerline Temp., $T_{\mathrm{center}}$ (K)", color="#b91c1c", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")
    ax2.set_ylim(float(p_bu[:, 1].min()) - 45.0, float(p_bu[:, 1].max()) + 65.0)
    ax2.grid(True, ls=":", alpha=0.5)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(bu_vals, p_bu[:, 0], color="#0284c7", lw=2.2, ls="--", label=r"$T_{\mathrm{clad,out}}$ (Right Axis)")
    ax2_r.set_ylabel(r"Outer Cladding Temp., $T_{\mathrm{clad,out}}$ (K)", color="#0369a1", fontweight="bold")
    ax2_r.tick_params(axis="y", labelcolor="#0369a1")
    ax2_r.set_ylim(float(p_bu[:, 0].min()) - 30.0, float(p_bu[:, 0].max()) + 30.0)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.95)
    ax2.set_title(r"Burnup Thermal Sweep (Hot Pin: $24.5$ kW/m, $\dot{m} = 0.35$ kg/s)", fontweight="bold", pad=9)

    fig.savefig(os.path.join(OUT_DIR, "fig5_sensitivity_sweep.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    # Figure 6: Feature Importance (Clean Academic Labels, Wide Spacing)
    feat_names = model.feature_cols
    imp_clad = model.models["T_clad_out"].feature_importances_
    imp_res = model.models["T_centerline_res"].feature_importances_
    imp_dnbr = model.models["DNBR"].feature_importances_
    order = np.argsort((imp_clad + imp_res + imp_dnbr) / 3.0)

    fig, ax = plt.subplots(figsize=(10.8, 7.4), dpi=300)
    y_pos = np.arange(len(feat_names))
    ax.barh(y_pos - 0.26, imp_clad[order], height=0.25, color="#0284c7", label=r"$T_{\mathrm{clad,out}}$")
    ax.barh(y_pos,        imp_res[order],  height=0.25, color="#dc2626", label=r"$T_{\mathrm{center}}$ Residual")
    ax.barh(y_pos + 0.26, imp_dnbr[order], height=0.25, color="#16a34a", label=r"$\mathrm{DNBR}$")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([FEATURE_LABELS.get(feat_names[i], feat_names[i]) for i in order], fontsize=9.5)
    ax.set_xlabel("Normalized Gain-Based Feature Importance", fontweight="bold")
    ax.set_title("Physics-Informed Feature Importance Across Cascaded XGBoost Models", fontweight="bold", pad=12)
    max_imp = float(max(imp_clad.max(), imp_res.max(), imp_dnbr.max()))
    ax.set_xlim(0.0, max_imp * 1.12)
    ax.grid(True, axis="x", ls=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig6_feature_importance.png"), dpi=300, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)

    print(f"\n[DONE] Saved all 6 publication-grade 300-DPI figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()


