import numpy as np
import pandas as pd

BASE_FEATURES = ["q_prime_avg", "T_in", "m_dot", "z", "Burnup"]
L_CORE = 3.73
H_TILDE = 4.10
R_FUEL = 0.00380
R_CLAD_IN = 0.00390
R_CLAD_OUT = 0.00455
K_CLAD = 17.5
CP_WATER = 5650.0
T_SAT = 621.55


R_HOLE = 0.00060
ANNULAR_FACTOR = 1.0 - (2.0 * R_HOLE**2 / (R_FUEL**2 - R_HOLE**2)) * np.log(R_FUEL / R_HOLE)


def compute_centerline_from_clad(t_clad_arr, q_local_w, burnup_arr):
    h_gap_est = 5800.0 + burnup_arr * 70.0
    t_clad_in = t_clad_arr + (q_local_w * np.log(R_CLAD_OUT / R_CLAD_IN)) / (2.0 * np.pi * K_CLAD)
    t_fuel_surf = t_clad_in + q_local_w / (2.0 * np.pi * R_FUEL * h_gap_est)
    k_uo2_proxy = np.maximum(
        2.55 - 0.013 * burnup_arr - 0.00022 * np.maximum((q_local_w / 1000.0) - 15.0, 0.0),
        1.25,
    )
    return t_fuel_surf + (q_local_w / (4.0 * np.pi * k_uo2_proxy)) * ANNULAR_FACTOR


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mdot_safe = np.maximum(out["m_dot"], 1e-4)

    shape_factor = (H_TILDE / L_CORE) * np.sin(np.pi * L_CORE / (2.0 * H_TILDE))
    q_peak_kw = out["q_prime_avg"] / ((2.0 / np.pi) * shape_factor)
    axial_cos = np.cos(np.pi * (out["z"] - L_CORE / 2.0) / H_TILDE)

    q_local_kw = np.maximum(q_peak_kw * axial_cos, 0.5)
    q_local_w = q_local_kw * 1000.0
    heat_flux_w_m2 = np.maximum(q_local_w / (2.0 * np.pi * R_CLAD_OUT), 1000.0)

    int_power_kw = (q_peak_kw * H_TILDE / np.pi) * (
        np.sin(np.pi * (out["z"] - L_CORE / 2.0) / H_TILDE)
        + np.sin(np.pi * L_CORE / (2.0 * H_TILDE))
    )
    t_bulk_est = np.minimum(out["T_in"] + (int_power_kw * 1000.0) / (mdot_safe * CP_WATER), T_SAT)
    dist_to_edge = np.minimum(out["z"], L_CORE - out["z"])

    out["axial_cosine"] = axial_cos
    out["dist_to_edge"] = dist_to_edge
    out["q_local_kw"] = q_local_kw
    out["q_local_w"] = q_local_w
    out["heat_flux_mw_m2"] = heat_flux_w_m2 / 1e6
    out["t_bulk_est"] = t_bulk_est
    out["subcooling_est"] = np.maximum(T_SAT - t_bulk_est, 0.0)
    out["power_to_flow"] = out["q_prime_avg"] / mdot_safe
    out["inv_flow"] = 1.0 / mdot_safe
    out["burnup_x_q_local"] = out["Burnup"] * q_local_kw
    out["is_low_flow_regime"] = (out["m_dot"] < 0.12).astype(float)
    return out


class MultiTargetSurrogate:
    def __init__(self, models_dict: dict, feature_cols: list):
        self.models = models_dict
        self.feature_cols = feature_cols

    def _build_X(self, X_raw):
        if isinstance(X_raw, pd.DataFrame):
            df = X_raw.copy()
        else:
            df = pd.DataFrame(X_raw, columns=BASE_FEATURES)
        df = add_physics_features(df)
        return df[self.feature_cols]

    def predict(self, X_raw):
        X_feat = self._build_X(X_raw)
        pred_clad = np.clip(self.models["T_clad_out"].predict(X_feat), 580.0, 1580.0)

        # ১ম ধাপে প্রেডিক্ট করা pred_clad ব্যবহার করে সঠিক সেন্টারলাইন বেসলাইন বের করা
        base_center = compute_centerline_from_clad(
            pred_clad,
            X_feat["q_local_w"].to_numpy(),
            X_feat["Burnup"].to_numpy(),
        )
        res_center = np.clip(self.models["T_centerline_res"].predict(X_feat), -350.0, 350.0)
        pred_center = np.clip(base_center + res_center, 620.0, 3120.0)
        pred_center = np.clip(np.maximum(pred_center, pred_clad + 20.0), 620.0, 3120.0)

        pred_dnbr = np.clip(self.models["DNBR"].predict(X_feat), 0.45, 8.0)
        return np.column_stack([pred_clad, pred_center, pred_dnbr])

