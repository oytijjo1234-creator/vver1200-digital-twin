import os
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq

# =======================================================================
# VVER-1200 / TVS-2M আসল কোর ও থার্মাল-হাইড্রোলিক কনস্ট্যান্ট
# =======================================================================
R_FUEL, R_CLAD_IN, R_CLAD_OUT = 0.00380, 0.00390, 0.00455 # মিটারে
L_CORE, H_TILDE, D_H = 3.73, 4.10, 0.01060                 # কোর উচ্চতা ও হাইড্রোলিক ডায়ামিটার
K_CLAD = 17.5                                              # E110 (Zr-1%Nb) পরিবাহিতা (W/m-K)
CP_WATER = 5650.0                                          # 16.2 MPa চাপে কুল্যান্টের Cp (J/kg-K)
K_WATER = 0.54                                             # কুল্যান্টের k (W/m-K)
MU_WATER = 8.6e-5                                          # ডায়নামিক সান্দ্রতা (Pa-s)
PR_WATER = 0.89                                            # Prandtl Number
P_MPA, T_SAT = 16.2, 621.55                                # 16.2 MPa চাপে পানির স্ফুটনাঙ্ক (348.4 °C)

# ট্রায়াঙ্গুলার পিচ অনুযায়ী সিঙ্গেল ফুয়েল রডের কুল্যান্ট ফ্লো এরিয়া (m^2)
FLOW_AREA = (np.sqrt(3) / 2.0) * (0.01275**2) - np.pi * (R_CLAD_OUT**2)

R_HOLE = 0.00060
ANNULAR_FACTOR = 1.0 - (2.0 * R_HOLE**2 / (R_FUEL**2 - R_HOLE**2)) * np.log(R_FUEL / R_HOLE)


def k_uo2(T, burnup):
    """Fink / IAEA স্ট্যান্ডার্ড অনুযায়ী UO2 এর নন-লিনিয়ার তাপ পরিবাহিতা"""
    T = max(T, 273.15)
    phonon = 7.54 + 0.0276 * T + 0.05 * burnup
    return (100.0 / phonon) + (6710.0 / (T**2.5)) * np.exp(-16349.0 / T)

def solve_centerline(t_surf, q_z, burnup):
    """Fourier's Conduction Law ইন্টিগ্রাল সমাধান করে ফুয়েলের কেন্দ্রবিন্দুর তাপমাত্রা"""
    target = (q_z / (4.0 * np.pi)) * ANNULAR_FACTOR
    def obj(tc):
        val, _ = quad(lambda T: k_uo2(T, burnup), t_surf, tc)
        return val - target
    try:
        return brentq(obj, t_surf, 3800.0)
    except:
        return t_surf + (q_z / (4.0 * np.pi * 2.8))

def generate_benchmark_dataset(n_samples=25000, save_path="data/vver1200_fuel_pin_data.csv"):
    np.random.seed(42)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"[*] Generating {n_samples} High-Fidelity Physics-Informed VVER-1200 states...")

    # ৫টি ইনপুট প্যারামিটারের সুষম স্যাম্পলিং
    q_avg_s = np.random.uniform(10.0e3, 50.0e3, n_samples) # W/m (10 to 40 kW/m)
    t_in_s = np.random.uniform(560.0, 582.0, n_samples)    # K (কুল্যান্ট ইনলেট)
    m_dot_s = np.random.uniform(0.04, 0.45, n_samples)     # kg/s (0.04 এ চরম পাম্প ট্রিপ)
    z_s = np.random.uniform(0.08, 3.65, n_samples)         # m (অ্যাক্সিয়াল উচ্চতা)
    bu_s = np.random.uniform(0.0, 60.0, n_samples)         # MWd/kgU (বার্নআপ)

    records = []
    for i in range(n_samples):
        q_avg, t_in, m_dot, z, bu = q_avg_s[i], t_in_s[i], m_dot_s[i], z_s[i], bu_s[i]

        # ১. Chopped Cosine Axial Profile
        shape_factor = (H_TILDE / L_CORE) * np.sin(np.pi * L_CORE / (2.0 * H_TILDE))
        q_peak = q_avg / (2.0 / np.pi * shape_factor)
        q_z = q_peak * np.cos(np.pi * (z - L_CORE / 2.0) / H_TILDE)
        heat_flux = max(q_z / (2.0 * np.pi * R_CLAD_OUT), 1000.0) # W/m^2

        # ২. Coolant Bulk Enthalpy Rise
        int_power = (q_peak * H_TILDE / np.pi) * (np.sin(np.pi * (z - L_CORE / 2.0) / H_TILDE) + np.sin(np.pi * L_CORE / (2.0 * H_TILDE)))
        t_bulk = min(t_in + int_power / (m_dot * CP_WATER), T_SAT)

        # ৩. Dittus-Boelter Convective HTC
        g_mass = m_dot / FLOW_AREA
        vel = (m_dot / 735.0) / FLOW_AREA
        re = max((735.0 * vel * D_H) / MU_WATER, 1000.0)
        nu = 0.023 * (re**0.8) * (PR_WATER**0.4)
        h_conv = nu * (K_WATER / D_H)

        # ৪. Calibrated VVER Hot-Channel CHF Correlation (DNBR benchmark: 2.2 - 2.8 at nominal)
        subcooling = max(T_SAT - t_bulk, 0.0)
        flow_penalty = min(1.0, (m_dot / 0.18)**1.8)
        q_chf = (0.85 + 0.12 * (g_mass / 1000.0)) * (1.0 + 0.020 * subcooling) * flow_penalty * 1e6
        q_chf = max(q_chf, 0.25e6)
        dnbr = q_chf / heat_flux

        # ৫. Clad Temperature Physics Regimes
        if dnbr < 1.30 or m_dot < 0.12:
            # Post-CHF Film Boiling (তীব্র তাপমাত্রা বৃদ্ধি)
            h_post = 220.0 + (m_dot * 600.0)
            t_clad_out = t_bulk + (heat_flux / h_post)
        elif t_bulk + (heat_flux / h_conv) > T_SAT:
            # Subcooled Nucleate Boiling (Jens-Lottes/Thom: সারফেস স্ফুটনাঙ্কের সামান্য ওপরে ক্ল্যাম্প থাকে)
            wall_superheat = 22.65 * np.sqrt(max(heat_flux / 1e6, 0.01)) * np.exp(-P_MPA / 8.7)
            t_clad_out = T_SAT + wall_superheat
        else:
            # Single-Phase Forced Convection
            t_clad_out = t_bulk + (heat_flux / h_conv)

        # ৬. Helium Gap ও Fuel Pellet Conduction
        h_gap = 5800.0 + (bu * 70.0)
        t_clad_in = t_clad_out + (q_z * np.log(R_CLAD_OUT / R_CLAD_IN)) / (2.0 * np.pi * K_CLAD)
        t_fuel_surf = t_clad_in + q_z / (2.0 * np.pi * R_FUEL * h_gap)
        t_centerline = solve_centerline(t_fuel_surf, q_z, bu)

        # বাস্তবসম্মত থার্মাল বাউন্ডের মধ্যে রাখা (অবাস্তব >8000 K আউটলায়ার রোধে)
        t_clad_out = float(np.clip(t_clad_out, 580.0, 1580.0))
        t_centerline = float(np.clip(max(t_centerline, t_clad_out + 20.0), 620.0, 3120.0))

        records.append({
            'q_prime_avg': q_avg / 1000.0,
            'T_in': t_in,
            'm_dot': m_dot,
            'z': z,
            'Burnup': bu,
            'DNBR': min(dnbr, 8.0),
            'T_clad_out': t_clad_out,
            'T_centerline': t_centerline
        })

        if (i + 1) % 5000 == 0:
            print(f"[*] Generated {i + 1}/{n_samples} samples...")

    pd.DataFrame(records).to_csv(save_path, index=False)
    print(f"\n[DONE] Successfully saved {len(records):,} VVER-1200 states to {save_path}")

if __name__ == "__main__":
    generate_benchmark_dataset(1000000)


