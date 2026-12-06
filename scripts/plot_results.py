#!/usr/bin/env python3
"""
plot_results.py
===============
Generate publication-quality (300 DPI) figures from the ML surrogate results.

Figures saved to results/:
  1) parity_plot.png          - True vs Predicted for both outputs
  2) residual_distribution.png - Histogram of prediction residuals
  3) feature_importance.png   - Bar chart of feature importances
  4) inference_speed.png      - Latency / speedup comparison bar chart
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json

# -- Style -------------------------------------------------------------------
sns.set_theme(style='whitegrid', font_scale=1.15)
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
})

RESULTS_DIR = "results"
TARGET_COLS = ['T_clad_out_K', 'T_fuel_centerline_K']
NICE_NAMES  = {
    'T_clad_out_K':        'Clad Outer Temperature (K)',
    'T_fuel_centerline_K': 'Fuel Centreline Temperature (K)',
}


def plot_parity(pred_df):
    """(a) Parity plot - True vs Predicted for each target, per model."""
    models = pred_df['model'].unique()
    n_models = len(models)

    fig, axes = plt.subplots(n_models, 2, figsize=(12, 5 * n_models),
                             squeeze=False)

    for i, model in enumerate(models):
        mdf = pred_df[pred_df['model'] == model]
        for j, col in enumerate(TARGET_COLS):
            ax = axes[i, j]
            true_vals = mdf[f'true_{col}'].values
            pred_vals = mdf[f'pred_{col}'].values

            ax.scatter(true_vals, pred_vals, alpha=0.35, s=12,
                       edgecolors='none', c='steelblue')

            # Perfect-prediction line
            lo = min(true_vals.min(), pred_vals.min())
            hi = max(true_vals.max(), pred_vals.max())
            margin = (hi - lo) * 0.03
            ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
                    'r--', lw=1.5, label='y = x')
            ax.set_xlim(lo - margin, hi + margin)
            ax.set_ylim(lo - margin, hi + margin)

            r2 = 1 - np.sum((true_vals - pred_vals)**2) / np.sum((true_vals - true_vals.mean())**2)
            ax.set_xlabel(f'True {NICE_NAMES[col]}')
            ax.set_ylabel(f'Predicted {NICE_NAMES[col]}')
            ax.set_title(f'{model}  |  {NICE_NAMES[col]}\n$R^2$ = {r2:.6f}')
            ax.legend(loc='upper left', fontsize=9)
            ax.set_aspect('equal', adjustable='box')

    fig.suptitle('Parity Plots: True vs. ML-Predicted Temperatures',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'parity_plot.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved -> {path}")


def plot_residuals(pred_df):
    """(b) Residual error distribution."""
    models = pred_df['model'].unique()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for j, col in enumerate(TARGET_COLS):
        ax = axes[j]
        for model in models:
            mdf = pred_df[pred_df['model'] == model]
            residuals = mdf[f'pred_{col}'].values - mdf[f'true_{col}'].values
            ax.hist(residuals, bins=50, alpha=0.55, label=model, density=True)

        ax.axvline(0, color='k', ls='--', lw=1)
        ax.set_xlabel(f'Residual (K) - {NICE_NAMES[col]}')
        ax.set_ylabel('Density')
        ax.set_title(f'Residual Distribution - {NICE_NAMES[col]}')
        ax.legend(fontsize=9)

    fig.suptitle('Prediction Residual Distributions',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'residual_distribution.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved -> {path}")


def plot_feature_importance():
    """(c) Feature importance bar chart."""
    csv_path = os.path.join(RESULTS_DIR, 'feature_importances.csv')
    if not os.path.exists(csv_path):
        print("[plot] No feature_importances.csv found - skipping.")
        return

    imp_df = pd.read_csv(csv_path)

    nice_features = {
        'q_prime_W_m':  "Linear Heat Rate\n(q', W/m)",
        'T_in_K':       "Coolant Inlet Temp\n(T_in, K)",
        'm_dot_kg_s':   "Mass Flow Rate\n(m_dot, kg/s)",
    }
    imp_df['feature_nice'] = imp_df['feature'].map(nice_features)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette('viridis', len(imp_df))
    bars = ax.barh(imp_df['feature_nice'], imp_df['importance'], color=colors,
                   edgecolor='black', linewidth=0.5)

    for bar, val in zip(bars, imp_df['importance']):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=10)

    ax.set_xlabel('Relative Importance')
    ax.set_title('Feature Importance (Best Model)', fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'feature_importance.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved -> {path}")


def plot_inference_speed():
    """(d) Latency / speedup comparison bar chart."""
    json_path = os.path.join(RESULTS_DIR, 'metrics.json')
    with open(json_path) as f:
        data = json.load(f)

    metrics = data['metrics']
    phys_time = data['physics_time_per_sample_us']

    names    = [m['model'] for m in metrics]
    speedups = [m['speedup_vs_physics'] for m in metrics]
    latencies = [m['inference_time_per_sample_s'] * 1e6 for m in metrics]  # -> us

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Speedup bar chart
    colors = sns.color_palette('coolwarm', len(names))
    bars1 = ax1.bar(names, speedups, color=colors, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars1, speedups):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(speedups)*0.02,
                 f'{val:.0f}x', ha='center', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Speedup Factor vs. Analytical Solver')
    ax1.set_title('Inference Speedup over Physics Solver', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, max(speedups) * 1.2)

    # Latency bar chart (log scale)
    all_latencies = latencies + [phys_time]
    all_names     = names + ['Physics\nSolver']
    bar_colors    = colors + [sns.color_palette('Set2')[2]]

    bars2 = ax2.bar(all_names, all_latencies, color=bar_colors,
                    edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars2, all_latencies):
        label = f'{val:.1f} us' if val < 1000 else f'{val/1000:.2f} ms'
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.15,
                 label, ha='center', fontsize=9, fontweight='bold')
    ax2.set_ylabel('Inference Latency per Sample')
    ax2.set_title('Per-Sample Latency Comparison', fontsize=12, fontweight='bold')
    ax2.set_yscale('log')

    fig.suptitle('ML Surrogate Inference Performance',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'inference_speed.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved -> {path}")


def main():
    pred_df = pd.read_csv(os.path.join(RESULTS_DIR, 'predictions.csv'))
    plot_parity(pred_df)
    plot_residuals(pred_df)
    plot_feature_importance()
    plot_inference_speed()
    print("\n[plot] All figures saved to results/")


if __name__ == "__main__":
    main()
