#!/usr/bin/env python3
"""
build_presentation.py
=====================
Generate an 8-slide PowerPoint presentation summarising the ML surrogate
modelling study for the 1D Nuclear Fuel Pin Thermal-Hydraulics problem.

Uses python-pptx; embeds result figures and metrics tables.
"""

import os, json
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

RESULTS_DIR = "results"
IMG_DIR     = "results"


def add_styled_slide(prs, title_text, layout_index=1):
    """Add a slide with a dark blue title bar."""
    slide = prs.slides.add_slide(prs.slide_layouts[layout_index])
    title = slide.shapes.title
    title.text = title_text
    for para in title.text_frame.paragraphs:
        para.font.size = Pt(28)
        para.font.bold = True
        para.font.color.rgb = RGBColor(0x1A, 0x23, 0x7E)
    return slide


def add_textbox(slide, left, top, width, height, text, font_size=14,
                bold=False, color=None, alignment=PP_ALIGN.LEFT):
    """Helper to add a formatted text box."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top),
                                     Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.alignment = alignment
    if color:
        p.font.color.rgb = RGBColor(*color)
    return txBox


def add_multiline_textbox(slide, left, top, width, height, lines,
                          font_size=13, line_space=1.15):
    """Add a text box with multiple lines."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top),
                                     Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.space_after = Pt(4)
    return txBox


def build_presentation():
    prs = Presentation()
    prs.slide_width  = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Load metrics
    with open(os.path.join(RESULTS_DIR, 'metrics.json')) as f:
        mdata = json.load(f)
    metrics = mdata['metrics']
    best_model = mdata['best_model']
    phys_time_us = mdata['physics_time_per_sample_us']

    # ==================================================================
    # SLIDE 1 - Title
    # ==================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    title = slide.shapes.title
    title.text = "ML Surrogate Model for 1D Nuclear\nFuel Pin Thermal-Hydraulics"
    for para in title.text_frame.paragraphs:
        para.font.size = Pt(36)
        para.font.bold = True
        para.font.color.rgb = RGBColor(0x1A, 0x23, 0x7E)
        para.alignment = PP_ALIGN.CENTER

    subtitle = slide.placeholders[1]
    subtitle.text = ("An end-to-end data-driven surrogate replacing the analytical "
                     "1D radial heat conduction solver\nfor rapid PWR fuel performance assessment")
    for para in subtitle.text_frame.paragraphs:
        para.font.size = Pt(18)
        para.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
        para.alignment = PP_ALIGN.CENTER

    # ==================================================================
    # SLIDE 2 - Problem Statement
    # ==================================================================
    slide = add_styled_slide(prs, "Problem Statement")
    lines = [
        "Objective:",
        "  Build a machine-learning surrogate that predicts fuel-pin temperatures",
        "  (clad outer & fuel centreline) orders of magnitude faster than the",
        "  analytical solver, while maintaining sub-Kelvin accuracy.",
        "",
        "Motivation:",
        "  * High-fidelity fuel performance codes are computationally expensive",
        "  * Real-time control, digital twins, and uncertainty quantification",
        "    demand fast, accurate thermal models",
        "  * ML surrogates can provide 100-1000x speedups with negligible error",
        "",
        "Scope:",
        "  * 1D steady-state radial heat conduction in a standard PWR fuel pin",
        "  * UO2 fuel pellet / Helium gap / Zircaloy-4 cladding / Water coolant",
        "  * Three operating-condition inputs -> two temperature outputs",
    ]
    add_multiline_textbox(slide, 0.8, 1.6, 11.5, 5.5, lines, font_size=16)

    # ==================================================================
    # SLIDE 3 - Governing Equations
    # ==================================================================
    slide = add_styled_slide(prs, "Governing Equations & Physics Model")
    lines = [
        "1D Radial Heat Conduction (Steady-State):",
        "",
        "  Energy balance:   T_out = T_in + q'*L / (m_dot*Cp)",
        "",
        "  Thermal resistance network (per unit length):",
        "    R_conv  = 1 / (h*2*pi*r_co)             -- Dittus-Boelter convection",
        "    R_clad  = ln(r_co/r_ci) / (2*pi*k_clad) -- cladding conduction",
        "    R_gap   = 1 / (h_gap*2*pi*r_fuel)       -- helium gap conductance",
        "    R_fuel  = 1 / (4*pi*k_fuel)              -- solid-cylinder fuel",
        "",
        "  Temperature drops:  dT = q' x R_i  (from coolant -> centreline)",
        "",
        "  Dittus-Boelter correlation:  Nu = 0.023 * Re^0.8 * Pr^0.4",
        "",
        "  Geometry: r_fuel = 4.1 mm, r_ci = 4.2 mm, r_co = 4.75 mm",
        "  Material: k_fuel = 3.0 W/(m*K),  k_clad = 16.0 W/(m*K),  h_gap = 6000 W/(m^2*K)",
    ]
    add_multiline_textbox(slide, 0.8, 1.6, 11.5, 5.5, lines, font_size=15)

    # ==================================================================
    # SLIDE 4 - Dataset Profile
    # ==================================================================
    slide = add_styled_slide(prs, "Dataset Profile")
    lines = [
        "Sampling:  Latin Hypercube Sampling (N = 4,000 samples)",
        "",
        "Input Features:",
        "  * q' (linear heat rate):     15 - 42 kW/m",
        "  * T_in (coolant inlet temp): 550 - 575 K",
        "  * m_dot (mass flow rate):    0.25 - 0.45 kg/s",
        "",
        "Output Targets:",
        "  * T_clad_out  (clad outer surface temperature)",
        "  * T_fuel_centerline  (fuel centreline temperature)",
        "",
        "Data Split:  80% train (3,200) / 20% test (800)",
        "",
        f"Physics solver throughput: {phys_time_us:.1f} us/sample",
        "",
        "All data generated deterministically from the analytical solver",
        "(no noise) -- represents the ideal surrogate benchmark.",
    ]
    add_multiline_textbox(slide, 0.8, 1.6, 11.5, 5.5, lines, font_size=15)

    # ==================================================================
    # SLIDE 5 - Model Comparison Table
    # ==================================================================
    slide = add_styled_slide(prs, "Model Comparison")

    # Build a table
    rows = len(metrics) + 1
    cols = 7
    tbl = slide.shapes.add_table(rows, cols,
                                  Inches(0.5), Inches(1.8),
                                  Inches(12.3), Inches(0.5 + 0.45 * rows)).table

    headers = ['Model', 'R2 (Clad)', 'R2 (Fuel)', 'RMSE Clad (K)',
               'RMSE Fuel (K)', 'Speedup', 'Train Time (s)']
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        for para in cell.text_frame.paragraphs:
            para.font.size = Pt(13)
            para.font.bold = True
            para.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            para.alignment = PP_ALIGN.CENTER
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x1A, 0x23, 0x7E)

    for i, m in enumerate(metrics):
        vals = [
            m['model'],
            f"{m['R2_T_clad_out_K']:.6f}",
            f"{m['R2_T_fuel_centerline_K']:.6f}",
            f"{m['RMSE_T_clad_out_K']:.4f}",
            f"{m['RMSE_T_fuel_centerline_K']:.4f}",
            f"{m['speedup_vs_physics']:.0f}x",
            f"{m['train_time_s']:.2f}",
        ]
        for j, v in enumerate(vals):
            cell = tbl.cell(i + 1, j)
            cell.text = v
            for para in cell.text_frame.paragraphs:
                para.font.size = Pt(12)
                para.alignment = PP_ALIGN.CENTER
                if m['model'] == best_model:
                    para.font.bold = True
                    para.font.color.rgb = RGBColor(0x00, 0x6B, 0x3F)

    add_textbox(slide, 0.8, 1.3, 10, 0.4,
                f"** Best Model: {best_model}", font_size=16, bold=True,
                color=(0x00, 0x6B, 0x3F))

    # ==================================================================
    # SLIDE 6 - Parity & Residual Plots
    # ==================================================================
    slide = add_styled_slide(prs, "Visual Results - Accuracy")
    img_parity = os.path.join(IMG_DIR, 'parity_plot.png')
    img_resid  = os.path.join(IMG_DIR, 'residual_distribution.png')
    if os.path.exists(img_parity):
        slide.shapes.add_picture(img_parity, Inches(0.3), Inches(1.5),
                                  Inches(6.3))
    if os.path.exists(img_resid):
        slide.shapes.add_picture(img_resid, Inches(6.8), Inches(1.5),
                                  Inches(6.3))

    # ==================================================================
    # SLIDE 7 - Feature Importance & Speed
    # ==================================================================
    slide = add_styled_slide(prs, "Visual Results - Importance & Speed")
    img_feat  = os.path.join(IMG_DIR, 'feature_importance.png')
    img_speed = os.path.join(IMG_DIR, 'inference_speed.png')
    if os.path.exists(img_feat):
        slide.shapes.add_picture(img_feat, Inches(0.3), Inches(1.5),
                                  Inches(6.3))
    if os.path.exists(img_speed):
        slide.shapes.add_picture(img_speed, Inches(6.8), Inches(1.5),
                                  Inches(6.3))

    # ==================================================================
    # SLIDE 8 - Engineering Insights & Conclusions
    # ==================================================================
    slide = add_styled_slide(prs, "Engineering Insights & Conclusions")

    best_m = next(m for m in metrics if m['model'] == best_model)
    lines = [
        "Key Findings:",
        "",
        f"  1. The {best_model} surrogate achieves R2 > {best_m['R2_T_fuel_centerline_K']:.4f} for fuel centreline",
        f"     temperature -- sub-Kelvin RMSE ({best_m['RMSE_T_fuel_centerline_K']:.3f} K).",
        "",
        f"  2. Inference speedup of {best_m['speedup_vs_physics']:.0f}x over the analytical solver",
        f"     enables real-time fuel performance assessment.",
        "",
        "  3. Linear heat rate (q') dominates feature importance -- physically",
        "     consistent with the thermal resistance network model.",
        "",
        "  4. All three models achieve near-perfect accuracy on this smooth,",
        "     noise-free physics function, but tree-based methods (RF, XGBoost)",
        "     show superior inference speed.",
        "",
        "Outlook:",
        "  * Extend to transient (time-dependent) fuel behaviour",
        "  * Add burnup-dependent conductivity degradation",
        "  * Deploy surrogate in Monte Carlo uncertainty quantification loops",
        "  * Integrate into digital twin platforms for online reactor monitoring",
    ]
    add_multiline_textbox(slide, 0.8, 1.6, 11.5, 5.5, lines, font_size=15)

    # -- Save ---------------------------------------------------------------
    out_path = "presentation.pptx"
    prs.save(out_path)
    print(f"[presentation] Saved -> {out_path}")


if __name__ == "__main__":
    build_presentation()
