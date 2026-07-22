#!/usr/bin/env python3
"""
WaveQLab 2D Input Visualizer & Editor
======================================
Interactive Dash app to visualize and edit .in parameter files.
Runs locally at http://127.0.0.1:8050.
"""

import base64
import math
import os
import sys

import dash
import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dcc, html

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import fd_2d as FD  # noqa: E402

# ---------------------------------------------------------------------------
# Default parameters dictionary
# ---------------------------------------------------------------------------
DEFAULTS = {
    'output_prefix': 'rupture_2d',
    'output_format': 'npz',
    'output_compression': 'compressed',
    'output_streaming': False,
    'output_timing': True,
    'scec_export': False,
    'scec_problem': 'none',
    'scec_author': 'none',
    'scec_output_dir': 'auto',
    'scec_time_stride': 1,
    'scec_validate': True,
    'absorbing_method': 'sat',
    'pml_width': 20,
    'pml_profile_order': 3,
    'pml_reflection_target': 1.0e-6,
    'pml_max_damping': 'auto',
    'pml_apply_x': True,
    'pml_apply_y_bottom': False,
    'pml_apply_y_top': True,
    'geometry': 'cartesian',
    'geometry_mapping': 'transfinite',
    'geometry_interpolation': 'linear',
    'geometry_file_units': 'km',
    'surface_geometry': 'flat',
    'surface_extrapolation': 'error',
    'surface_shape': 'cosine_hill',
    'surface_amplitude': 0.0,
    'surface_center_x': 0.0,
    'surface_half_width': 5.0,
    'surface_wavelength': 10.0,
    'surface_file': 'none',
    'fault_geometry': 'vertical',
    'fault_extrapolation': 'error',
    'fault_shape': 'sine',
    'fault_surface_x': 0.0,
    'fault_dip_deg': 90.0,
    'fault_amplitude': 0.0,
    'fault_wavelength': 20.0,
    'fault_file': 'none',
    'fault_parameter_file': 'none',
    'fault_parameter_tolerance': 1.0e-8,
    'geometry_smoothing': 'none',
    'geometry_metric_method': 'sbp',
    'geometry_min_jacobian_ratio': 0.05,
    'geometry_max_aspect_ratio': 20.0,
    'geometry_max_skew_deg': 75.0,
    'geometry_report': True,
    'fault_coordinate': 'depth',
    'initial_stress_frame': 'fault_local',
    'topography_taper_to_pml': True,
    'topography_taper_width': 10,
    'require_cartesian_pml': True,
    'iplot': 5,
    'fd_type': 'central',
    'sbp_family': 'diagonal',
    'fd_order': 6,
    'Lx': 10.0,
    'Ly': 20.0,
    'nx': 101,
    'ny': 201,
    'cp': 6.0,
    'cs': 3.464,
    'rho': 2.6702,
    'cfl': 0.5,
    'tend': 10.0,
    'order': 6,
    'mode': 'II',
    'fric_law': 'SW',
    'Y0': 10.0,
    'nucleation_half_width': 1.5,
    'sw_nucleation_stress': 11.6,
    'rs_nucleation_radius': 3.0,
    'rs_nucleation_stress': 25.0,
    'rs_nucleation_rise_time': 1.0,
    'x0': -15.0,
    'y0': 7.5,
    't0': 0.0,
    'T': 0.1,
    'M0': 0.0,
    'source_type': 'Gaussian',
    'simulation_type': 'DynamicRupture',
    'r_l_0': 0.0, 'r_l_1': 0.0, 'r_l_2': 1.0, 'r_l_3': 0.0,
    'r_r_0': 0.0, 'r_r_1': 0.0, 'r_r_2': 1.0, 'r_r_3': 0.0,
    'Tau_0_SW': 70.0,
    'alp_s': 0.677,
    'alp_d': 0.525,
    'D_c': 0.4,
    'sw_cohesion': 0.0,
    'sigma_n': 120.0,
    'Tau_0_RS': 75.0,
    'f0': 0.6,
    'a': 0.008,
    'b': 0.012,
    'V0': 1.0e-6,
    'L0': 0.02,
    'psi_init': 0.4367,
    'sigma_n_RS': 120.0,
    'Vin': 2.0e-12,
}


def ordinal_order_label(order):
    suffix = 'th'
    if order % 100 not in (11, 12, 13):
        suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(order % 10, 'th')
    return f"{order}{suffix} Order"


def fd_type_options():
    return [
        {
            "label": (
                FD.FD_TYPE_LABELS[fd_type]
                if fd_type in FD.IMPLEMENTED_FD_TYPES
                else f"{FD.FD_TYPE_LABELS[fd_type]} (planned)"
            ),
            "value": fd_type,
            "disabled": fd_type not in FD.IMPLEMENTED_FD_TYPES,
        }
        for fd_type in FD.PLANNED_FD_TYPES
    ]


def fd_order_options(fd_type=FD.FD_CENTRAL):
    implemented = set(FD.implemented_orders(fd_type))
    return [
        {
            "label": (
                ordinal_order_label(order)
                if order in implemented
                else f"{ordinal_order_label(order)} (planned)"
            ),
            "value": str(order),
            "disabled": order not in implemented,
        }
        for order in FD.planned_orders(fd_type)
    ]


def sbp_family_options():
    labels = {FD.SBP_DIAGONAL: "Diagonal Norm"}
    return [
        {
            "label": (
                labels.get(sbp_family, sbp_family)
                if sbp_family in FD.IMPLEMENTED_SBP_FAMILIES
                else f"{labels.get(sbp_family, sbp_family)} (planned)"
            ),
            "value": sbp_family,
            "disabled": sbp_family not in FD.IMPLEMENTED_SBP_FAMILIES,
        }
        for sbp_family in FD.PLANNED_SBP_FAMILIES
    ]

# ---------------------------------------------------------------------------
# Helper functions for Parsing & Writing Configuration
# ---------------------------------------------------------------------------

def parse_infile_content(content_str):
    """Parse key = value string. Returns dict with typed values."""
    raw = {}
    for line in content_str.splitlines():
        line = line.split('#', 1)[0].strip()
        if not line or '=' not in line:
            continue
        k, v = [s.strip() for s in line.split('=', 1)]
        if not k:
            continue
        raw[k] = v

    params = {}
    for k, v in raw.items():
        if k in (
            'fric_law',
            'mode',
            'output_prefix',
            'source_type',
            'simulation_type',
            'output_format',
            'output_compression',
            'absorbing_method',
            'pml_max_damping',
            'fd_type',
            'sbp_family',
            'geometry',
            'geometry_mapping',
            'geometry_interpolation',
            'geometry_file_units',
            'surface_geometry',
            'surface_extrapolation',
            'surface_shape',
            'surface_file',
            'fault_geometry',
            'fault_extrapolation',
            'fault_shape',
            'fault_file',
            'fault_parameter_file',
            'scec_problem',
            'scec_author',
            'scec_output_dir',
            'fault_coordinate',
            'geometry_smoothing',
            'geometry_metric_method',
            'initial_stress_frame',
        ):
            params[k] = v.strip()
            continue
        if k in (
                'output_streaming', 'output_timing',
                'scec_export', 'scec_validate',
                'pml_apply_x', 'pml_apply_y_bottom', 'pml_apply_y_top',
                'geometry_report', 'topography_taper_to_pml',
                'require_cartesian_pml'):
            params[k] = str(v).strip().lower() in ('1', 'true', 'yes', 'on')
            continue
        for conv in (int, float):
            try:
                params[k] = conv(v)
                break
            except ValueError:
                pass
        else:
            params[k] = v
    return params


def generate_infile_content(p):
    """Generate a clean, formatted .in file content from parameters dict."""
    # Ensure standard types
    fric = str(p.get('fric_law', 'SW')).upper()
    mode = str(p.get('mode', 'II')).upper()
    src_type = str(p.get('source_type', 'Gaussian'))
    output_format = str(p.get('output_format', 'npz')).lower()
    output_compression = str(p.get('output_compression', 'compressed')).lower()
    output_streaming = str(bool(p.get('output_streaming', False))).lower()
    output_timing = str(bool(p.get('output_timing', True))).lower()
    absorbing_method = str(p.get('absorbing_method', 'sat')).lower()
    pml_max_damping = p.get('pml_max_damping', 'auto')
    fd_type = str(p.get('fd_type', 'central')).lower()
    sbp_family = str(p.get('sbp_family', 'diagonal')).lower()
    fd_order = int(p.get('fd_order', p.get('order', 6)))
    geometry = str(p.get('geometry', 'cartesian')).lower()
    
    lines = [
        "# =============================================================================",
        "# WaveQLab 2D Input Configuration File (Auto-generated by Dash Visualizer)",
        f"# Generated: {np.datetime64('now')}",
        "# =============================================================================",
        "",
        "# -----------------------------------------------------------------------------",
        "# OUTPUT CONTROL",
        "# -----------------------------------------------------------------------------",
        f"output_prefix = {p.get('output_prefix', 'rupture_2d')}",
        f"output_format = {output_format}",
        f"output_compression = {output_compression}",
        f"output_streaming = {output_streaming}",
        f"output_timing = {output_timing}",
        f"scec_export = {str(bool(p.get('scec_export', False))).lower()}",
        f"scec_problem = {p.get('scec_problem', 'none')}",
        f"scec_author = {p.get('scec_author', 'none')}",
        f"scec_output_dir = {p.get('scec_output_dir', 'auto')}",
        f"scec_time_stride = {int(p.get('scec_time_stride', 1))}",
        f"scec_validate = {str(bool(p.get('scec_validate', True))).lower()}",
        f"absorbing_method = {absorbing_method}",
        f"pml_width = {int(p.get('pml_width', 20))}",
        f"pml_profile_order = {int(p.get('pml_profile_order', 3))}",
        f"pml_reflection_target = {float(p.get('pml_reflection_target', 1.0e-6))}",
        f"pml_max_damping = {pml_max_damping}",
        f"pml_apply_x = {str(bool(p.get('pml_apply_x', True))).lower()}",
        f"pml_apply_y_bottom = {str(bool(p.get('pml_apply_y_bottom', False))).lower()}",
        f"pml_apply_y_top = {str(bool(p.get('pml_apply_y_top', True))).lower()}",
        f"iplot = {int(p.get('iplot', 5))}",
        "",
        "# -----------------------------------------------------------------------------",
        "# DOMAIN GEOMETRY",
        "# -----------------------------------------------------------------------------",
        f"geometry = {geometry}",
        f"geometry_mapping = {p.get('geometry_mapping', 'transfinite')}",
        f"geometry_interpolation = {p.get('geometry_interpolation', 'linear')}",
        f"geometry_file_units = {p.get('geometry_file_units', 'km')}",
        f"surface_geometry = {p.get('surface_geometry', 'flat')}",
        f"surface_extrapolation = {p.get('surface_extrapolation', 'error')}",
        f"surface_shape = {p.get('surface_shape', 'cosine_hill')}",
        f"surface_amplitude = {float(p.get('surface_amplitude', 0.0))}",
        f"surface_center_x = {float(p.get('surface_center_x', 0.0))}",
        f"surface_half_width = {float(p.get('surface_half_width', 5.0))}",
        f"surface_wavelength = {float(p.get('surface_wavelength', 10.0))}",
        f"surface_file = {p.get('surface_file', 'none')}",
        f"fault_geometry = {p.get('fault_geometry', 'vertical')}",
        f"fault_extrapolation = {p.get('fault_extrapolation', 'error')}",
        f"fault_shape = {p.get('fault_shape', 'sine')}",
        f"fault_surface_x = {float(p.get('fault_surface_x', 0.0))}",
        f"fault_dip_deg = {float(p.get('fault_dip_deg', 90.0))}",
        f"fault_amplitude = {float(p.get('fault_amplitude', 0.0))}",
        f"fault_wavelength = {float(p.get('fault_wavelength', 20.0))}",
        f"fault_file = {p.get('fault_file', 'none')}",
        f"fault_parameter_file = {p.get('fault_parameter_file', 'none')}",
        f"fault_parameter_tolerance = {float(p.get('fault_parameter_tolerance', 1.0e-8))}",
        f"geometry_smoothing = {p.get('geometry_smoothing', 'none')}",
        f"geometry_metric_method = {p.get('geometry_metric_method', 'sbp')}",
        f"geometry_min_jacobian_ratio = {float(p.get('geometry_min_jacobian_ratio', 0.05))}",
        f"geometry_max_aspect_ratio = {float(p.get('geometry_max_aspect_ratio', 20.0))}",
        f"geometry_max_skew_deg = {float(p.get('geometry_max_skew_deg', 75.0))}",
        f"geometry_report = {str(bool(p.get('geometry_report', True))).lower()}",
        f"fault_coordinate = {p.get('fault_coordinate', 'depth')}",
        f"initial_stress_frame = {p.get('initial_stress_frame', 'fault_local')}",
        f"topography_taper_to_pml = {str(bool(p.get('topography_taper_to_pml', True))).lower()}",
        f"topography_taper_width = {int(p.get('topography_taper_width', 10))}",
        f"require_cartesian_pml = {str(bool(p.get('require_cartesian_pml', True))).lower()}",
        f"Lx = {float(p.get('Lx', 10.0))}",
        f"Ly = {float(p.get('Ly', 20.0))}",
        "",
        "# -----------------------------------------------------------------------------",
        "# GRID",
        "# -----------------------------------------------------------------------------",
        f"nx = {int(p.get('nx', 101))}",
        f"ny = {int(p.get('ny', 201))}",
        "",
        "# -----------------------------------------------------------------------------",
        "# MATERIAL PROPERTIES",
        "# -----------------------------------------------------------------------------",
        f"cp = {float(p.get('cp', 6.0))}",
        f"cs = {float(p.get('cs', 3.464))}",
        f"rho = {float(p.get('rho', 2.6702))}",
        "",
        "# -----------------------------------------------------------------------------",
        "# TIME STEPPING & INTEGRATION SCHEME",
        "# -----------------------------------------------------------------------------",
        f"cfl = {float(p.get('cfl', 0.5))}",
        f"tend = {float(p.get('tend', 10.0))}",
        f"fd_type = {fd_type}",
        f"sbp_family = {sbp_family}",
        f"fd_order = {fd_order}",
        f"order = {fd_order}",
        f"mode = {mode}",
        f"fric_law = {fric}",
        f"simulation_type = {p.get('simulation_type', 'DynamicRupture')}",
        f"Y0 = {float(p.get('Y0', 10.0))}",
        f"nucleation_half_width = {float(p.get('nucleation_half_width', 1.5))}",
        f"sw_nucleation_stress = {float(p.get('sw_nucleation_stress', 11.6))}",
        f"rs_nucleation_radius = {float(p.get('rs_nucleation_radius', 3.0))}",
        f"rs_nucleation_stress = {float(p.get('rs_nucleation_stress', 25.0))}",
        f"rs_nucleation_rise_time = {float(p.get('rs_nucleation_rise_time', 1.0))}",
        "",
        "# -----------------------------------------------------------------------------",
        "# POINT SOURCE",
        "# -----------------------------------------------------------------------------",
        f"M0 = {float(p.get('M0', 0.0))}",
        f"x0 = {float(p.get('x0', -15.0))}",
        f"y0 = {float(p.get('y0', 7.5))}",
        f"t0 = {float(p.get('t0', 0.0))}",
        f"T = {float(p.get('T', 0.1))}",
        f"source_type = {src_type}",
        "",
        "# -----------------------------------------------------------------------------",
        "# BOUNDARY REFLECTION COEFFICIENTS [x_outer, x_fault, y_bottom, y_top]",
        "# -----------------------------------------------------------------------------",
        f"r_l_0 = {float(p.get('r_l_0', 0.0))}",
        f"r_l_1 = {float(p.get('r_l_1', 0.0))}",
        f"r_l_2 = {float(p.get('r_l_2', 1.0))}",
        f"r_l_3 = {float(p.get('r_l_3', 0.0))}",
        f"r_r_0 = {float(p.get('r_r_0', 0.0))}",
        f"r_r_1 = {float(p.get('r_r_1', 0.0))}",
        f"r_r_2 = {float(p.get('r_r_2', 1.0))}",
        f"r_r_3 = {float(p.get('r_r_3', 0.0))}",
        ""
    ]

    if fric == 'SW':
        lines += [
            "# -----------------------------------------------------------------------------",
            "# SLIP-WEAKENING (SW) FRICTION PARAMETERS",
            "# -----------------------------------------------------------------------------",
            f"Tau_0_SW = {float(p.get('Tau_0_SW', 70.0))}",
            f"alp_s = {float(p.get('alp_s', 0.677))}",
            f"alp_d = {float(p.get('alp_d', 0.525))}",
            f"D_c = {float(p.get('D_c', 0.4))}",
            f"sw_cohesion = {float(p.get('sw_cohesion', 0.0))}",
            f"sigma_n = {float(p.get('sigma_n', 120.0))}",
            ""
        ]
    else:
        lines += [
            "# -----------------------------------------------------------------------------",
            "# RATE-AND-STATE (RS) FRICTION PARAMETERS",
            "# -----------------------------------------------------------------------------",
            f"Tau_0_RS = {float(p.get('Tau_0_RS', 75.0))}",
            f"f0 = {float(p.get('f0', 0.6))}",
            f"a = {float(p.get('a', 0.008))}",
            f"b = {float(p.get('b', 0.012))}",
            f"V0 = {float(p.get('V0', 1.0e-6))}",
            f"L0 = {float(p.get('L0', 0.02))}",
            f"psi_init = {float(p.get('psi_init', 0.4367))}",
            f"sigma_n_RS = {float(p.get('sigma_n_RS', 120.0))}",
            f"Vin = {float(p.get('Vin', 2.0e-12))}",
            ""
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Initial file content load
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SW_IN_PATH = os.path.join(ROOT_DIR, 'input', 'SW_100m.in')

initial_content = ""
if os.path.exists(SW_IN_PATH):
    with open(SW_IN_PATH) as f:
        initial_content = f.read()
else:
    # Fallback to generated content
    initial_content = generate_infile_content(DEFAULTS)

initial_params = parse_infile_content(initial_content)
merged_params = dict(DEFAULTS)
merged_params.update(initial_params)

# ---------------------------------------------------------------------------
# Dash App Setup (Apple-inspired light interface)
# ---------------------------------------------------------------------------
APPLE_CSS = """
:root {
    color-scheme: light;
    --ink: #1d1d1f;
    --muted: #6e6e73;
    --line: rgba(60, 60, 67, 0.16);
    --panel: rgba(255, 255, 255, 0.72);
    --panel-strong: rgba(255, 255, 255, 0.9);
    --accent: #0071e3;
    --accent-soft: rgba(0, 113, 227, 0.12);
    --top-bg: rgba(255, 255, 255, 0.68);
    --page-bg:
        radial-gradient(circle at 18% 8%, rgba(0, 113, 227, 0.15), transparent 28%),
        radial-gradient(circle at 88% 18%, rgba(52, 199, 89, 0.12), transparent 26%),
        linear-gradient(180deg, #f5f5f7 0%, #ffffff 58%, #f5f5f7 100%);
    --shadow: 0 18px 54px rgba(0, 0, 0, 0.08);
    --control-bg: rgba(247, 247, 249, 0.88);
    --field-label: #424245;
    --tab-text: #424245;
    --tab-active-bg: #ffffff;
    --graph-bg: rgba(255, 255, 255, 0.78);
    --hint-bg: rgba(0, 113, 227, 0.08);
    --slider-rail: rgba(118, 118, 128, 0.18);
    --slider-track: linear-gradient(90deg, rgba(0, 113, 227, 0.95), rgba(52, 199, 89, 0.82));
    --slider-handle: rgba(255, 255, 255, 0.82);
    --slider-handle-border: rgba(0, 113, 227, 0.28);
    --slider-glow: rgba(0, 113, 227, 0.26);
}

body {
    margin: 0;
    background: #f5f5f7;
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", sans-serif;
}

.app-shell {
    background: var(--page-bg);
    min-height: 100vh;
    padding: 24px 26px 36px;
}

.theme-dark {
    color-scheme: dark;
    --ink: #f5f5f7;
    --muted: #a1a1a6;
    --line: rgba(245, 245, 247, 0.16);
    --panel: rgba(28, 28, 30, 0.72);
    --panel-strong: rgba(44, 44, 46, 0.88);
    --accent: #0a84ff;
    --accent-soft: rgba(10, 132, 255, 0.18);
    --top-bg: rgba(28, 28, 30, 0.68);
    --page-bg:
        radial-gradient(circle at 18% 8%, rgba(10, 132, 255, 0.24), transparent 28%),
        radial-gradient(circle at 88% 18%, rgba(48, 209, 88, 0.16), transparent 26%),
        linear-gradient(180deg, #111113 0%, #1c1c1e 58%, #0b0b0c 100%);
    --shadow: 0 20px 58px rgba(0, 0, 0, 0.34);
    --control-bg: rgba(58, 58, 60, 0.82);
    --field-label: #d1d1d6;
    --tab-text: #d1d1d6;
    --tab-active-bg: rgba(245, 245, 247, 0.14);
    --graph-bg: rgba(28, 28, 30, 0.74);
    --hint-bg: rgba(10, 132, 255, 0.14);
    --slider-rail: rgba(245, 245, 247, 0.13);
    --slider-track: linear-gradient(90deg, rgba(10, 132, 255, 0.98), rgba(48, 209, 88, 0.82));
    --slider-handle: rgba(58, 58, 60, 0.86);
    --slider-handle-border: rgba(245, 245, 247, 0.22);
    --slider-glow: rgba(10, 132, 255, 0.34);
}

.top-bar {
    align-items: center;
    backdrop-filter: blur(26px) saturate(180%);
    background: var(--top-bg);
    border: 1px solid var(--line);
    border-radius: 22px;
    box-shadow: var(--shadow);
    display: flex;
    justify-content: space-between;
    margin: 0 auto 22px;
    max-width: 1680px;
    padding: 16px 20px;
}

.top-actions {
    align-items: center;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    justify-content: flex-end;
}

.brand-lockup h1 {
    font-size: clamp(22px, 3vw, 34px);
    font-weight: 700;
    letter-spacing: 0;
    line-height: 1.05;
    margin: 0;
}

.brand-lockup p {
    color: var(--muted);
    font-size: 14px;
    margin: 5px 0 0;
}

.status-pill {
    background: var(--accent-soft);
    border-radius: 999px;
    color: var(--accent);
    font-size: 13px;
    font-weight: 650;
    padding: 9px 14px;
    white-space: nowrap;
}

.theme-toggle {
    background: rgba(118, 118, 128, 0.16);
    border-radius: 999px;
    display: flex;
    gap: 4px;
    padding: 4px;
}

.theme-toggle label {
    border-radius: 999px;
    color: var(--tab-text);
    cursor: pointer;
    font-size: 13px;
    font-weight: 650;
    margin: 0;
    padding: 7px 12px;
}

.theme-toggle input {
    display: none;
}

.theme-toggle label:has(input:checked) {
    background: var(--tab-active-bg);
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
    color: var(--ink);
}

.glass-panel {
    backdrop-filter: blur(30px) saturate(180%);
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 24px;
    box-shadow: var(--shadow);
}

.control-panel {
    max-height: calc(100vh - 138px);
    overflow: auto;
    padding: 18px;
    position: sticky;
    top: 18px;
}

.panel-title {
    color: var(--ink);
    font-size: 20px;
    font-weight: 700;
    margin: 0 0 14px;
}

.action-card {
    background: var(--panel-strong);
    border: 1px solid var(--line);
    border-radius: 18px;
    box-shadow: none;
    margin-bottom: 14px;
}

.action-card .card-header {
    background: transparent;
    border-bottom: 1px solid var(--line);
    color: var(--ink);
    font-weight: 650;
}

.upload-dropzone {
    align-items: center;
    background: var(--control-bg);
    border: 1px dashed rgba(0, 113, 227, 0.35);
    border-radius: 16px;
    color: var(--muted);
    display: flex;
    height: 72px;
    justify-content: center;
    margin-bottom: 14px;
    text-align: center;
}

.upload-dropzone a {
    color: var(--accent);
    font-weight: 650;
    text-decoration: none;
}

.btn-apple {
    background: var(--accent);
    border: 0;
    border-radius: 999px;
    box-shadow: 0 9px 22px rgba(0, 113, 227, 0.22);
    font-weight: 650;
    padding: 10px 14px;
}

.accordion {
    --bs-accordion-bg: transparent;
    --bs-accordion-border-color: transparent;
    --bs-accordion-active-bg: var(--panel-strong);
    --bs-accordion-active-color: var(--ink);
    --bs-accordion-btn-focus-box-shadow: 0 0 0 0.2rem rgba(0, 113, 227, 0.15);
}

.accordion-item {
    background: var(--panel-strong);
    border: 1px solid var(--line) !important;
    border-radius: 18px !important;
    margin-bottom: 10px;
    overflow: hidden;
}

.accordion-button {
    background: transparent;
    color: var(--ink);
    font-weight: 650;
    letter-spacing: 0;
}

label, .form-label {
    color: var(--field-label);
    font-size: 13px;
    font-weight: 650;
    margin-bottom: 6px;
}

.form-control, .form-select, textarea.form-control {
    background-color: var(--control-bg);
    border: 1px solid var(--line);
    border-radius: 12px;
    color: var(--ink);
}

.form-control:focus, .form-select:focus {
    border-color: rgba(0, 113, 227, 0.55);
    box-shadow: 0 0 0 0.2rem rgba(0, 113, 227, 0.12);
}

.rc-slider {
    margin: 11px 4px 30px;
    padding: 8px 0;
}

.rc-slider-rail {
    background: var(--slider-rail);
    border-radius: 999px;
    box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.06);
    height: 8px;
}

.rc-slider-track {
    background: var(--slider-track);
    border-radius: 999px;
    box-shadow: 0 0 18px var(--slider-glow);
    height: 8px;
}

.rc-slider-step {
    height: 8px;
}

.rc-slider-dot {
    background: var(--panel-strong);
    border: 1px solid var(--line);
    bottom: -2px;
    box-shadow: 0 2px 7px rgba(0, 0, 0, 0.08);
    height: 8px;
    width: 8px;
}

.rc-slider-dot-active {
    border-color: rgba(0, 113, 227, 0.38);
}

.rc-slider-handle {
    backdrop-filter: blur(18px) saturate(180%);
    background: var(--slider-handle);
    border: 1px solid var(--slider-handle-border);
    box-shadow:
        0 10px 28px rgba(0, 0, 0, 0.16),
        0 0 0 7px rgba(0, 113, 227, 0.08),
        inset 0 1px 0 rgba(255, 255, 255, 0.38);
    height: 24px;
    margin-top: -8px;
    opacity: 1;
    transition: box-shadow 160ms ease, transform 160ms ease, border-color 160ms ease;
    width: 24px;
}

.rc-slider-handle:hover,
.rc-slider-handle:focus,
.rc-slider-handle-dragging {
    border-color: var(--accent) !important;
    box-shadow:
        0 14px 34px rgba(0, 0, 0, 0.2),
        0 0 0 10px var(--slider-glow),
        inset 0 1px 0 rgba(255, 255, 255, 0.48) !important;
    transform: scale(1.04);
}

.rc-slider-mark {
    color: var(--muted);
    font-size: 12px;
}

.rc-slider-mark-text {
    color: var(--muted);
    font-weight: 600;
    margin-top: 6px;
    white-space: nowrap;
}

.rc-slider-tooltip-inner {
    backdrop-filter: blur(18px) saturate(180%);
    background: var(--panel-strong);
    border: 1px solid var(--line);
    border-radius: 999px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.16);
    color: var(--ink);
    font-size: 12px;
    font-weight: 650;
    min-height: 26px;
    padding: 4px 10px;
}

.rc-slider-tooltip-arrow {
    display: none;
}

.main-panel {
    padding: 18px;
}

.nav-tabs {
    background: rgba(118, 118, 128, 0.12);
    border: 0;
    border-radius: 999px;
    display: inline-flex;
    gap: 4px;
    margin-bottom: 16px !important;
    padding: 4px;
}

.nav-tabs .nav-link {
    border: 0;
    border-radius: 999px;
    color: var(--tab-text);
    font-size: 14px;
    font-weight: 650;
    padding: 8px 14px;
}

.nav-tabs .nav-link.active {
    background: var(--tab-active-bg);
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
    color: var(--ink);
}

.hint-strip {
    background: var(--hint-bg);
    border: 1px solid rgba(0, 113, 227, 0.14);
    border-radius: 16px;
    color: var(--field-label);
    font-size: 13px;
    margin-bottom: 14px;
    padding: 10px 12px;
}

.chart-title {
    color: var(--ink);
    font-size: 17px;
    font-weight: 700;
    margin: 6px 0 10px;
}

.dash-graph {
    background: var(--graph-bg);
    border: 1px solid var(--line);
    border-radius: 20px;
    overflow: hidden;
}

.raw-editor {
    font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
    font-size: 13px;
    min-height: 500px;
}

.text-cyan, .text-info {
    color: var(--accent) !important;
}

@media (max-width: 991px) {
    .app-shell {
        padding: 14px;
    }

    .top-bar {
        align-items: flex-start;
        border-radius: 18px;
        flex-direction: column;
        gap: 12px;
    }

    .top-actions {
        justify-content: flex-start;
    }

    .control-panel {
        max-height: none;
        position: static;
    }

}
"""

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="WaveQLab 2D Studio"
)
app.index_string = f"""<!DOCTYPE html>
<html>
    <head>
        {{%metas%}}
        <title>{{%title%}}</title>
        {{%favicon%}}
        {{%css%}}
        <style>{APPLE_CSS}</style>
    </head>
    <body>
        {{%app_entry%}}
        <footer>
            {{%config%}}
            {{%scripts%}}
            {{%renderer%}}
        </footer>
    </body>
</html>"""

PLOT_TEMPLATE = "plotly_white"
PLOT_BG = "rgba(255, 255, 255, 0.0)"
PAPER_BG = "rgba(255, 255, 255, 0.0)"
GRID_COLOR = "rgba(60, 60, 67, 0.12)"
AXIS_COLOR = "#424245"


def plot_style_for_theme(theme_mode):
    """Return Plotly style tokens for the selected UI theme."""
    if theme_mode == "dark":
        return {
            "template": "plotly_dark",
            "plot_bg": "rgba(0, 0, 0, 0.0)",
            "paper_bg": "rgba(0, 0, 0, 0.0)",
            "grid": "rgba(245, 245, 247, 0.13)",
            "axis": "#d1d1d6",
            "legend_bg": "rgba(28, 28, 30, 0.72)",
            "grid_marker": "rgba(245, 245, 247, 0.26)",
            "vline": "rgba(245, 245, 247, 0.48)",
        }
    return {
        "template": PLOT_TEMPLATE,
        "plot_bg": PLOT_BG,
        "paper_bg": PAPER_BG,
        "grid": GRID_COLOR,
        "axis": AXIS_COLOR,
        "legend_bg": "rgba(255, 255, 255, 0.72)",
        "grid_marker": "rgba(66, 66, 69, 0.28)",
        "vline": "rgba(60,60,67,0.45)",
    }


def format_slider_mark(value):
    """Compact numeric labels for start, middle, and end slider ticks."""
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.1f}".rstrip("0").rstrip(".")


def three_point_marks(min_value, max_value):
    midpoint = (float(min_value) + float(max_value)) / 2.0
    return {
        float(min_value): format_slider_mark(min_value),
        midpoint: format_slider_mark(midpoint),
        float(max_value): format_slider_mark(max_value),
    }


def format_resolution_meters(value_km):
    value_m = float(value_km) * 1000.0
    if abs(value_m - round(value_m)) < 1e-9:
        return f"{int(round(value_m))}m"
    return f"{value_m:.1f}m"

# ---------------------------------------------------------------------------
# Visual Layout Components
# ---------------------------------------------------------------------------

top_bar = html.Header([
    html.Div([
        html.H1("WaveQLab 2D Studio"),
        html.P("Dynamic rupture and point-source configuration workspace"),
    ], className="brand-lockup"),
    html.Div([
        dcc.RadioItems(
            id="theme-mode",
            options=[
                {"label": "Light", "value": "light"},
                {"label": "Dark", "value": "dark"},
            ],
            value="light",
            className="theme-toggle",
            inputStyle={"display": "none"},
            labelStyle={"margin": 0},
        ),
    ], className="top-actions"),
], className="top-bar")

sidebar = html.Div([
    html.H4("Controls", className="panel-title"),
    dbc.Card([
        dbc.CardHeader("Load and Save"),
        dbc.CardBody([
            dcc.Upload(
                id='upload-in-file',
                children=html.Div([
                    'Drag & Drop or ',
                    html.A('Select .in File', href='#')
                ]),
                className="upload-dropzone",
                multiple=False
            ),
            dbc.Button("Download Config (.in)", id="btn-download", className="btn-apple w-100 mb-3"),
            dcc.Download(id="download-link"),
            html.Label("Output Prefix"),
            dbc.Input(
                id='input-output-prefix',
                value=merged_params.get('output_prefix', 'rupture_2d'),
                className="mb-2"
            ),
            dbc.Row([
                dbc.Col([
                    html.Label("Format"),
                    dbc.Select(
                        id='select-output-format',
                        options=[
                            {"label": "NPZ", "value": "npz"},
                            {"label": "HDF5", "value": "hdf5"},
                        ],
                        value=str(merged_params.get('output_format', 'npz')).lower(),
                    ),
                ], width=3),
                dbc.Col([
                    html.Label("Compression"),
                    dbc.Select(
                        id='select-output-compression',
                        options=[
                            {"label": "Compressed", "value": "compressed"},
                            {"label": "Uncompressed", "value": "uncompressed"},
                        ],
                        value=str(merged_params.get('output_compression', 'compressed')).lower(),
                    ),
                ], width=3),
                dbc.Col([
                    html.Label("Streaming"),
                    dbc.Select(
                        id='select-output-streaming',
                        options=[
                            {"label": "Off", "value": "false"},
                            {"label": "On", "value": "true"},
                        ],
                        value=str(bool(merged_params.get('output_streaming', False))).lower(),
                    ),
                ], width=3),
                dbc.Col([
                    html.Label("Timing"),
                    dbc.Select(
                        id='select-output-timing',
                        options=[
                            {"label": "Off", "value": "false"},
                            {"label": "On", "value": "true"},
                        ],
                        value=str(bool(merged_params.get('output_timing', True))).lower(),
                    ),
                ], width=3),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col([
                    html.Label("Absorber"),
                    dbc.Select(
                        id='select-absorbing-method',
                        options=[
                            {"label": "SAT", "value": "sat"},
                            {"label": "PML", "value": "pml"},
                        ],
                        value=str(merged_params.get('absorbing_method', 'sat')).lower(),
                    ),
                ], width=4),
                dbc.Col([
                    html.Label("PML Width"),
                    dbc.Input(
                        type="number", min=0, step=1,
                        id='input-pml-width',
                        value=merged_params.get('pml_width', 20),
                    ),
                ], width=4),
                dbc.Col([
                    html.Label("PML Order"),
                    dbc.Input(
                        type="number", min=1, step=1,
                        id='input-pml-profile-order',
                        value=merged_params.get('pml_profile_order', 3),
                    ),
                ], width=4),
                dbc.Col([
                    html.Label("PML Target R"),
                    dbc.Input(
                        type="number", min=1e-12, max=0.99, step=1e-6,
                        id='input-pml-reflection-target',
                        value=merged_params.get('pml_reflection_target', 1.0e-6),
                    ),
                ], width=4, className="mt-2"),
                dbc.Col([
                    html.Label("PML Max Damping"),
                    dbc.Input(
                        id='input-pml-max-damping',
                        value=merged_params.get('pml_max_damping', 'auto'),
                    ),
                ], width=4, className="mt-2"),
                dbc.Col([
                    html.Label("PML Sides"),
                    dbc.Checklist(
                        id='check-pml-sides',
                        options=[
                            {"label": "X", "value": "x"},
                            {"label": "Y Bottom", "value": "y_bottom"},
                            {"label": "Y Top", "value": "y_top"},
                        ],
                        value=[
                            side for side, enabled in (
                                ("x", merged_params.get('pml_apply_x', True)),
                                ("y_bottom", merged_params.get('pml_apply_y_bottom', False)),
                                ("y_top", merged_params.get('pml_apply_y_top', True)),
                            )
                            if enabled
                        ],
                        inline=True,
                    ),
                ], width=4, className="mt-2"),
            ], className="mb-3"),
            html.Label("Simulation Setup"),
            dbc.Select(
                id='select-sim-type',
                options=[
                    {"label": "Spontaneous Dynamic Rupture", "value": "DynamicRupture"},
                    {"label": "Point Source Wavefield", "value": "PointSource"},
                    {"label": "Both (Dynamic Rupture & Point Source)", "value": "Both"}
                ],
                value=merged_params.get('simulation_type', 'DynamicRupture'),
                className="mb-2"
            )
        ])
    ], className="action-card"),

    dbc.Accordion([
        dbc.AccordionItem([
            dbc.Row([
                dbc.Col([
                    html.Label("Geometry"),
                    dbc.Select(
                        id='select-geometry',
                        options=[
                            {"label": "Cartesian", "value": "cartesian"},
                            {"label": "Curvilinear", "value": "curvilinear"},
                        ],
                        value=merged_params.get('geometry', 'cartesian'),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Surface"),
                    dbc.Select(
                        id='select-surface-geometry',
                        options=[
                            {"label": "Flat", "value": "flat"},
                            {"label": "Analytic", "value": "analytic"},
                            {"label": "File", "value": "file"},
                        ],
                        value=merged_params.get('surface_geometry', 'flat'),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Fault Geometry"),
                    dbc.Select(
                        id='select-fault-geometry',
                        options=[
                            {"label": "Vertical", "value": "vertical"},
                            {"label": "Planar Dip", "value": "planar"},
                            {"label": "Analytic Curve", "value": "analytic"},
                            {"label": "File", "value": "file"},
                        ],
                        value=merged_params.get('fault_geometry', 'vertical'),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Surface Amplitude (km)"),
                    dbc.Input(
                        type="number", step=0.05, id='input-surface-amplitude',
                        value=merged_params.get('surface_amplitude', 0.0),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Surface Half-width (km)"),
                    dbc.Input(
                        type="number", min=0.01, step=0.1, id='input-surface-half-width',
                        value=merged_params.get('surface_half_width', 5.0),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Fault Dip (deg)"),
                    dbc.Input(
                        type="number", min=0.1, max=179.9, step=1.0,
                        id='input-fault-dip',
                        value=merged_params.get('fault_dip_deg', 90.0),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Fault Curvature (km)"),
                    dbc.Input(
                        type="number", step=0.05, id='input-fault-amplitude',
                        value=merged_params.get('fault_amplitude', 0.0),
                    ),
                ], width=4, className="mb-3"),
                dbc.Col([
                    html.Label("Half Width Lx (km)"),
                    dbc.Input(
                        type="number", min=0.5, max=100.0, step=0.5,
                        id='slide-lx', value=merged_params['Lx']
                    ),
                ], width=6, className="mb-3"),
                dbc.Col([
                    html.Label("Fault Length Ly (km)"),
                    dbc.Input(
                        type="number", min=0.5, max=200.0, step=1.0,
                        id='slide-ly', value=merged_params['Ly']
                    ),
                ], width=6, className="mb-3"),
                dbc.Col([
                    html.Label("nx (Points in x)"),
                    dbc.Input(type="number", min=4, id='input-nx', value=merged_params['nx']),
                ], width=6),
                dbc.Col([
                    html.Label("ny (Points in y)"),
                    dbc.Input(type="number", min=4, id='input-ny', value=merged_params['ny']),
                ], width=6),
                dbc.Col([
                    dbc.Checklist(
                        options=[{"label": "Show Grid Points (Subsampled)", "value": "show-grid"}],
                        value=[],
                        id="check-show-grid",
                        switch=True,
                        className="mt-3"
                    )
                ], width=12),
            ]),
        ], title="Domain & Grid Resolution"),

        dbc.AccordionItem([
            dbc.Row([
                dbc.Col([
                    html.Label("P-wave cp (km/s)"),
                    dbc.Input(type="number", step=0.1, id='input-cp', value=merged_params['cp']),
                ], width=4),
                dbc.Col([
                    html.Label("S-wave cs (km/s)"),
                    dbc.Input(type="number", step=0.1, id='input-cs', value=merged_params['cs']),
                ], width=4),
                dbc.Col([
                    html.Label("Density rho (g/cm³)"),
                    dbc.Input(type="number", step=0.01, id='input-rho', value=merged_params['rho']),
                ], width=4),
            ]),
        ], title="Material Properties"),

        dbc.AccordionItem([
            dbc.Row([
                dbc.Col([
                    html.Label("CFL Factor"),
                    dbc.Input(type="number", step=0.05, id='input-cfl', value=merged_params['cfl']),
                ], width=6),
                dbc.Col([
                    html.Label("End Time tend (s)"),
                    dbc.Input(type="number", step=0.5, id='input-tend', value=merged_params['tend']),
                ], width=6),
                dbc.Col([
                    html.Label("FD Type"),
                    dbc.Select(
                        id='select-fd-type',
                        options=fd_type_options(),
                        value=merged_params.get('fd_type', 'central')
                    ),
                ], width=4, className="mt-3"),
                dbc.Col([
                    html.Label("SBP Family"),
                    dbc.Select(
                        id='select-sbp-family',
                        options=sbp_family_options(),
                        value=merged_params.get('sbp_family', 'diagonal')
                    ),
                ], width=4, className="mt-3"),
                dbc.Col([
                    html.Label("FD Order"),
                    dbc.Select(
                        id='select-fd-order',
                        options=fd_order_options(merged_params.get('fd_type', 'central')),
                        value=str(merged_params.get('fd_order', merged_params['order']))
                    ),
                ], width=4, className="mt-3"),
                dbc.Col([
                    html.Label("SBP Order"),
                    dbc.Select(
                        id='select-order',
                        options=[{"label": "2nd Order", "value": "2"},
                                 {"label": "4th Order", "value": "4"},
                                 {"label": "6th Order", "value": "6"}],
                        value=str(merged_params['order'])
                    ),
                ], width=6, className="mt-3"),
                dbc.Col([
                    html.Label("Rupture Mode"),
                    dbc.Select(
                        id='select-mode',
                        options=[{"label": "Mode II (In-plane)", "value": "II"},
                                 {"label": "Mode III (Anti-plane)", "value": "III"}],
                        value=merged_params['mode']
                    ),
                ], width=6, className="mt-3"),
            ]),
        ], title="Time Integration & Scheme"),

        dbc.AccordionItem([
            html.Div([
                html.H6("Boundary Condition Types:", className="text-info"),
                html.Small("0.0 = Absorbing, 1.0 = Free-surface, -1.0 = Clamped", className="text-muted mb-2 d-block"),
                html.Label("Left Domain BCs:", className="fw-bold mt-2 text-cyan"),
                dbc.Row([
                    dbc.Col([html.Label("x-outer"), dbc.Select(id='sel-rl0', options=[{"label": "Absorbing", "value": "0.0"}, {"label": "Free-surf", "value": "1.0"}, {"label": "Clamped", "value": "-1.0"}], value=str(merged_params['r_l_0']))], width=4),
                    dbc.Col([html.Label("y-bottom"), dbc.Select(id='sel-rl2', options=[{"label": "Absorbing", "value": "0.0"}, {"label": "Free-surf", "value": "1.0"}, {"label": "Clamped", "value": "-1.0"}], value=str(merged_params['r_l_2']))], width=4),
                    dbc.Col([html.Label("y-top"), dbc.Select(id='sel-rl3', options=[{"label": "Absorbing", "value": "0.0"}, {"label": "Free-surf", "value": "1.0"}, {"label": "Clamped", "value": "-1.0"}], value=str(merged_params['r_l_3']))], width=4),
                ], className="mb-3"),
                html.Label("Right Domain BCs:", className="fw-bold text-cyan"),
                dbc.Row([
                    dbc.Col([html.Label("x-outer"), dbc.Select(id='sel-rr0', options=[{"label": "Absorbing", "value": "0.0"}, {"label": "Free-surf", "value": "1.0"}, {"label": "Clamped", "value": "-1.0"}], value=str(merged_params['r_r_0']))], width=4),
                    dbc.Col([html.Label("y-bottom"), dbc.Select(id='sel-rr2', options=[{"label": "Absorbing", "value": "0.0"}, {"label": "Free-surf", "value": "1.0"}, {"label": "Clamped", "value": "-1.0"}], value=str(merged_params['r_r_2']))], width=4),
                    dbc.Col([html.Label("y-top"), dbc.Select(id='sel-rr3', options=[{"label": "Absorbing", "value": "0.0"}, {"label": "Free-surf", "value": "1.0"}, {"label": "Clamped", "value": "-1.0"}], value=str(merged_params['r_r_3']))], width=4),
                ]),
            ])
        ], title="Reflection Boundary Conditions"),

        html.Div(
            dbc.AccordionItem([
                dbc.Row([
                    dbc.Col([
                        html.Label("Friction Law"),
                        dbc.Select(
                            id='select-fric-law',
                            options=[{"label": "Slip Weakening (SW)", "value": "SW"},
                                     {"label": "Rate and State (RS)", "value": "RS"}],
                            value=merged_params['fric_law']
                        ),
                    ], width=12, className="mb-3"),
                    dbc.Col([
                        html.Label("Nucleation Center Y0 (km)"),
                        dcc.Slider(0.0, 50.0, step=0.5, id='slide-y0-nuc', value=merged_params['Y0'],
                                   marks=three_point_marks(0.0, 50.0), updatemode="drag",
                                   tooltip={"placement": "bottom", "always_visible": True}),
                    ], width=12, className="mb-3"),
                    dbc.Col([
                        html.Label("SW Half-width (km)"),
                        dbc.Input(
                            type="number", min=0.0, step=0.1,
                            id='input-nuc-half-width',
                            value=merged_params.get('nucleation_half_width', 1.5)
                        ),
                    ], width=6, className="mb-2"),
                    dbc.Col([
                        html.Label("SW Stress +MPa"),
                        dbc.Input(
                            type="number", min=0.0, step=0.1,
                            id='input-sw-nuc-stress',
                            value=merged_params.get('sw_nucleation_stress', 11.6)
                        ),
                    ], width=6, className="mb-2"),
                    dbc.Col([
                        html.Label("RS Radius (km)"),
                        dbc.Input(
                            type="number", min=0.1, step=0.1,
                            id='input-rs-nuc-radius',
                            value=merged_params.get('rs_nucleation_radius', 3.0)
                        ),
                    ], width=4, className="mb-3"),
                    dbc.Col([
                        html.Label("RS Stress +MPa"),
                        dbc.Input(
                            type="number", min=0.0, step=0.5,
                            id='input-rs-nuc-stress',
                            value=merged_params.get('rs_nucleation_stress', 25.0)
                        ),
                    ], width=4, className="mb-3"),
                    dbc.Col([
                        html.Label("RS Rise Time (s)"),
                        dbc.Input(
                            type="number", min=0.01, step=0.1,
                            id='input-rs-nuc-rise',
                            value=merged_params.get('rs_nucleation_rise_time', 1.0)
                        ),
                    ], width=4, className="mb-3"),
                ]),

                # Conditionally shown SW fields
                html.Div(id='sw-params-div', children=[
                    dbc.Row([
                        dbc.Col([html.Label("Tau_0_SW (MPa)"), dbc.Input(type="number", id='input-tau0-sw', value=merged_params['Tau_0_SW'])], width=6),
                        dbc.Col([html.Label("Normal stress (MPa)"), dbc.Input(type="number", id='input-sigman-sw', value=merged_params['sigma_n'])], width=6, className="mb-2"),
                        dbc.Col([html.Label("Static coeff (alp_s)"), dbc.Input(type="number", step=0.01, id='input-alps', value=merged_params['alp_s'])], width=4),
                        dbc.Col([html.Label("Dynamic coeff (alp_d)"), dbc.Input(type="number", step=0.01, id='input-alpd', value=merged_params['alp_d'])], width=4),
                        dbc.Col([html.Label("Dc (meters)"), dbc.Input(type="number", step=0.05, id='input-dc', value=merged_params['D_c'])], width=4),
                    ])
                ]),

                # Conditionally shown RS fields
                html.Div(id='rs-params-div', children=[
                    dbc.Row([
                        dbc.Col([html.Label("Tau_0_RS (MPa)"), dbc.Input(type="number", id='input-tau0-rs', value=merged_params['Tau_0_RS'])], width=6),
                        dbc.Col([html.Label("Normal stress (MPa)"), dbc.Input(type="number", id='input-sigman-rs', value=merged_params['sigma_n_RS'])], width=6, className="mb-2"),
                        dbc.Col([html.Label("f0 (Ref friction)"), dbc.Input(type="number", step=0.05, id='input-f0', value=merged_params['f0'])], width=4),
                        dbc.Col([html.Label("a (Direct effect)"), dbc.Input(type="number", step=0.001, id='input-a', value=merged_params['a'])], width=4),
                        dbc.Col([html.Label("b (Evolution)"), dbc.Input(type="number", step=0.001, id='input-b', value=merged_params['b'])], width=4, className="mb-2"),
                        dbc.Col([html.Label("V0 (Ref velocity, m/s)"), dbc.Input(type="number", id='input-v0', value=merged_params['V0'])], width=6),
                        dbc.Col([html.Label("L0 (State distance, m)"), dbc.Input(type="number", step=0.001, id='input-l0', value=merged_params['L0'])], width=6, className="mb-2"),
                        dbc.Col([html.Label("psi_init"), dbc.Input(type="number", step=0.01, id='input-psi-init', value=merged_params['psi_init'])], width=6),
                        dbc.Col([html.Label("Vin (Initial sliding, m/s)"), dbc.Input(type="number", id='input-vin', value=merged_params['Vin'])], width=6),
                    ])
                ], style={'display': 'none'}),
            ], title="Friction Law & Nucleation"),
            id="div-accordion-friction"
        ),

        html.Div(
            dbc.AccordionItem([
                dbc.Row([
                    dbc.Col([
                        html.Label("Moment Amplitude M0 (MPa)"),
                        dbc.Input(type="number", step=0.1, id='input-m0', value=merged_params['M0']),
                        html.Small("Set M0 > 0 to enable the source", className="text-muted d-block mt-1"),
                    ], width=12, className="mb-3"),
                    dbc.Col([
                        html.Label("Source Type"),
                        dbc.Select(
                            id='select-src-type',
                            options=[
                                {"label": "Gaussian (Isotropic/Explosion)", "value": "Gaussian"},
                                {"label": "Cosine Double Coupled (Shear)", "value": "CosineDoubleCoupled"}
                            ],
                            value=merged_params.get('source_type', 'Gaussian'),
                            className="mb-2"
                        )
                    ], width=12, className="mb-3"),
                    dbc.Col([
                        html.Label("Source x0 (km)"),
                        dcc.Slider(-50.0, 0.0, step=0.5, id='slide-src-x0', value=merged_params['x0'],
                                   marks=three_point_marks(-50.0, 0.0), updatemode="drag",
                                   tooltip={"placement": "bottom", "always_visible": True}),
                    ], width=12, className="mb-3"),
                    dbc.Col([
                        html.Label("Source y0 (km)"),
                        dcc.Slider(0.0, 100.0, step=0.5, id='slide-src-y0', value=merged_params['y0'],
                                   marks=three_point_marks(0.0, 100.0), updatemode="drag",
                                   tooltip={"placement": "bottom", "always_visible": True}),
                    ], width=12, className="mb-3"),
                    dbc.Col([
                        html.Label("Onset Time t0 (s)"),
                        dbc.Input(type="number", step=0.05, id='input-src-t0', value=merged_params['t0']),
                    ], width=6),
                    dbc.Col([
                        html.Label("Duration T (s)"),
                        dbc.Input(type="number", step=0.05, id='input-src-t-dur', value=merged_params['T']),
                    ], width=6),
                ]),
            ], title="Point Source (Left Domain only)"),
            id="div-accordion-source"
        ),
    ], always_open=True, id="editor-accordion")
], className="glass-panel control-panel")

main_content = html.Div([
    dbc.Tabs(
        id="tabs-main", 
        active_tab="tab-domain", 
        className="mb-3"
    ),

    html.Div(id="tab-content-container", children=[
        # Domain Tab
        html.Div(id="div-tab-domain", children=[
            dcc.Graph(
                id='graph-domain-geometry',
                config={'displayModeBar': True, 'scrollZoom': True},
                className="dash-graph",
                style={'height': '650px'}
            )
        ]),

        # Friction Tab
        html.Div(id="div-tab-friction", children=[
            dbc.Row([
                dbc.Col([
                    html.H5("Friction Law Behavior", className="chart-title"),
                    dcc.Graph(id='graph-friction-curve', className="dash-graph", style={'height': '380px'})
                ], width=6),
                dbc.Col([
                    html.H5("Shear Traction Along Fault", className="chart-title"),
                    dcc.Graph(id='graph-traction-fault', className="dash-graph", style={'height': '380px'})
                ], width=6)
            ])
        ], style={'display': 'none'}),

        # Point Source Tab
        html.Div(id="div-tab-source", children=[
            dbc.Row([
                dbc.Col([
                    html.H5("Temporal Pulse Profile", className="chart-title"),
                    dcc.Graph(id='graph-source-temporal', className="dash-graph", style={'height': '500px'})
                ], width=6),
                dbc.Col([
                    html.H5("Spatial Injection Profile (2D)", className="chart-title"),
                    dcc.Graph(id='graph-source-spatial', className="dash-graph", style={'height': '500px'})
                ], width=6)
            ])
        ], style={'display': 'none'}),

        # Raw Editor Tab
        html.Div(id="div-tab-raw", children=[
            html.H5("Active Config File Content", className="chart-title"),
            dbc.Textarea(
                id='textarea-raw-content',
                value=initial_content,
                rows=50,
                className="raw-editor"
            ),
            dbc.Button("Apply Changes From Raw Text", id="btn-apply-raw", className="btn-apple mt-3")
        ], style={'display': 'none'})
    ])
], className="glass-panel main-panel")

# ---------------------------------------------------------------------------
# App Layout Assembly
# ---------------------------------------------------------------------------
app.layout = html.Div([
    top_bar,
    dbc.Container([
        dbc.Row([
            dbc.Col(sidebar, lg=4, className="mb-4 mb-lg-0"),
            dbc.Col(main_content, lg=8)
        ], className="g-4")
    ], fluid=True, className="content-wrap")
], id="app-shell", className="app-shell theme-light")

# ---------------------------------------------------------------------------
# App Callbacks
# ---------------------------------------------------------------------------

@app.callback(
    Output("app-shell", "className"),
    Input("theme-mode", "value")
)
def apply_theme_mode(theme_mode):
    theme = "dark" if theme_mode == "dark" else "light"
    return f"app-shell theme-{theme}"


# Callback to dynamically update visible tabs based on simulation type
@app.callback(
    [Output('tabs-main', 'children'),
     Output('tabs-main', 'active_tab')],
    [Input('select-sim-type', 'value')],
    [State('tabs-main', 'active_tab')]
)
def update_visible_tabs(sim_type, current_active):
    show_fric = sim_type in ('DynamicRupture', 'Both')
    show_src = sim_type in ('PointSource', 'Both')
    
    tabs = [dbc.Tab(label="2D Domain Geometry Layout", tab_id="tab-domain")]
    
    if show_fric:
        tabs.append(dbc.Tab(label="Friction Curve & Perturbations", tab_id="tab-friction"))
    if show_src:
        tabs.append(dbc.Tab(label="Point Source Visualizer", tab_id="tab-source"))
        
    tabs.append(dbc.Tab(label="Raw Parameter File (.in)", tab_id="tab-raw"))
    
    # Adjust active tab if the currently active one was hidden
    next_active = current_active
    if current_active == 'tab-friction' and not show_fric:
        next_active = 'tab-domain'
    elif current_active == 'tab-source' and not show_src:
        next_active = 'tab-domain'
        
    return tabs, next_active


# Callback to manage show/hide of parameters, Accordions, and toggle tabs content visibility
@app.callback(
    [Output('sw-params-div', 'style'),
     Output('rs-params-div', 'style'),
     Output('div-accordion-friction', 'style'),
     Output('div-accordion-source', 'style'),
     Output('div-tab-domain', 'style'),
     Output('div-tab-friction', 'style'),
     Output('div-tab-raw', 'style'),
     Output('div-tab-source', 'style')],
    [Input('select-fric-law', 'value'),
     Input('select-sim-type', 'value'),
     Input('tabs-main', 'active_tab')]
)
def handle_visibility(fric_law, sim_type, active_tab):
    sw_style = {'display': 'block'} if fric_law == 'SW' else {'display': 'none'}
    rs_style = {'display': 'block'} if fric_law == 'RS' else {'display': 'none'}

    fric_acc_style = {'display': 'block'} if sim_type in ('DynamicRupture', 'Both') else {'display': 'none'}
    src_acc_style = {'display': 'block'} if sim_type in ('PointSource', 'Both') else {'display': 'none'}

    dom_style = {'display': 'block'} if active_tab == 'tab-domain' else {'display': 'none'}
    fric_tab_style = {'display': 'block'} if active_tab == 'tab-friction' else {'display': 'none'}
    raw_style = {'display': 'block'} if active_tab == 'tab-raw' else {'display': 'none'}
    src_style = {'display': 'block'} if active_tab == 'tab-source' else {'display': 'none'}

    return sw_style, rs_style, fric_acc_style, src_acc_style, dom_style, fric_tab_style, raw_style, src_style


# Main callback syncing all parameters, sliders, clicks, and uploads
@app.callback(
    [
        Output('graph-domain-geometry', 'figure'),
        Output('graph-friction-curve', 'figure'),
        Output('graph-traction-fault', 'figure'),
        Output('graph-source-temporal', 'figure'),
        Output('graph-source-spatial', 'figure'),
        Output('check-show-grid', 'value'),
        Output('select-geometry', 'value'),
        Output('select-surface-geometry', 'value'),
        Output('select-fault-geometry', 'value'),
        Output('input-surface-amplitude', 'value'),
        Output('input-surface-half-width', 'value'),
        Output('input-fault-dip', 'value'),
        Output('input-fault-amplitude', 'value'),
        Output('select-sim-type', 'value'),
        Output('input-output-prefix', 'value'),
        Output('select-output-format', 'value'),
        Output('select-output-compression', 'value'),
        Output('select-output-streaming', 'value'),
        Output('select-output-timing', 'value'),
        Output('select-absorbing-method', 'value'),
        Output('input-pml-width', 'value'),
        Output('input-pml-profile-order', 'value'),
        Output('input-pml-reflection-target', 'value'),
        Output('input-pml-max-damping', 'value'),
        Output('check-pml-sides', 'value'),
        Output('textarea-raw-content', 'value'),
        Output('slide-lx', 'value'),
        Output('slide-ly', 'value'),
        Output('input-nx', 'value'),
        Output('input-ny', 'value'),
        Output('input-cp', 'value'),
        Output('input-cs', 'value'),
        Output('input-rho', 'value'),
        Output('input-cfl', 'value'),
        Output('input-tend', 'value'),
        Output('select-fd-type', 'value'),
        Output('select-sbp-family', 'value'),
        Output('select-fd-order', 'value'),
        Output('select-fd-order', 'options'),
        Output('select-order', 'value'),
        Output('select-mode', 'value'),
        Output('select-fric-law', 'value'),
        Output('slide-y0-nuc', 'value'),
        Output('input-nuc-half-width', 'value'),
        Output('input-sw-nuc-stress', 'value'),
        Output('input-rs-nuc-radius', 'value'),
        Output('input-rs-nuc-stress', 'value'),
        Output('input-rs-nuc-rise', 'value'),
        Output('input-m0', 'value'),
        Output('slide-src-x0', 'value'),
        Output('slide-src-y0', 'value'),
        Output('input-src-t0', 'value'),
        Output('input-src-t-dur', 'value'),
        Output('select-src-type', 'value'),
        Output('sel-rl0', 'value'),
        Output('sel-rl2', 'value'),
        Output('sel-rl3', 'value'),
        Output('sel-rr0', 'value'),
        Output('sel-rr2', 'value'),
        Output('sel-rr3', 'value'),
        Output('input-tau0-sw', 'value'),
        Output('input-sigman-sw', 'value'),
        Output('input-alps', 'value'),
        Output('input-alpd', 'value'),
        Output('input-dc', 'value'),
        Output('input-tau0-rs', 'value'),
        Output('input-sigman-rs', 'value'),
        Output('input-f0', 'value'),
        Output('input-a', 'value'),
        Output('input-b', 'value'),
        Output('input-v0', 'value'),
        Output('input-l0', 'value'),
        Output('input-psi-init', 'value'),
        Output('input-vin', 'value'),
        Output('slide-lx', 'max'),
        Output('slide-ly', 'max'),
        Output('slide-y0-nuc', 'max'),
        Output('slide-src-x0', 'min'),
        Output('slide-src-x0', 'max'),
        Output('slide-src-y0', 'max'),
        Output('slide-y0-nuc', 'marks'),
        Output('slide-src-x0', 'marks'),
        Output('slide-src-y0', 'marks'),
    ],
    [
        Input('select-sim-type', 'value'),
        Input('select-geometry', 'value'),
        Input('select-surface-geometry', 'value'),
        Input('select-fault-geometry', 'value'),
        Input('input-surface-amplitude', 'value'),
        Input('input-surface-half-width', 'value'),
        Input('input-fault-dip', 'value'),
        Input('input-fault-amplitude', 'value'),
        Input('slide-lx', 'value'),
        Input('slide-ly', 'value'),
        Input('input-nx', 'value'),
        Input('input-ny', 'value'),
        Input('input-cp', 'value'),
        Input('input-cs', 'value'),
        Input('input-rho', 'value'),
        Input('input-cfl', 'value'),
        Input('input-tend', 'value'),
        Input('select-fd-type', 'value'),
        Input('select-sbp-family', 'value'),
        Input('select-fd-order', 'value'),
        Input('select-order', 'value'),
        Input('select-mode', 'value'),
        Input('select-fric-law', 'value'),
        Input('slide-y0-nuc', 'value'),
        Input('input-m0', 'value'),
        Input('slide-src-x0', 'value'),
        Input('slide-src-y0', 'value'),
        Input('input-src-t0', 'value'),
        Input('input-src-t-dur', 'value'),
        Input('select-src-type', 'value'),
        Input('check-show-grid', 'value'),
        Input('sel-rl0', 'value'),
        Input('sel-rl2', 'value'),
        Input('sel-rl3', 'value'),
        Input('sel-rr0', 'value'),
        Input('sel-rr2', 'value'),
        Input('sel-rr3', 'value'),
        Input('input-tau0-sw', 'value'),
        Input('input-sigman-sw', 'value'),
        Input('input-alps', 'value'),
        Input('input-alpd', 'value'),
        Input('input-dc', 'value'),
        Input('input-tau0-rs', 'value'),
        Input('input-sigman-rs', 'value'),
        Input('input-f0', 'value'),
        Input('input-a', 'value'),
        Input('input-b', 'value'),
        Input('input-v0', 'value'),
        Input('input-l0', 'value'),
        Input('input-psi-init', 'value'),
        Input('input-vin', 'value'),
        Input('theme-mode', 'value'),
        Input('input-output-prefix', 'value'),
        Input('select-output-format', 'value'),
        Input('select-output-compression', 'value'),
        Input('select-output-streaming', 'value'),
        Input('select-output-timing', 'value'),
        Input('select-absorbing-method', 'value'),
        Input('input-pml-width', 'value'),
        Input('input-pml-profile-order', 'value'),
        Input('input-pml-reflection-target', 'value'),
        Input('input-pml-max-damping', 'value'),
        Input('check-pml-sides', 'value'),
        Input('btn-apply-raw', 'n_clicks'),
        Input('upload-in-file', 'contents'),
        Input('graph-domain-geometry', 'clickData'),
        Input('input-nuc-half-width', 'value'),
        Input('input-sw-nuc-stress', 'value'),
        Input('input-rs-nuc-radius', 'value'),
        Input('input-rs-nuc-stress', 'value'),
        Input('input-rs-nuc-rise', 'value')
    ],
    [
        State('textarea-raw-content', 'value'),
        State('upload-in-file', 'filename')
    ]
)
def sync_all_parameters(
    sim_type, geometry, surface_geometry, fault_geometry,
    surface_amplitude, surface_half_width, fault_dip, fault_amplitude,
    lx, ly, nx, ny, cp, cs, rho, cfl, tend,
    fd_type, sbp_family, fd_order, order, mode, fric_law, y0_nuc,
    m0, src_x0, src_y0, src_t0, src_t_dur, src_type, show_grid,
    rl0, rl2, rl3, rr0, rr2, rr3,
    tau0_sw, sigman_sw, alps, alpd, dc,
    tau0_rs, sigman_rs, f0, a, b, v0, l0, psi_init, vin,
    theme_mode,
    output_prefix, output_format, output_compression, output_streaming,
    output_timing,
    absorbing_method, pml_width, pml_profile_order, pml_reflection_target,
    pml_max_damping, pml_sides,
    btn_clicks, file_contents, click_data,
    nuc_half_width, sw_nuc_stress, rs_nuc_radius, rs_nuc_stress, rs_nuc_rise,
    raw_content, file_name
):
    # Determine which event triggered the callback
    trigger = ctx.triggered_id

    # Create dictionary representing local state
    state = {
        'simulation_type': sim_type if sim_type else 'DynamicRupture',
        'geometry': (geometry or 'cartesian').lower(),
        'geometry_mapping': 'transfinite',
        'geometry_interpolation': 'linear',
        'geometry_file_units': 'km',
        'surface_geometry': (surface_geometry or 'flat').lower(),
        'surface_extrapolation': 'error',
        'surface_shape': 'cosine_hill',
        'surface_amplitude': surface_amplitude or 0.0,
        'surface_center_x': 0.0,
        'surface_half_width': surface_half_width or 5.0,
        'surface_wavelength': 10.0,
        'surface_file': 'none',
        'fault_geometry': (fault_geometry or 'vertical').lower(),
        'fault_extrapolation': 'error',
        'fault_shape': 'sine',
        'fault_surface_x': 0.0,
        'fault_dip_deg': fault_dip or 90.0,
        'fault_amplitude': fault_amplitude or 0.0,
        'fault_wavelength': 20.0,
        'fault_file': 'none',
        'fault_parameter_file': 'none',
        'fault_parameter_tolerance': 1.0e-8,
        'geometry_smoothing': 'none',
        'geometry_metric_method': 'sbp',
        'geometry_min_jacobian_ratio': 0.05,
        'geometry_max_aspect_ratio': 20.0,
        'geometry_max_skew_deg': 75.0,
        'geometry_report': True,
        'fault_coordinate': 'depth',
        'initial_stress_frame': 'fault_local',
        'topography_taper_to_pml': True,
        'topography_taper_width': 10,
        'require_cartesian_pml': True,
        'output_prefix': output_prefix or ('SW_100m' if fric_law == 'SW' else 'RS_100m'),
        'output_format': (output_format or 'npz').lower(),
        'output_compression': (output_compression or 'compressed').lower(),
        'output_streaming': str(output_streaming).lower() in ('1', 'true', 'yes', 'on'),
        'output_timing': str(output_timing).lower() in ('1', 'true', 'yes', 'on'),
        'absorbing_method': (absorbing_method or 'sat').lower(),
        'pml_width': pml_width,
        'pml_profile_order': pml_profile_order,
        'pml_reflection_target': pml_reflection_target,
        'pml_max_damping': pml_max_damping or 'auto',
        'pml_apply_x': bool(pml_sides and 'x' in pml_sides),
        'pml_apply_y_bottom': bool(pml_sides and 'y_bottom' in pml_sides),
        'pml_apply_y_top': bool(pml_sides and 'y_top' in pml_sides),
        'Lx': lx, 'Ly': ly, 'nx': nx, 'ny': ny, 'cp': cp, 'cs': cs, 'rho': rho,
        'cfl': cfl, 'tend': tend, 'order': int(order) if order else 6,
        'fd_type': (fd_type or 'central').lower(),
        'sbp_family': (sbp_family or 'diagonal').lower(),
        'fd_order': int(fd_order) if fd_order else int(order) if order else 6,
        'mode': mode, 'fric_law': fric_law, 'Y0': y0_nuc,
        'nucleation_half_width': nuc_half_width,
        'sw_nucleation_stress': sw_nuc_stress,
        'rs_nucleation_radius': rs_nuc_radius,
        'rs_nucleation_stress': rs_nuc_stress,
        'rs_nucleation_rise_time': rs_nuc_rise,
        'M0': m0, 'x0': src_x0, 'y0': src_y0, 't0': src_t0, 'T': src_t_dur,
        'r_l_0': float(rl0) if rl0 else 0.0,
        'r_l_1': 0.0,
        'r_l_2': float(rl2) if rl2 else 1.0,
        'r_l_3': float(rl3) if rl3 else 0.0,
        'r_r_0': float(rr0) if rr0 else 0.0,
        'r_r_1': 0.0,
        'r_r_2': float(rr2) if rr2 else 1.0,
        'r_r_3': float(rr3) if rr3 else 0.0,
        'Tau_0_SW': tau0_sw, 'sigma_n': sigman_sw, 'alp_s': alps, 'alp_d': alpd, 'D_c': dc,
        'Tau_0_RS': tau0_rs, 'sigma_n_RS': sigman_rs, 'f0': f0, 'a': a, 'b': b,
        'V0': v0, 'L0': l0, 'psi_init': psi_init, 'Vin': vin,
        'source_type': src_type if src_type else 'Gaussian'
    }

    # 1. Triggered by File Upload
    if trigger == 'upload-in-file' and file_contents:
        try:
            content_type, content_string = file_contents.split(',')
            decoded = base64.b64decode(content_string).decode('utf-8')
            parsed = parse_infile_content(decoded)
            state.update(parsed)
            # Re-sync raw text area to this parsed file directly
            raw_content = decoded
        except Exception as e:
            print(f"Error parsing uploaded file: {e}")

    # 2. Triggered by clicking "Apply Changes From Raw Text"
    elif trigger == 'btn-apply-raw' and raw_content:
        parsed = parse_infile_content(raw_content)
        state.update(parsed)

    state['output_format'] = str(state.get('output_format', 'npz')).lower()
    state['output_compression'] = str(state.get('output_compression', 'compressed')).lower()
    state['output_streaming'] = str(state.get('output_streaming', False)).lower() in (
        '1', 'true', 'yes', 'on')
    state['output_timing'] = str(state.get('output_timing', True)).lower() in (
        '1', 'true', 'yes', 'on')
    if state['output_streaming'] and state['output_format'] != 'hdf5':
        state['output_format'] = 'hdf5'
    state['absorbing_method'] = str(state.get('absorbing_method', 'sat')).lower()
    if state['absorbing_method'] not in ('sat', 'pml'):
        state['absorbing_method'] = 'sat'
    state['pml_width'] = max(0, int(state.get('pml_width', 20)))
    state['pml_profile_order'] = max(1, int(state.get('pml_profile_order', 3)))
    state['pml_reflection_target'] = min(
        0.99, max(1.0e-12, float(state.get('pml_reflection_target', 1.0e-6))))
    pml_max_text = str(state.get('pml_max_damping', 'auto')).strip()
    if pml_max_text.lower() != 'auto':
        try:
            pml_max_text = str(max(0.0, float(pml_max_text)))
        except ValueError:
            pml_max_text = 'auto'
    else:
        pml_max_text = 'auto'
    state['pml_max_damping'] = pml_max_text
    state['pml_apply_x'] = str(state.get('pml_apply_x', True)).lower() in (
        '1', 'true', 'yes', 'on')
    state['pml_apply_y_bottom'] = str(state.get('pml_apply_y_bottom', False)).lower() in (
        '1', 'true', 'yes', 'on')
    state['pml_apply_y_top'] = str(state.get('pml_apply_y_top', True)).lower() in (
        '1', 'true', 'yes', 'on')
    state['geometry'] = str(state.get('geometry', 'cartesian')).lower()
    if state['geometry'] not in ('cartesian', 'curvilinear'):
        state['geometry'] = 'cartesian'
    state['surface_geometry'] = str(state.get('surface_geometry', 'flat')).lower()
    if state['surface_geometry'] not in ('flat', 'analytic', 'file'):
        state['surface_geometry'] = 'flat'
    state['fault_geometry'] = str(state.get('fault_geometry', 'vertical')).lower()
    if state['fault_geometry'] not in ('vertical', 'planar', 'analytic', 'file'):
        state['fault_geometry'] = 'vertical'
    state['topography_taper_to_pml'] = str(
        state.get('topography_taper_to_pml', True)).lower() in (
            '1', 'true', 'yes', 'on')
    state['require_cartesian_pml'] = str(
        state.get('require_cartesian_pml', True)).lower() in (
            '1', 'true', 'yes', 'on')
    state['topography_taper_width'] = max(
        0, int(state.get('topography_taper_width', 10)))
    if trigger == 'select-geometry' and state['geometry'] == 'cartesian':
        state['surface_geometry'] = 'flat'
        state['fault_geometry'] = 'vertical'
    state['surface_amplitude'] = float(state.get('surface_amplitude', 0.0))
    state['surface_half_width'] = max(
        0.01, float(state.get('surface_half_width', 5.0)))
    state['fault_dip_deg'] = min(
        179.9, max(0.1, float(state.get('fault_dip_deg', 90.0))))
    state['fault_amplitude'] = float(state.get('fault_amplitude', 0.0))
    state['fd_type'] = str(state.get('fd_type', 'central')).lower()
    if state['fd_type'] not in FD.IMPLEMENTED_FD_TYPES:
        state['fd_type'] = FD.FD_CENTRAL
    state['sbp_family'] = str(state.get('sbp_family', 'diagonal')).lower()
    if state['sbp_family'] not in FD.IMPLEMENTED_SBP_FAMILIES:
        state['sbp_family'] = FD.SBP_DIAGONAL
    state['fd_order'] = int(state.get('fd_order', state.get('order', 6)))
    if state['fd_order'] not in FD.implemented_orders(state['fd_type']):
        state['fd_order'] = DEFAULTS['fd_order']
    state['order'] = state['fd_order']

    # Apply configuration type constraints:
    if state['simulation_type'].upper() == 'DYNAMICRUPTURE':
        state['M0'] = 0.0
    elif state['simulation_type'].upper() in ('POINTSOURCE', 'BOTH'):
        # Ensure M0 is active if user switched to PointSource or Both
        if state['M0'] == 0.0:
            state['M0'] = 1.0

    # 3. Triggered by interactive click on domain Plotly map
    elif trigger == 'graph-domain-geometry' and click_data:
        try:
            clicked_point = click_data['points'][0]
            cx = float(clicked_point['x'])
            cy = float(clicked_point['y'])

            # Determine whether click is near the fault line x=0 or in the domain
            # We treat |cx| < 0.15 * Lx as a click targeting the Fault Line (Y0)
            if abs(cx) <= 0.15 * state['Lx']:
                if state['simulation_type'].upper() in ('DYNAMICRUPTURE', 'BOTH'):
                    # Clip to Ly range
                    state['Y0'] = max(0.0, min(float(state['Ly']), round(cy, 2)))
            else:
                # Clicked in left domain, reposition point source (if enabled)
                if state['M0'] > 0.0:
                    state['x0'] = max(-float(state['Lx']), min(0.0, round(cx, 2)))
                    state['y0'] = max(0.0, min(float(state['Ly']), round(cy, 2)))
        except Exception as e:
            print(f"Error handling domain click: {e}")

    # Ensure parameters have sensible bounds to avoid NaN plotting
    state['Lx'] = max(0.5, float(state['Lx']))
    state['Ly'] = max(0.5, float(state['Ly']))
    state['Y0'] = max(0.0, min(float(state['Ly']), float(state['Y0'])))
    state['x0'] = max(-float(state['Lx']), min(0.0, float(state['x0'])))
    state['y0'] = max(0.0, min(float(state['Ly']), float(state['y0'])))
    state['nucleation_half_width'] = max(0.0, float(state['nucleation_half_width']))
    state['sw_nucleation_stress'] = max(0.0, float(state['sw_nucleation_stress']))
    state['rs_nucleation_radius'] = max(0.1, float(state['rs_nucleation_radius']))
    state['rs_nucleation_stress'] = max(0.0, float(state['rs_nucleation_stress']))
    state['rs_nucleation_rise_time'] = max(0.01, float(state['rs_nucleation_rise_time']))

    # Re-generate text file matching active state (unless we just parsed raw text)
    if trigger != 'upload-in-file' and trigger != 'btn-apply-raw':
        raw_content = generate_infile_content(state)

    # Dynamic limits for sliders
    max_lx = 100.0
    max_ly = 200.0
    max_y0 = float(state['Ly'])
    min_src_x = -float(state['Lx'])
    max_src_x = 0.0
    max_src_y = float(state['Ly'])
    y0_marks = three_point_marks(0.0, max_y0)
    src_x_marks = three_point_marks(min_src_x, max_src_x)
    src_y_marks = three_point_marks(0.0, max_src_y)
    plot_style = plot_style_for_theme(theme_mode)
    dx_resolution = state['Lx'] / max(1, state['nx'] - 1)
    dy_resolution = state['Ly'] / max(1, state['ny'] - 1)

    # -----------------------------------------------------------------------
    # PLOT 1: 2D Geometry Diagram
    # -----------------------------------------------------------------------
    fig_domain = go.Figure()
    preview_count = 121
    surface_x_l = np.linspace(-state['Lx'], 0.0, preview_count)
    surface_x_r = np.linspace(0.0, state['Lx'], preview_count)

    def preview_surface(values):
        values = np.asarray(values)
        if (
                state['geometry'] != 'curvilinear'
                or state['surface_geometry'] in ('flat', 'file')):
            return np.zeros_like(values)
        z = values / state['surface_half_width']
        result = np.zeros_like(values)
        mask = np.abs(z) <= 1.0
        result[mask] = (
            -0.5 * state['surface_amplitude'] * (1.0 + np.cos(np.pi * z[mask])))
        return result

    surface_y_l = preview_surface(surface_x_l)
    surface_y_r = preview_surface(surface_x_r)
    fault_y = np.linspace(0.0, state['Ly'], preview_count)
    if (
            state['geometry'] != 'curvilinear'
            or state['fault_geometry'] in ('vertical', 'file')):
        fault_x = np.zeros_like(fault_y)
    elif state['fault_geometry'] == 'planar':
        dip = np.deg2rad(state['fault_dip_deg'])
        fault_x = fault_y * np.cos(dip) / max(np.sin(dip), 1.0e-8)
    else:
        fault_x = state['fault_amplitude'] * np.sin(
            2.0 * np.pi * fault_y / max(state.get('fault_wavelength', 20.0), 1.0e-8))

    # Shade domains
    fig_domain.add_trace(go.Scatter(
        x=np.concatenate((
            surface_x_l, fault_x, [-state['Lx'], -state['Lx']])),
        y=np.concatenate((
            surface_y_l, fault_y, [state['Ly'], surface_y_l[0]])),
        fill="toself",
        fillcolor="rgba(59, 130, 246, 0.12)",
        line=dict(color="rgba(59, 130, 246, 0.3)", width=1),
        name="Left Domain",
        hoverinfo="none"
    ))
    fig_domain.add_trace(go.Scatter(
        x=np.concatenate((
            fault_x, [state['Lx'], state['Lx']], surface_x_r[::-1])),
        y=np.concatenate((
            fault_y, [state['Ly'], surface_y_r[-1]], surface_y_r[::-1])),
        fill="toself",
        fillcolor="rgba(6, 182, 212, 0.12)",
        line=dict(color="rgba(6, 182, 212, 0.3)", width=1),
        name="Right Domain",
        hoverinfo="none"
    ))

    # Helper function to assign color to Boundary Condition values
    def bc_color(val):
        if val == 0.0:
            return "rgb(74, 222, 128)"   # Green Absorbing
        if val == 1.0:
            return "rgb(96, 165, 250)"   # Blue Free-surface
        return "rgb(251, 146, 60)"   # Orange Clamped

    def bc_dash(val):
        return "dash" if val == 0.0 else "solid"

    # Draw styled boundary condition segments
    # Left Domain: x-outer (left edge)
    fig_domain.add_trace(go.Scatter(
        x=[-state['Lx'], -state['Lx']], y=[surface_y_l[0], state['Ly']],
        line=dict(color=bc_color(state['r_l_0']), width=4, dash=bc_dash(state['r_l_0'])),
        name=f"L-Outer BC ({state['r_l_0']})", hovertext=f"Left Domain Outer BC: {state['r_l_0']}"
    ))
    # Left Domain: y-bottom (x in [-Lx, 0])
    fig_domain.add_trace(go.Scatter(
        x=surface_x_l, y=surface_y_l,
        line=dict(color=bc_color(state['r_l_2']), width=4, dash=bc_dash(state['r_l_2'])),
        name=f"L-Bottom BC ({state['r_l_2']})", showlegend=False
    ))
    # Left Domain: y-top (x in [-Lx, 0])
    fig_domain.add_trace(go.Scatter(
        x=[-state['Lx'], 0], y=[state['Ly'], state['Ly']],
        line=dict(color=bc_color(state['r_l_3']), width=4, dash=bc_dash(state['r_l_3'])),
        name=f"L-Top BC ({state['r_l_3']})", showlegend=False
    ))

    # Right Domain: x-outer (right edge)
    fig_domain.add_trace(go.Scatter(
        x=[state['Lx'], state['Lx']], y=[0, state['Ly']],
        line=dict(color=bc_color(state['r_r_0']), width=4, dash=bc_dash(state['r_r_0'])),
        name=f"R-Outer BC ({state['r_r_0']})", hovertext=f"Right Domain Outer BC: {state['r_r_0']}"
    ))
    # Right Domain: y-bottom (x in [0, Lx])
    fig_domain.add_trace(go.Scatter(
        x=surface_x_r, y=surface_y_r,
        line=dict(color=bc_color(state['r_r_2']), width=4, dash=bc_dash(state['r_r_2'])),
        name=f"R-Bottom BC ({state['r_r_2']})", showlegend=False
    ))
    # Right Domain: y-top (x in [0, Lx])
    fig_domain.add_trace(go.Scatter(
        x=[0, state['Lx']], y=[state['Ly'], state['Ly']],
        line=dict(color=bc_color(state['r_r_3']), width=4, dash=bc_dash(state['r_r_3'])),
        name=f"R-Top BC ({state['r_r_3']})", showlegend=False
    ))

    # Plot Grid Points (if option selected)
    if show_grid and "show-grid" in show_grid:
        sub_x = max(1, state['nx'] // 25)
        sub_y = max(1, state['ny'] // 25)
        x_vals_l = np.linspace(-state['Lx'], 0.0, state['nx'])[::sub_x]
        x_vals_r = np.linspace(0.0, state['Lx'], state['nx'])[::sub_x]
        y_vals = np.linspace(0.0, state['Ly'], state['ny'])[::sub_y]
        
        grid_x = []
        grid_y = []
        for x in x_vals_l:
            for y in y_vals:
                grid_x.append(x)
                grid_y.append(y)
        for x in x_vals_r:
            for y in y_vals:
                if x == 0.0:
                    continue
                grid_x.append(x)
                grid_y.append(y)
                
        fig_domain.add_trace(go.Scatter(
            x=grid_x, y=grid_y,
            mode='markers',
            marker=dict(size=3, color=plot_style["grid_marker"], symbol='circle'),
            name="Grid Points",
            hoverinfo="text",
            hovertext=[
                f"Grid Point: ({x:.3f}, {y:.3f}) km"
                for x, y in zip(grid_x, grid_y, strict=False)
            ],
            showlegend=True
        ))

    # Draw Central Fault Line
    fig_domain.add_trace(go.Scatter(
        x=fault_x, y=fault_y,
        line=dict(color="rgba(156, 163, 175, 0.5)", width=2),
        name="Fault Line", hoverinfo="skip"
    ))

    # Highlight Nucleation Patch on Fault
    nuc_radius = (
        state['nucleation_half_width']
        if state['fric_law'] == 'SW'
        else state['rs_nucleation_radius']
    )
    nuc_min = max(0.0, state['Y0'] - nuc_radius)
    nuc_max = min(state['Ly'], state['Y0'] + nuc_radius)
    nuc_active = state.get('simulation_type', 'DynamicRupture').upper() in (
        'DYNAMICRUPTURE', 'BOTH')
    if nuc_active:
        nuc_y = np.linspace(nuc_min, nuc_max, 40)
        nuc_x = np.interp(nuc_y, fault_y, fault_x)
        fig_domain.add_trace(go.Scatter(
            x=nuc_x, y=nuc_y,
            line=dict(color="rgb(239, 68, 68)", width=6),
            name=f"Nucleation Patch (±{nuc_radius}km)",
            hovertext=f"Nucleation Zone centered at {state['Y0']} km"
        ))
    else:
        nuc_y = np.linspace(nuc_min, nuc_max, 40)
        nuc_x = np.interp(nuc_y, fault_y, fault_x)
        fig_domain.add_trace(go.Scatter(
            x=nuc_x, y=nuc_y,
            line=dict(color="rgba(156, 163, 175, 0.4)", width=4, dash="dot"),
            name="Inactive Nucleation Zone (Point Source mode)",
            hovertext="Nucleation is disabled in Point Source mode"
        ))

    # Plot Point Source (if M0 > 0)
    if state['M0'] > 0.0:
        fig_domain.add_trace(go.Scatter(
            x=[state['x0']], y=[state['y0']],
            marker=dict(symbol="star", size=15, color="rgb(245, 158, 11)",
                        line=dict(color="white", width=1.5)),
            name=f"Source ({state['x0']:.1f}, {state['y0']:.1f})",
            hovertext=f"Gaussian Source M0={state['M0']} MPa"
        ))

        # Add Gaussian spatial coverage ring (width 2*dx, standard deviation equivalent)
        dx_val = state['Lx'] / (state['nx'] - 1)
        dy_val = state['Ly'] / (state['ny'] - 1)
        t_theta = np.linspace(0, 2*np.pi, 50)
        # Scale spatial circle relative to standard deviation 2*dx
        rad_x = 2.0 * dx_val
        rad_y = 2.0 * dy_val
        fig_domain.add_trace(go.Scatter(
            x=state['x0'] + rad_x * np.cos(t_theta),
            y=state['y0'] + rad_y * np.sin(t_theta),
            line=dict(color="rgba(245, 158, 11, 0.4)", width=1.5, dash="dot"),
            name="Source Width (2*dx, 2*dy)",
            hoverinfo="skip"
        ))

    # Domain Plot Layout Tuning
    fig_domain.update_layout(
        template=plot_style["template"],
        margin=dict(l=40, r=40, t=50, b=92),
        xaxis=dict(title="X Coordinate (km)", range=[-state['Lx']*1.1, state['Lx']*1.1], gridcolor=plot_style["grid"], color=plot_style["axis"]),
        yaxis=dict(title="Depth Y (km)", range=[state['Ly']*1.05, -0.5], gridcolor=plot_style["grid"], color=plot_style["axis"], scaleanchor="x", scaleratio=1),
        title=(
            "2D Mesh Geometry "
            f"(Δx {format_resolution_meters(dx_resolution)}, "
            f"Δy {format_resolution_meters(dy_resolution)})"
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            bgcolor=plot_style["legend_bg"]
        ),
        plot_bgcolor=plot_style["plot_bg"],
        paper_bgcolor=plot_style["paper_bg"],
        font=dict(color=plot_style["axis"], family="-apple-system, BlinkMacSystemFont, SF Pro Text, Segoe UI, sans-serif")
    )

    # -----------------------------------------------------------------------
    # PLOT 2: Friction Curve Figure
    # -----------------------------------------------------------------------
    fig_fric = go.Figure()

    if state['fric_law'] == 'SW':
        # Slip Weakening: friction coeff vs slip distance
        slips = np.linspace(0.0, max(0.1, state['D_c'] * 2.0), 200)
        coeffs = np.zeros_like(slips)
        for idx, s in enumerate(slips):
            if s < state['D_c']:
                coeffs[idx] = state['alp_s'] - (state['alp_s'] - state['alp_d']) * s / state['D_c']
            else:
                coeffs[idx] = state['alp_d']

        fig_fric.add_trace(go.Scatter(
            x=slips, y=coeffs,
            line=dict(color="rgb(6, 182, 212)", width=3),
            name="Linear Weakening"
        ))
        # DC indicator line
        fig_fric.add_vline(x=state['D_c'], line_width=1.5, line_dash="dash", line_color=plot_style["vline"])
        fig_fric.add_annotation(x=state['D_c'], y=state['alp_s'], text="Dc", showarrow=False, xshift=15)

        fig_fric.update_layout(
            template=plot_style["template"],
            margin=dict(l=40, r=40, t=40, b=40),
            xaxis=dict(title="Fault Slip (meters)", gridcolor=plot_style["grid"], color=plot_style["axis"]),
            yaxis=dict(title="Friction Coefficient f(d)", gridcolor=plot_style["grid"], color=plot_style["axis"]),
            title=f"Slip-Weakening (Static={state['alp_s']}, Dynamic={state['alp_d']})",
            plot_bgcolor=plot_style["plot_bg"],
            paper_bgcolor=plot_style["paper_bg"],
            font=dict(color=plot_style["axis"])
        )
    else:
        # Rate & State: Steady state friction vs sliding velocity (log scale)
        velocities = np.logspace(-9, -1, 200)
        # mu_ss(V) = f0 + (a - b) * ln(V/V0)
        coeffs = state['f0'] + (state['a'] - state['b']) * np.log(velocities / state['V0'])

        fig_fric.add_trace(go.Scatter(
            x=velocities, y=coeffs,
            line=dict(color="rgb(168, 85, 247)", width=3),
            name="Steady-State Friction"
        ))
        # V0 reference line
        fig_fric.add_vline(x=state['V0'], line_width=1.5, line_dash="dash", line_color=plot_style["vline"])
        fig_fric.add_annotation(x=state['V0'], y=coeffs[100], text="V0", showarrow=False, xshift=15, yshift=15)

        fig_fric.update_layout(
            template=plot_style["template"],
            margin=dict(l=40, r=40, t=40, b=40),
            xaxis=dict(title="Sliding Velocity V (m/s) [Log Scale]", type="log", gridcolor=plot_style["grid"], color=plot_style["axis"]),
            yaxis=dict(title="Friction Coefficient f_ss", gridcolor=plot_style["grid"], color=plot_style["axis"]),
            title=f"Rate & State Steady-State (a-b={state['a']-state['b']:.4f})",
            plot_bgcolor=plot_style["plot_bg"],
            paper_bgcolor=plot_style["paper_bg"],
            font=dict(color=plot_style["axis"])
        )

    # -----------------------------------------------------------------------
    # PLOT 3: Stress Perturbation Figure
    # -----------------------------------------------------------------------
    fig_traction = go.Figure()
    y_coords = np.linspace(0.0, state['Ly'], 300)
    tractions = np.zeros_like(y_coords)

    if state['fric_law'] == 'SW':
        # SW nucleation: constant stress increase inside the configured patch.
        for idx, y in enumerate(y_coords):
            if nuc_active and abs(y - state['Y0']) <= state['nucleation_half_width']:
                tractions[idx] = state['Tau_0_SW'] + state['sw_nucleation_stress']
            else:
                tractions[idx] = state['Tau_0_SW']

        fig_traction.add_trace(go.Scatter(
            x=tractions, y=y_coords,
            line=dict(color="rgb(239, 68, 68)", width=3),
            name="SW Stress Profile"
        ))
    else:
        # RS nucleation: background + configured stress bump.
        for idx, y in enumerate(y_coords):
            r_nuc = abs(y - state['Y0'])
            if nuc_active and r_nuc < state['rs_nucleation_radius']:
                r2 = r_nuc * r_nuc
                rad2 = state['rs_nucleation_radius'] * state['rs_nucleation_radius']
                f_nuc = math.exp(r2 / (r2 - rad2))
                tractions[idx] = state['Tau_0_RS'] + state['rs_nucleation_stress'] * f_nuc
            else:
                tractions[idx] = state['Tau_0_RS']

        fig_traction.add_trace(go.Scatter(
            x=tractions, y=y_coords,
            line=dict(color="rgb(239, 68, 68)", width=3),
            name="RS Stress Profile"
        ))

    fig_traction.update_layout(
        template=plot_style["template"],
        margin=dict(l=40, r=40, t=40, b=40),
        xaxis=dict(title="Shear Traction (MPa)", gridcolor=plot_style["grid"], color=plot_style["axis"]),
        yaxis=dict(title="Depth along fault (km)", range=[state['Ly']*1.02, -0.2], gridcolor=plot_style["grid"], color=plot_style["axis"]),
        title="Initial Stress Perturbation along Fault",
        plot_bgcolor=plot_style["plot_bg"],
        paper_bgcolor=plot_style["paper_bg"],
        font=dict(color=plot_style["axis"])
    )

    # -----------------------------------------------------------------------
    # PLOT 4: Point Source Temporal Profile Figure
    # -----------------------------------------------------------------------
    fig_src_temp = go.Figure()
    
    # Time array: from max(0, t0 - 4*T) to min(tend, t0 + 4*T)
    t_start_plot = max(0.0, state['t0'] - 4.0 * state['T'])
    t_end_plot = min(state['tend'], state['t0'] + 4.0 * state['T'])
    if t_end_plot <= t_start_plot:
        t_end_plot = t_start_plot + 1.0
        
    t_vals = np.linspace(t_start_plot, t_end_plot, 500)
    f_t = np.zeros_like(t_vals)
    
    if state['source_type'] == 'CosineDoubleCoupled':
        for idx, t in enumerate(t_vals):
            if abs(t - state['t0']) <= 0.5 * state['T'] and state['T'] > 0.0:
                f_t[idx] = (1.0 / state['T']) * (1.0 + math.cos(2.0 * math.pi * (t - state['t0']) / state['T']))
    else: # Gaussian
        sigma_t = state['T']
        if sigma_t > 0.0:
            f_t = (1.0 / (sigma_t * math.sqrt(2.0 * math.pi))) * np.exp(-((t_vals - state['t0'])**2) / (2.0 * sigma_t**2))

    # Scale by M0 to show physical source strength
    f_t_scaled = state['M0'] * f_t

    fig_src_temp.add_trace(go.Scatter(
        x=t_vals, y=f_t_scaled,
        line=dict(color="rgb(245, 158, 11)", width=3),
        name="Source Pulse Shape"
    ))
    
    fig_src_temp.update_layout(
        template=plot_style["template"],
        margin=dict(l=40, r=40, t=40, b=40),
        xaxis=dict(title="Time (s)", gridcolor=plot_style["grid"], color=plot_style["axis"]),
        yaxis=dict(title="Source Amplitude M0 * f(t) (MPa/s)", gridcolor=plot_style["grid"], color=plot_style["axis"]),
        title=f"Source Temporal Evolution (t0={state['t0']} s, Duration T={state['T']} s)",
        plot_bgcolor=plot_style["plot_bg"],
        paper_bgcolor=plot_style["paper_bg"],
        font=dict(color=plot_style["axis"])
    )

    # -----------------------------------------------------------------------
    # PLOT 5: Point Source Spatial Shape (Heatmap/Contour)
    # -----------------------------------------------------------------------
    fig_src_spat = go.Figure()
    
    dx_val = state['Lx'] / (state['nx'] - 1)
    dy_val = state['Ly'] / (state['ny'] - 1)
    sigma_x = 2.0 * dx_val
    sigma_y = 2.0 * dy_val
    
    x_range = np.linspace(max(-state['Lx'], state['x0'] - 4*sigma_x), min(0.0, state['x0'] + 4*sigma_x), 60)
    y_range = np.linspace(max(0.0, state['y0'] - 4*sigma_y), min(state['Ly'], state['y0'] + 4*sigma_y), 60)
    
    if state['M0'] > 0.0 and sigma_x > 0.0 and sigma_y > 0.0:
        X, Y = np.meshgrid(x_range, y_range)
        norm_x = 1.0 / math.sqrt(2.0 * math.pi * sigma_x * sigma_x)
        norm_y = 1.0 / math.sqrt(2.0 * math.pi * sigma_y * sigma_y)
        
        G = norm_x * norm_y * np.exp(-((X - state['x0'])**2) / (2.0 * sigma_x**2) - ((Y - state['y0'])**2) / (2.0 * sigma_y**2))
        Z = state['M0'] * G
        
        fig_src_spat.add_trace(go.Heatmap(
            x=x_range, y=y_range, z=Z,
            colorscale="solar",
            colorbar=dict(title="Moment Density (MPa)"),
            hoverinfo="x+y+z"
        ))
        
        fig_src_spat.add_trace(go.Scatter(
            x=[state['x0']], y=[state['y0']],
            marker=dict(symbol="star", size=12, color="white", line=dict(color="black", width=1)),
            name="Source Center", showlegend=False
        ))
        
        fig_src_spat.update_layout(
            template=plot_style["template"],
            margin=dict(l=40, r=40, t=40, b=40),
            xaxis=dict(title="X Coordinate (km)", gridcolor=plot_style["grid"], color=plot_style["axis"]),
            yaxis=dict(title="Depth Y (km)", range=[y_range[-1], y_range[0]], gridcolor=plot_style["grid"], color=plot_style["axis"], scaleanchor="x", scaleratio=1),
            title="Source Spatial Moment Injection (2D Gaussian width=2*dx)",
            plot_bgcolor=plot_style["plot_bg"],
            paper_bgcolor=plot_style["paper_bg"],
            font=dict(color=plot_style["axis"])
        )
    else:
        fig_src_spat.update_layout(
            template=plot_style["template"],
            margin=dict(l=40, r=40, t=40, b=40),
            title="Set Moment Amplitude M0 > 0 to visualize spatial shape",
            plot_bgcolor=plot_style["plot_bg"],
            paper_bgcolor=plot_style["paper_bg"],
            font=dict(color=plot_style["axis"])
        )

    # -----------------------------------------------------------------------
    # Packing return list
    # -----------------------------------------------------------------------
    return [
        fig_domain,
        fig_fric,
        fig_traction,
        fig_src_temp,
        fig_src_spat,
        show_grid,
        state['geometry'],
        state['surface_geometry'],
        state['fault_geometry'],
        state['surface_amplitude'],
        state['surface_half_width'],
        state['fault_dip_deg'],
        state['fault_amplitude'],
        state['simulation_type'],
        state['output_prefix'],
        state['output_format'],
        state['output_compression'],
        str(state['output_streaming']).lower(),
        str(state['output_timing']).lower(),
        state['absorbing_method'],
        state['pml_width'],
        state['pml_profile_order'],
        state['pml_reflection_target'],
        state['pml_max_damping'],
        [
            side for side, enabled in (
                ('x', state['pml_apply_x']),
                ('y_bottom', state['pml_apply_y_bottom']),
                ('y_top', state['pml_apply_y_top']),
            )
            if enabled
        ],
        raw_content,
        state['Lx'], state['Ly'], state['nx'], state['ny'],
        state['cp'], state['cs'], state['rho'], state['cfl'], state['tend'],
        state['fd_type'], state['sbp_family'], str(state['fd_order']),
        fd_order_options(state['fd_type']),
        str(state['order']), state['mode'], state['fric_law'], state['Y0'],
        state['nucleation_half_width'], state['sw_nucleation_stress'],
        state['rs_nucleation_radius'], state['rs_nucleation_stress'],
        state['rs_nucleation_rise_time'],
        state['M0'], state['x0'], state['y0'], state['t0'], state['T'],
        state['source_type'],
        str(state['r_l_0']), str(state['r_l_2']), str(state['r_l_3']),
        str(state['r_r_0']), str(state['r_r_2']), str(state['r_r_3']),
        state['Tau_0_SW'], state['sigma_n'], state['alp_s'], state['alp_d'], state['D_c'],
        state['Tau_0_RS'], state['sigma_n_RS'], state['f0'], state['a'], state['b'],
        state['V0'], state['L0'], state['psi_init'], state['Vin'],
        max_lx, max_ly, max_y0, min_src_x, max_src_x, max_src_y,
        y0_marks, src_x_marks, src_y_marks
    ]


# File download handler callback
@app.callback(
    Output("download-link", "data"),
    Input("btn-download", "n_clicks"),
    State("textarea-raw-content", "value"),
    prevent_initial_call=True
)
def handle_download(n_clicks, raw_txt):
    if not raw_txt:
        return dash.no_update
    # Clean output file naming
    parsed = parse_infile_content(raw_txt)
    prefix = parsed.get('output_prefix', 'rupture_2d')
    filename = f"{prefix}.in"
    return dcc.send_data_frame(
        writer=lambda df, path: open(path, 'w').write(raw_txt),
        filename=filename,
        df=None
    )


# ---------------------------------------------------------------------------
# Server startup
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("\nStarting WaveQLab 2D Studio Dash App...")
    print("Open http://127.0.0.1:8051/ in your browser.\n")
    app.run(debug=True, port=8051)
