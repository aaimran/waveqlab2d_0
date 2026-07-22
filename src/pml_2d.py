"""Python-side PML profile and state initialization helpers."""

from dataclasses import dataclass
from math import log

import numpy as np


@dataclass(frozen=True)
class PmlState:
    enabled: bool
    sigma_x_l: np.ndarray
    sigma_x_r: np.ndarray
    sigma_y: np.ndarray
    aux_l: np.ndarray
    aux_r: np.ndarray


def auto_sigma_max(cmax, reflection_target, profile_order, layer_thickness):
    """Estimate polynomial PML maximum damping from target reflection."""
    if layer_thickness <= 0.0:
        return 0.0
    return (
        -(float(profile_order) + 1.0)
        * float(cmax)
        * log(float(reflection_target))
        / (2.0 * float(layer_thickness))
    )


def _edge_profile(width, sigma_max, profile_order):
    """Return a one-sided profile with max damping at the outer boundary."""
    if width <= 0:
        return np.zeros(0, dtype=np.float64)
    profile = np.empty(width, dtype=np.float64)
    for k in range(width):
        distance_from_interior = width - k
        s = distance_from_interior / width
        profile[k] = sigma_max * s**profile_order
    return profile


def _resolve_sigma_max(p, spacing):
    if p['pml_max_damping'] == 'auto':
        return auto_sigma_max(
            float(p['cp']),
            float(p['pml_reflection_target']),
            int(p['pml_profile_order']),
            int(p['pml_width']) * float(spacing),
        )
    return float(p['pml_max_damping'])


def build_pml_state(p):
    """
    Build damping profiles and full-grid auxiliary arrays.

    This creates the Python-side state needed by future PML kernels. It does not
    change the current SAT-only simulation path by itself.
    """
    nx_l = int(p['nx_left'])
    nx_r = int(p['nx_right'])
    ny = int(p['ny'])
    nf = int(p['nf'])
    width = int(p['pml_width'])
    enabled = p['absorbing_method'] == 'pml' and width > 0

    sigma_x_l = np.zeros(nx_l, dtype=np.float64)
    sigma_x_r = np.zeros(nx_r, dtype=np.float64)
    sigma_y = np.zeros(ny, dtype=np.float64)
    n_aux = 2 * nf
    aux_l = np.zeros((nx_l, ny, n_aux), dtype=np.float64)
    aux_r = np.zeros((nx_r, ny, n_aux), dtype=np.float64)

    if not enabled:
        return PmlState(
            enabled=False,
            sigma_x_l=sigma_x_l,
            sigma_x_r=sigma_x_r,
            sigma_y=sigma_y,
            aux_l=aux_l,
            aux_r=aux_r,
        )

    profile_order = int(p['pml_profile_order'])
    if p.get('pml_x_left', p['pml_apply_x']) or p.get('pml_x_right', p['pml_apply_x']):
        sigma_max_x_l = _resolve_sigma_max(p, p['dx_left'])
        sigma_max_x_r = _resolve_sigma_max(p, p['dx_right'])
        edge_x_l = _edge_profile(width, sigma_max_x_l, profile_order)
        edge_x_r = _edge_profile(width, sigma_max_x_r, profile_order)
        if p.get('pml_x_left', p['pml_apply_x']):
            sigma_x_l[:width] = edge_x_l
        if p.get('pml_x_right', p['pml_apply_x']):
            sigma_x_r[-width:] = edge_x_r[::-1]

    sigma_max_y = _resolve_sigma_max(p, p['dy'])
    edge_y = _edge_profile(width, sigma_max_y, profile_order)
    if p.get('pml_y_surface', p['pml_apply_y_bottom']):
        sigma_y[:width] = np.maximum(sigma_y[:width], edge_y)
    if p.get('pml_y_depth', p['pml_apply_y_top']):
        sigma_y[-width:] = np.maximum(sigma_y[-width:], edge_y[::-1])

    return PmlState(
        enabled=True,
        sigma_x_l=np.ascontiguousarray(sigma_x_l),
        sigma_x_r=np.ascontiguousarray(sigma_x_r),
        sigma_y=np.ascontiguousarray(sigma_y),
        aux_l=np.ascontiguousarray(aux_l),
        aux_r=np.ascontiguousarray(aux_r),
    )
