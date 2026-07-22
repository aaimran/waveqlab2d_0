"""Domain and coordinate initialization helpers."""

import numpy as np

import geometry_2d as Geometry


def init_domains(p):
    """Build coordinate grids and the dynamic-rupture nucleation mask."""
    nx_l = p['nx_left']
    nx_r = p['nx_right']
    ny_l = p.get('ny_left', p['ny'])
    ny_r = p.get('ny_right', p['ny'])
    dx_l = p['dx_left']
    dx_r = p['dx_right']
    dy_l = p.get('dy_left', p['dy'])
    dy_r = p.get('dy_right', p['dy'])
    x_left_length = float(p['x_left_length'])

    x_left = -x_left_length + np.arange(nx_l, dtype=np.float64) * dx_l
    x_right = np.arange(nx_r, dtype=np.float64) * dx_r
    y_left = np.arange(ny_l, dtype=np.float64) * dy_l
    y_right = np.arange(ny_r, dtype=np.float64) * dy_r

    X_l, Y_l = np.meshgrid(x_left, y_left, indexing='ij')
    X_r, Y_r = np.meshgrid(x_right, y_right, indexing='ij')

    # Fault arrays live on the fine (left) grid when asymmetric_y
    y_fault = y_left if ny_l >= ny_r else y_right
    ny_fault = max(ny_l, ny_r)
    half_width = float(p['nucleation_half_width'])
    Y_fault = (np.abs(y_fault - float(p['Y0'])) <= half_width).astype(np.float64).reshape(ny_fault, 1)
    return X_l, Y_l, X_r, Y_r, Y_fault


def init_geometry(p):
    """Build the complete Cartesian or curvilinear geometry contract."""
    geometry = Geometry.build_geometry(p)
    coordinate = geometry.fault_s if p.get('fault_coordinate') == 'arc_length' else geometry.fault_y
    half_width = float(p['nucleation_half_width'])
    center = float(p['Y0'])
    mask = (np.abs(coordinate - center) <= half_width).astype(np.float64).reshape(p['ny'], 1)
    return geometry, mask
