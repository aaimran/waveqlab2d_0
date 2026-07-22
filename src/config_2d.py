"""Configuration parsing, validation, and derived parameters for WaveQLab 2D."""

import hashlib
import json
import os
import sys

import numpy as np

import fd_2d as FD
import q_2d as Q
import thermal_pressurization_2d as TP

DEFAULTS = dict(
    compute_backend='cpu',
    precision='float64',
    gpu_device='auto',
    gpu_block_x=16,
    gpu_block_y=8,
    gpu_fault_threads=256,
    gpu_memory_fraction=0.85,
    gpu_output_buffers=2,
    gpu_diagnostics_stride=100,
    output_prefix='rupture_2d',
    output_format='npz',
    output_compression='compressed',
    output_streaming=False,
    output_timing=True,
    output_mode='domain',
    output_xlim='full',
    output_ylim='full',
    station_file='none',
    station_stride=1,
    station_interpolation='nearest',
    station_include_fault=True,
    scec_export=False,
    scec_problem='none',
    scec_author='none',
    scec_output_dir='auto',
    scec_time_stride=1,
    scec_validate=True,
    absorbing_method='sat',
    pml_width=20,
    pml_profile_order=3,
    pml_reflection_target=1.0e-6,
    pml_max_damping='auto',
    pml_x_left=True,
    pml_x_right=True,
    pml_y_surface=False,
    pml_y_depth=True,
    pml_apply_x=True,
    pml_apply_y_bottom=False,
    pml_apply_y_top=True,
    boundary_x_left='absorbing',
    boundary_x_right='absorbing',
    boundary_y_surface='free',
    boundary_y_depth='absorbing',
    geometry='cartesian',
    geometry_mapping='transfinite',
    geometry_interpolation='linear',
    geometry_file_units='km',
    surface_geometry='flat',
    surface_file='none',
    surface_extrapolation='error',
    surface_shape='cosine_hill',
    surface_amplitude=0.0,
    surface_center_x=0.0,
    surface_half_width=5.0,
    surface_wavelength=10.0,
    fault_geometry='vertical',
    fault_file='none',
    fault_extrapolation='error',
    fault_shape='sine',
    fault_surface_x=0.0,
    fault_dip_deg=90.0,
    fault_amplitude=0.0,
    fault_wavelength=20.0,
    geometry_smoothing='none',
    geometry_metric_method='sbp',
    geometry_min_jacobian_ratio=0.05,
    geometry_max_aspect_ratio=20.0,
    geometry_max_skew_deg=75.0,
    geometry_intersection_tolerance=1.0e-8,
    geometry_report=True,
    fault_coordinate='depth',
    initial_stress_frame='fault_local',
    sxx0=0.0,
    syy0=0.0,
    sxy0=0.0,
    sxz0=0.0,
    syz0=0.0,
    fault_parameter_file='none',
    fault_parameter_tolerance=1.0e-8,
    fault_thermal_model='none',
    rs_state_law='aging',
    rs_fully_weakened_friction=0.2,
    rs_weakening_velocity=0.1,
    rs_strengthening_velocity_increment=0.9,
    rs_transition_center=30.0,
    rs_transition_half_width=15.0,
    rs_transition_width=3.0,
    tp_thermal_diffusivity=1.0e-6,
    tp_hydraulic_diffusivity=1.0e-4,
    tp_volumetric_heat_capacity=2.7,
    tp_pressurization_coefficient=0.1,
    tp_gaussian_width=0.010,
    tp_initial_temperature=483.15,
    tp_initial_pore_pressure=80.0,
    tp_nz=101,
    tp_z_max=0.2,
    topography_taper_to_pml=True,
    topography_taper_width=10,
    require_cartesian_pml=True,
    response='elastic',
    q_storage='conventional',
    coarse_grain=False,
    coarse_grain_tile_x=2,
    coarse_grain_tile_y=2,
    coarse_grain_pattern='cyclic',
    coarse_grain_seed=0,
    q_mechanisms=8,
    q_fit_fmin=0.05,
    q_fit_fmax=10.0,
    q_coeff_source='builtin',
    q_coeff_file='none',
    q_fit_method='least_squares',
    Qp=1.0e9,
    Qs=1.0e9,
    q_transition_frequency=1.0,
    q_gamma_s=0.0,
    q_gamma_p=0.0,
    Qs0=1.0e9,
    Qp0=1.0e9,
    q_min=15.0,
    q_low_loss_threshold=200.0,
    iplot=5,
    fd_type='central',
    sbp_family='diagonal',
    fd_order=6,
    Lx=10.0,
    Ly=20.0,
    x_left_length=10.0,
    x_right_length=10.0,
    y_length=20.0,
    y_left_length=20.0,
    y_right_length=20.0,
    x_left_resolution='auto',
    x_right_resolution='auto',
    y_resolution='auto',
    y_left_resolution='auto',
    y_right_resolution='auto',
    nx=26,
    nx_left=26,
    nx_right=26,
    ny=51,
    ny_left=51,
    ny_right=51,
    cs=3.464,
    cp=6.0,
    rho=2.6702,
    cfl=0.5,
    tend=10.0,
    order=6,
    mode='II',
    fric_law='SW',
    Y0=10.0,
    nucleation_half_width=1.5,
    sw_nucleation_stress=11.6,
    rs_nucleation_radius=3.0,
    rs_nucleation_stress=25.0,
    rs_nucleation_rise_time=1.0,
    x0=-15.0,
    y0=7.5,
    t0=0.0,
    T=0.1,
    M0=0.0,
    source_type='Gaussian',
    simulation_type='DynamicRupture',
    interface='dynamic_rupture',
    r_l_0=0.,
    r_l_1=0.,
    r_l_2=1.,
    r_l_3=0.,
    r_r_0=0.,
    r_r_1=0.,
    r_r_2=1.,
    r_r_3=0.,
    Tau_0_SW=70.0,
    alp_s=0.677,
    alp_d=0.525,
    D_c=0.4,
    sw_cohesion=0.0,
    sigma_n=120.0,
    Tau_0_RS=75.0,
    f0=0.6,
    a=0.008,
    b=0.012,
    V0=1.0e-6,
    L0=0.02,
    psi_init=0.4367,
    sigma_n_RS=120.0,
    Vin=2.0e-12,
)

VALID_FRIC_LAWS = ('SW', 'RS')
VALID_MODES = ('II', 'III')
VALID_OUTPUT_FORMATS = ('npz', 'hdf5')
VALID_OUTPUT_COMPRESSION = ('compressed', 'uncompressed')
VALID_OUTPUT_MODES = (
    'domain',
    'stations',
    'domain_and_stations',
    'subdomain',
    'subdomain_and_stations',
)
VALID_STATION_INTERPOLATION = ('nearest', 'bilinear')
VALID_ABSORBING_METHODS = ('sat', 'pml')
VALID_INTERFACES = ('none', 'locked', 'dynamic_rupture')
VALID_BOUNDARY_TYPES = ('absorbing', 'free', 'locked')
VALID_GEOMETRIES = ('cartesian', 'curvilinear')
VALID_SURFACE_GEOMETRIES = ('flat', 'analytic', 'file')
VALID_FAULT_GEOMETRIES = ('vertical', 'planar', 'analytic', 'file')
VALID_COMPUTE_BACKENDS = ('cpu', 'cuda', 'mps', 'auto')
VALID_PRECISIONS = ('float64', 'float32')
BOUNDARY_COEFFICIENTS = {
    'absorbing': 0.0,
    'free': 1.0,
    'locked': 1.0,
}
COEFFICIENT_BOUNDARIES = {
    0.0: 'absorbing',
    1.0: 'free',
}
GEOMETRY_ALIASES = (
    'Lx',
    'Ly',
    'nx',
    'ny',
    'x_left_length',
    'x_right_length',
    'y_length',
    'y_left_length',
    'y_right_length',
    'x_left_resolution',
    'x_right_resolution',
    'y_resolution',
    'y_left_resolution',
    'y_right_resolution',
    'nx_left',
    'nx_right',
    'ny_left',
    'ny_right',
)
VALID_FD_TYPES = FD.IMPLEMENTED_FD_TYPES
VALID_SBP_FAMILIES = FD.IMPLEMENTED_SBP_FAMILIES
PLANNED_FD_TYPES = FD.PLANNED_FD_TYPES
PLANNED_FD_ORDERS = FD.PLANNED_FD_ORDERS
IMPLEMENTED_FD_ORDERS = FD.IMPLEMENTED_FD_ORDERS


def parse_infile(path):
    """Parse a key=value input file and return typed values."""
    raw = {}
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line or '=' not in line:
                continue
            key, value = [s.strip() for s in line.split('=', 1)]
            if key:
                raw[key] = value

    params = {}
    for key, value in raw.items():
        if key in (
            'fric_law',
            'mode',
            'output_prefix',
            'source_type',
            'simulation_type',
            'interface',
            'output_format',
            'output_compression',
            'output_mode',
            'output_xlim',
            'output_ylim',
            'station_file',
            'station_interpolation',
            'scec_problem',
            'scec_author',
            'scec_output_dir',
            'absorbing_method',
            'pml_max_damping',
            'boundary_x_left',
            'boundary_x_right',
            'boundary_y_surface',
            'boundary_y_depth',
            'geometry',
            'geometry_mapping',
            'geometry_interpolation',
            'geometry_file_units',
            'surface_geometry',
            'surface_file',
            'surface_extrapolation',
            'surface_shape',
            'fault_geometry',
            'fault_file',
            'fault_extrapolation',
            'fault_shape',
            'geometry_smoothing',
            'geometry_metric_method',
            'fault_coordinate',
            'initial_stress_frame',
            'fault_parameter_file',
            'fault_thermal_model',
            'rs_state_law',
            'response',
            'q_storage',
            'coarse_grain_pattern',
            'q_coeff_source',
            'q_coeff_file',
            'q_fit_method',
            'fd_type',
            'sbp_family',
            'compute_backend',
            'precision',
            'gpu_device',
        ):
            params[key] = value.strip()
            continue
        for conv in (int, float):
            try:
                params[key] = conv(value)
                break
            except ValueError:
                pass
        else:
            params[key] = value
    return params


def build_params(user, num_threads):
    """Merge user values over defaults and derive grid/time/material values."""
    p = dict(DEFAULTS)
    p.update(user)
    p['_user_keys'] = tuple(sorted(user))

    _normalize_geometry(p, user)
    p['_fd_order_mismatch'] = (
        'fd_order' in user
        and 'order' in user
        and int(user['fd_order']) != int(user['order'])
    )
    if 'fd_order' not in user and 'order' in user:
        p['fd_order'] = user['order']
    p['fd_order'] = int(p.get('fd_order', p['order']))
    p['order'] = int(p.get('order', p['fd_order']))
    p['fric_law'] = p['fric_law'].upper()
    p['mode'] = p['mode'].upper()
    p['simulation_type'] = str(p.get('simulation_type', 'DynamicRupture'))
    p['interface'] = _normalize_interface(p, user)
    p['fd_type'] = str(p['fd_type']).lower()
    p['sbp_family'] = str(p['sbp_family']).lower()
    p['fd_type_code'] = FD.fd_type_code(p['fd_type']) if p['fd_type'] in FD.FD_TYPE_CODES else -1
    p['sbp_family_code'] = (
        FD.sbp_family_code(p['sbp_family']) if p['sbp_family'] in FD.SBP_FAMILY_CODES else -1
    )
    p['output_format'] = str(p['output_format']).lower()
    p['output_compression'] = str(p['output_compression']).lower()
    p['output_streaming'] = _as_bool(p['output_streaming'])
    p['output_timing'] = _as_bool(p['output_timing'])
    p['output_mode'] = str(p['output_mode']).lower()
    p['output_xlim'] = _parse_optional_range(p['output_xlim'], 'output_xlim')
    p['output_ylim'] = _parse_optional_range(p['output_ylim'], 'output_ylim')
    p['station_file'] = str(p['station_file']).strip()
    p['station_stride'] = int(p['station_stride'])
    p['station_interpolation'] = str(p['station_interpolation']).lower()
    p['station_include_fault'] = _as_bool(p['station_include_fault'])
    p['scec_export'] = _as_bool(p['scec_export'])
    p['scec_problem'] = str(p['scec_problem']).strip().upper().replace('_', '-')
    p['scec_author'] = str(p['scec_author']).strip()
    p['scec_output_dir'] = str(p['scec_output_dir']).strip()
    p['scec_time_stride'] = int(p['scec_time_stride'])
    p['scec_validate'] = _as_bool(p['scec_validate'])
    p['absorbing_method'] = str(p['absorbing_method']).lower()
    p['pml_width'] = int(p['pml_width'])
    p['pml_profile_order'] = int(p['pml_profile_order'])
    p['pml_reflection_target'] = float(p['pml_reflection_target'])
    if str(p['pml_max_damping']).lower() != 'auto':
        p['pml_max_damping'] = float(p['pml_max_damping'])
    else:
        p['pml_max_damping'] = 'auto'
    _normalize_boundaries(p, user)
    _normalize_pml_sides(p, user)
    p['geometry'] = str(p['geometry']).lower()
    p['geometry_mapping'] = str(p['geometry_mapping']).lower()
    p['geometry_interpolation'] = str(p['geometry_interpolation']).lower()
    p['geometry_file_units'] = str(p['geometry_file_units']).lower()
    p['surface_geometry'] = str(p['surface_geometry']).lower()
    p['surface_extrapolation'] = str(p['surface_extrapolation']).lower()
    p['surface_shape'] = str(p['surface_shape']).lower()
    p['fault_geometry'] = str(p['fault_geometry']).lower()
    p['fault_extrapolation'] = str(p['fault_extrapolation']).lower()
    p['fault_shape'] = str(p['fault_shape']).lower()
    p['geometry_smoothing'] = str(p['geometry_smoothing']).lower()
    p['geometry_metric_method'] = str(p['geometry_metric_method']).lower()
    p['fault_coordinate'] = str(p['fault_coordinate']).lower()
    p['initial_stress_frame'] = str(p['initial_stress_frame']).lower()
    p['fault_parameter_file'] = str(p['fault_parameter_file']).strip()
    p['fault_parameter_tolerance'] = float(p['fault_parameter_tolerance'])
    p['sw_cohesion'] = float(p['sw_cohesion'])
    p['fault_parameter_file_hash'] = _optional_file_hash(p['fault_parameter_file'])
    p['fault_thermal_model'] = TP.normalize_thermal_model(p['fault_thermal_model'])
    p['rs_state_law'] = str(p['rs_state_law']).strip().lower()
    for key in (
            'rs_fully_weakened_friction', 'rs_weakening_velocity',
            'rs_strengthening_velocity_increment', 'rs_transition_center',
            'rs_transition_half_width', 'rs_transition_width',
            'tp_thermal_diffusivity', 'tp_hydraulic_diffusivity',
            'tp_volumetric_heat_capacity', 'tp_pressurization_coefficient',
            'tp_gaussian_width', 'tp_initial_temperature',
            'tp_initial_pore_pressure', 'tp_z_max'):
        p[key] = float(p[key])
    p['tp_nz'] = int(p['tp_nz'])
    p['geometry_report'] = _as_bool(p['geometry_report'])
    p['topography_taper_to_pml'] = _as_bool(p['topography_taper_to_pml'])
    p['require_cartesian_pml'] = _as_bool(p['require_cartesian_pml'])
    for key in (
            'surface_amplitude', 'surface_center_x', 'surface_half_width',
            'surface_wavelength', 'fault_surface_x', 'fault_dip_deg',
            'fault_amplitude', 'fault_wavelength', 'geometry_min_jacobian_ratio',
            'geometry_max_aspect_ratio', 'geometry_max_skew_deg',
            'geometry_intersection_tolerance',
            'sxx0', 'syy0', 'sxy0', 'sxz0', 'syz0'):
        p[key] = float(p[key])
    p['topography_taper_width'] = int(p['topography_taper_width'])
    p['response'] = Q.normalize_response(p['response'])
    p['q_storage'] = str(p['q_storage']).lower()
    p['coarse_grain'] = _as_bool(p['coarse_grain'])
    p['coarse_grain_tile_x'] = int(p['coarse_grain_tile_x'])
    p['coarse_grain_tile_y'] = int(p['coarse_grain_tile_y'])
    p['coarse_grain_pattern'] = str(p['coarse_grain_pattern']).lower()
    p['coarse_grain_seed'] = int(p['coarse_grain_seed'])
    p['q_mechanisms'] = int(p['q_mechanisms'])
    p['q_fit_fmin'] = float(p['q_fit_fmin'])
    p['q_fit_fmax'] = float(p['q_fit_fmax'])
    p['q_coeff_source'] = str(p['q_coeff_source']).lower()
    p['q_coeff_file'] = str(p['q_coeff_file']).strip()
    p['q_fit_method'] = str(p['q_fit_method']).lower()
    p['Qp'] = float(p['Qp'])
    p['Qs'] = float(p['Qs'])
    p['q_transition_frequency'] = float(p['q_transition_frequency'])
    p['q_gamma_s'] = float(p['q_gamma_s'])
    p['q_gamma_p'] = float(p['q_gamma_p'])
    p['Qs0'] = float(p['Qs0'])
    p['Qp0'] = float(p['Qp0'])
    p['q_min'] = float(p['q_min'])
    p['q_low_loss_threshold'] = float(p['q_low_loss_threshold'])
    p['num_threads'] = int(num_threads)
    p['compute_backend'] = str(p['compute_backend']).strip().lower()
    p['precision'] = str(p['precision']).strip().lower()
    device = str(p['gpu_device']).strip().lower()
    p['gpu_device'] = device if device == 'auto' else int(device)
    p['gpu_block_x'] = int(p['gpu_block_x'])
    p['gpu_block_y'] = int(p['gpu_block_y'])
    p['gpu_fault_threads'] = int(p['gpu_fault_threads'])
    p['gpu_memory_fraction'] = float(p['gpu_memory_fraction'])
    p['gpu_output_buffers'] = int(p['gpu_output_buffers'])
    p['gpu_diagnostics_stride'] = int(p['gpu_diagnostics_stride'])

    p['dx'] = float(p['Lx']) / (p['nx'] - 1)
    p['dy'] = float(p['Ly']) / (p['ny'] - 1)

    if 'dt' not in p:
        min_spacing = min(float(p['dx_left']), float(p['dx_right']),
                          float(p.get('dy_left', p['dy'])),
                          float(p.get('dy_right', p['dy'])))
        p['dt'] = (
            float(p['cfl'])
            / np.sqrt(float(p['cp'])**2 + float(p['cs'])**2)
            * min_spacing
        )
    p['dt'] = float(p['dt'])
    p['nt'] = max(1, int(round(float(p['tend']) / p['dt'])))
    p['nf'] = 5 if p['mode'] == 'II' else 3

    mu = float(p['rho']) * float(p['cs'])**2
    lam = float(p['rho']) * float(p['cp'])**2 - 2.0 * mu
    p['mu'] = mu
    p['Lambda'] = lam
    p['twomulam'] = 2.0 * mu + lam

    if p['simulation_type'].upper() == 'DYNAMICRUPTURE':
        p['M0'] = 0.0

    return p


def _is_auto(value):
    return str(value).strip().lower() in ('auto', '', 'none')


def _set_if_absent(p, user, key, value):
    if key not in user:
        p[key] = value


def _check_alias_match(p, user, left_key, right_key, errors):
    if left_key in user and right_key in user and p[left_key] != p[right_key]:
        errors.append(f"{left_key}={p[left_key]} must agree with {right_key}={p[right_key]}")


def _derive_count(length, resolution, name):
    if float(length) <= 0.0:
        return 0
    if float(resolution) <= 0.0:
        raise ValueError(f"{name} must be positive")
    raw = float(length) / float(resolution)
    rounded = int(round(raw))
    if not np.isclose(raw, rounded, atol=1.0e-9, rtol=1.0e-9):
        raise ValueError(
            f"{name}={resolution} does not evenly divide length={length}; "
            f"length/resolution={raw}")
    return rounded + 1


def _normalize_geometry(p, user):
    if 'Lx_left' in user and 'x_left_length' not in user:
        p['x_left_length'] = user['Lx_left']
    if 'Lx_right' in user and 'x_right_length' not in user:
        p['x_right_length'] = user['Lx_right']
    if 'Ly_left' in user and 'y_left_length' not in user:
        p['y_left_length'] = user['Ly_left']
    if 'Ly_right' in user and 'y_right_length' not in user:
        p['y_right_length'] = user['Ly_right']
    if 'nxL' in user and 'nx_left' not in user:
        p['nx_left'] = user['nxL']
    if 'nxR' in user and 'nx_right' not in user:
        p['nx_right'] = user['nxR']
    if 'nyL' in user and 'ny_left' not in user:
        p['ny_left'] = user['nyL']
    if 'nyR' in user and 'ny_right' not in user:
        p['ny_right'] = user['nyR']

    if 'y_left_length' in user and 'y_length' not in user:
        p['y_length'] = p['y_left_length']
    if 'y_right_length' in user and 'y_length' not in user:
        p['y_length'] = p['y_right_length']
    if 'y_left_resolution' in user and 'y_resolution' not in user:
        p['y_resolution'] = p['y_left_resolution']
    if 'y_right_resolution' in user and 'y_resolution' not in user:
        p['y_resolution'] = p['y_right_resolution']
    if 'ny_left' in user and 'ny' not in user:
        p['ny'] = p['ny_left']
    if 'ny_right' in user and 'ny' not in user:
        p['ny'] = p['ny_right']

    if 'Lx' in user:
        _set_if_absent(p, user, 'x_left_length', user['Lx'])
        _set_if_absent(p, user, 'x_right_length', user['Lx'])
    elif 'x_left_length' in user or 'x_right_length' in user:
        if 'x_left_length' in user and 'x_right_length' not in user:
            p['x_right_length'] = p['x_left_length']
        if 'x_right_length' in user and 'x_left_length' not in user:
            p['x_left_length'] = p['x_right_length']
        p['Lx'] = p['x_left_length']

    if 'Ly' in user:
        _set_if_absent(p, user, 'y_length', user['Ly'])
    elif 'y_length' in user:
        p['Ly'] = p['y_length']

    if 'nx' in user:
        _set_if_absent(p, user, 'nx_left', user['nx'])
        _set_if_absent(p, user, 'nx_right', user['nx'])
    elif 'nx_left' in user or 'nx_right' in user:
        if 'nx_left' in user and 'nx_right' not in user:
            p['nx_right'] = p['nx_left']
        if 'nx_right' in user and 'nx_left' not in user:
            p['nx_left'] = p['nx_right']
        p['nx'] = p['nx_left']

    p['x_left_length'] = float(p['x_left_length'])
    p['x_right_length'] = float(p['x_right_length'])
    p['y_length'] = float(p['y_length'])
    p['Lx'] = float(p['Lx'])
    p['Ly'] = float(p['Ly'])

    p['_geometry_mismatch'] = []
    # y_left_length and y_right_length must match y_length (physical domain shared)
    for left_key, right_key, shared_key in (
            ('y_left_length', 'y_right_length', 'y_length'),):
        provided = [key for key in (left_key, right_key) if key in user]
        for key in provided:
            left_value = p[key]
            shared_value = p[shared_key]
            if _is_auto(left_value) and _is_auto(shared_value):
                continue
            if _is_auto(left_value) != _is_auto(shared_value) or not np.isclose(
                    float(left_value), float(shared_value), atol=1.0e-9, rtol=1.0e-9):
                p['_geometry_mismatch'].append(
                    f"{key}={left_value} must match the shared conforming "
                    f"{shared_key}={shared_value}")
    if not _is_auto(p['x_left_resolution']):
        derived = _derive_count(p['x_left_length'], float(p['x_left_resolution']), 'x_left_resolution')
        if 'nx_left' in user and int(user['nx_left']) != derived:
            p['_geometry_mismatch'].append(
                f"nx_left={user['nx_left']} must match "
                f"x_left_length/x_left_resolution + 1 = {derived}")
        p['nx_left'] = derived
    if not _is_auto(p['x_right_resolution']):
        derived = _derive_count(p['x_right_length'], float(p['x_right_resolution']), 'x_right_resolution')
        if 'nx_right' in user and int(user['nx_right']) != derived:
            p['_geometry_mismatch'].append(
                f"nx_right={user['nx_right']} must match "
                f"x_right_length/x_right_resolution + 1 = {derived}")
        p['nx_right'] = derived
    if not _is_auto(p['y_resolution']):
        derived = _derive_count(p['y_length'], float(p['y_resolution']), 'y_resolution')
        if 'ny' in user and int(user['ny']) != derived:
            p['_geometry_mismatch'].append(
                f"ny={user['ny']} must match y_length/y_resolution + 1 = {derived}")
        p['ny'] = derived

    p['nx_left'] = int(p['nx_left'])
    p['nx_right'] = int(p['nx_right'])
    p['nx'] = int(p['nx'])
    p['ny'] = int(p['ny'])

    # ny_left and ny_right may differ (nonconforming y grids).
    # Only use explicit user values; otherwise always sync to ny.
    if 'ny_left' in user:
        p['ny_left'] = int(user['ny_left'])
    else:
        p['ny_left'] = p['ny']
    if 'ny_right' in user:
        p['ny_right'] = int(user['ny_right'])
    else:
        p['ny_right'] = p['ny']

    if 'nx_left' in user or not _is_auto(p['x_left_resolution']):
        p['nx'] = p['nx_left']
    if 'x_left_length' in user or not _is_auto(p['x_left_resolution']):
        p['Lx'] = p['x_left_length']
    if 'y_length' in user or not _is_auto(p['y_resolution']):
        p['Ly'] = p['y_length']

    p['dx_left'] = p['x_left_length'] / max(p['nx_left'] - 1, 1)
    p['dx_right'] = p['x_right_length'] / max(p['nx_right'] - 1, 1)
    p['asymmetric_x'] = (
        not np.isclose(p['x_left_length'], p['x_right_length'], atol=1.0e-12, rtol=1.0e-12)
        or int(p['nx_left']) != int(p['nx_right'])
        or not np.isclose(p['dx_left'], p['dx_right'], atol=1.0e-12, rtol=1.0e-12)
    )
    p['dy'] = p['y_length'] / max(p['ny'] - 1, 1)
    p['dy_left'] = p['y_length'] / max(p['ny_left'] - 1, 1)
    p['dy_right'] = p['y_length'] / max(p['ny_right'] - 1, 1)
    p['asymmetric_y'] = int(p['ny_left']) != int(p['ny_right'])
    # Fault and geometry arrays live on the fine grid; update ny and dy accordingly
    if p['asymmetric_y']:
        p['ny'] = max(int(p['ny_left']), int(p['ny_right']))
        p['dy'] = p['y_length'] / max(p['ny'] - 1, 1)
    p['x_left_resolution'] = p['dx_left'] if _is_auto(p['x_left_resolution']) else float(p['x_left_resolution'])
    p['x_right_resolution'] = p['dx_right'] if _is_auto(p['x_right_resolution']) else float(p['x_right_resolution'])
    p['y_resolution'] = p['dy'] if _is_auto(p['y_resolution']) else float(p['y_resolution'])
    p['y_left_length'] = p['y_length']
    p['y_right_length'] = p['y_length']
    p['y_left_resolution'] = p['dy_left']
    p['y_right_resolution'] = p['dy_right']


def _normalize_interface(p, user):
    if 'interface' in user:
        text = str(p['interface']).strip().lower().replace('-', '_')
        if text in ('dynamicrupture', 'dynamic_rupture'):
            return 'dynamic_rupture'
        return text
    if str(p.get('simulation_type', 'DynamicRupture')).upper() == 'POINTSOURCE' and 'fric_law' not in user:
        return 'none'
    return 'dynamic_rupture'


def _boundary_coeff(name):
    return BOUNDARY_COEFFICIENTS.get(str(name).strip().lower())


def _normalize_boundaries(p, user):
    for key in ('boundary_x_left', 'boundary_x_right', 'boundary_y_surface', 'boundary_y_depth'):
        p[key] = str(p[key]).strip().lower()

    boundary_aliases = {
        'boundary_x_left': ('r_l_0',),
        'boundary_x_right': ('r_r_0',),
        'boundary_y_surface': ('r_l_2', 'r_r_2'),
        'boundary_y_depth': ('r_l_3', 'r_r_3'),
    }
    for boundary_key, legacy_keys in boundary_aliases.items():
        if boundary_key in user:
            coeff = _boundary_coeff(p[boundary_key])
            if coeff is not None:
                for legacy_key in legacy_keys:
                    p[legacy_key] = coeff
        else:
            coeffs = [float(p[legacy_key]) for legacy_key in legacy_keys]
            if coeffs and all(np.isclose(coeff, coeffs[0], atol=0.0, rtol=0.0) for coeff in coeffs):
                inferred = COEFFICIENT_BOUNDARIES.get(coeffs[0])
                if inferred is not None:
                    p[boundary_key] = inferred
    p['r_l_0'] = float(p['r_l_0'])
    p['r_l_1'] = float(p['r_l_1'])
    p['r_l_2'] = float(p['r_l_2'])
    p['r_l_3'] = float(p['r_l_3'])
    p['r_r_0'] = float(p['r_r_0'])
    p['r_r_1'] = float(p['r_r_1'])
    p['r_r_2'] = float(p['r_r_2'])
    p['r_r_3'] = float(p['r_r_3'])


def _normalize_pml_sides(p, user):
    for key in ('pml_x_left', 'pml_x_right', 'pml_y_surface', 'pml_y_depth'):
        if key in p:
            p[key] = _as_bool(p[key])

    if 'pml_apply_x' in user:
        if 'pml_x_left' not in user:
            p['pml_x_left'] = _as_bool(p['pml_apply_x'])
        if 'pml_x_right' not in user:
            p['pml_x_right'] = _as_bool(p['pml_apply_x'])
    if 'pml_apply_y_bottom' in user and 'pml_y_surface' not in user:
        p['pml_y_surface'] = _as_bool(p['pml_apply_y_bottom'])
    if 'pml_apply_y_top' in user and 'pml_y_depth' not in user:
        p['pml_y_depth'] = _as_bool(p['pml_apply_y_top'])

    p['pml_apply_x'] = bool(p['pml_x_left'] and p['pml_x_right'])
    p['pml_apply_y_bottom'] = bool(p['pml_y_surface'])
    p['pml_apply_y_top'] = bool(p['pml_y_depth'])


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ('1', 'true', 'yes', 'on'):
        return True
    if text in ('0', 'false', 'no', 'off'):
        return False
    return bool(value)


def _parse_optional_range(value, name):
    if value is None:
        return None
    if isinstance(value, (tuple, list, np.ndarray)):
        if len(value) != 2:
            raise ValueError(f"{name} must have exactly two values")
        return (float(value[0]), float(value[1]))
    text = str(value).strip().lower()
    if text in ('', 'none', 'full', 'all'):
        return None
    parts = [part.strip() for part in str(value).split(',')]
    if len(parts) != 2:
        raise ValueError(f"{name} must be full or a comma-separated range like -10,10")
    return (float(parts[0]), float(parts[1]))


def _fd_status_note(p):
    status = FD.coefficient_status(p['fd_type'], p['fd_order'], p['sbp_family'])
    if not status:
        return ""
    note = status.get('notes')
    if not note:
        return ""
    return f"; status: {note}"


def validate(p):
    """Validate a parameter dictionary, printing all errors before exit."""
    errors = []
    if p['compute_backend'] not in VALID_COMPUTE_BACKENDS:
        errors.append(
            f"compute_backend='{p['compute_backend']}' must be one of "
            f"{VALID_COMPUTE_BACKENDS}")
    if p['precision'] not in VALID_PRECISIONS:
        errors.append(f"precision='{p['precision']}' must be one of {VALID_PRECISIONS}")
    if isinstance(p['gpu_device'], int) and p['gpu_device'] < 0:
        errors.append("gpu_device must be auto or a nonnegative integer")
    if p['gpu_block_x'] < 1 or p['gpu_block_y'] < 1:
        errors.append("gpu_block_x and gpu_block_y must be positive")
    if p['gpu_block_x'] * p['gpu_block_y'] > 1024:
        errors.append("gpu_block_x * gpu_block_y must not exceed 1024")
    if not 0.0 < p['gpu_memory_fraction'] <= 1.0:
        errors.append("gpu_memory_fraction must satisfy 0 < value <= 1")
    if p['gpu_output_buffers'] < 1:
        errors.append("gpu_output_buffers must be >= 1")
    if p['gpu_diagnostics_stride'] < 1:
        errors.append("gpu_diagnostics_stride must be >= 1")

    if p['interface'] not in VALID_INTERFACES:
        errors.append(f"interface='{p['interface']}' must be one of {VALID_INTERFACES}")
    if p['interface'] == 'dynamic_rupture' and p['fric_law'] not in VALID_FRIC_LAWS:
        errors.append(f"fric_law='{p['fric_law']}' must be one of {VALID_FRIC_LAWS}")
    if p['fric_law'] not in VALID_FRIC_LAWS:
        errors.append(f"fric_law='{p['fric_law']}' must be one of {VALID_FRIC_LAWS}")
    if p['mode'] not in VALID_MODES:
        errors.append(f"mode='{p['mode']}' must be one of {VALID_MODES}")
    if p['output_format'] not in VALID_OUTPUT_FORMATS:
        errors.append(
            f"output_format='{p['output_format']}' must be one of {VALID_OUTPUT_FORMATS}")
    if p['output_compression'] not in VALID_OUTPUT_COMPRESSION:
        errors.append(
            f"output_compression='{p['output_compression']}' must be one of "
            f"{VALID_OUTPUT_COMPRESSION}")
    if p['output_streaming'] and p['output_format'] != 'hdf5':
        errors.append("output_streaming=true requires output_format=hdf5")
    if p['output_mode'] not in VALID_OUTPUT_MODES:
        errors.append(f"output_mode='{p['output_mode']}' must be one of {VALID_OUTPUT_MODES}")
    for key in ('output_xlim', 'output_ylim'):
        value = p.get(key)
        if value is not None:
            lo, hi = value
            if not np.isfinite(lo) or not np.isfinite(hi):
                errors.append(f"{key} values must be finite")
            elif not lo < hi:
                errors.append(f"{key}={value} must satisfy min < max")
    if p.get('output_xlim') is not None:
        xmin, xmax = p['output_xlim']
        if xmax < -float(p['Lx']) or xmin > float(p['Lx']):
            errors.append(f"output_xlim={p['output_xlim']} does not overlap x domain [-Lx, Lx]")
    if p.get('output_ylim') is not None:
        ymin, ymax = p['output_ylim']
        if ymax < 0.0 or ymin > float(p['Ly']):
            errors.append(f"output_ylim={p['output_ylim']} does not overlap y domain [0, Ly]")
    if p['station_interpolation'] not in VALID_STATION_INTERPOLATION:
        errors.append(
            f"station_interpolation='{p['station_interpolation']}' must be one of "
            f"{VALID_STATION_INTERPOLATION}")
    if int(p['station_stride']) < 1:
        errors.append(f"station_stride={p['station_stride']} must be >= 1")
    if int(p['scec_time_stride']) < 1:
        errors.append(f"scec_time_stride={p['scec_time_stride']} must be >= 1")
    if p['scec_export'] and p['scec_problem'] not in (
            'TPV10-2D', 'TPV105-2D', 'TPV205-2D'):
        errors.append(
            "scec_export=true requires TPV10-2D, TPV105-2D, or TPV205-2D")
    if p['output_mode'] in ('stations', 'domain_and_stations', 'subdomain_and_stations'):
        if p['station_file'].lower() in ('', 'none'):
            errors.append(f"output_mode='{p['output_mode']}' requires station_file")
    if p['absorbing_method'] not in VALID_ABSORBING_METHODS:
        errors.append(
            f"absorbing_method='{p['absorbing_method']}' must be one of "
            f"{VALID_ABSORBING_METHODS}")
    if p['geometry'] not in VALID_GEOMETRIES:
        errors.append(f"geometry='{p['geometry']}' must be one of {VALID_GEOMETRIES}")
    if p['surface_geometry'] not in VALID_SURFACE_GEOMETRIES:
        errors.append(
            f"surface_geometry='{p['surface_geometry']}' must be one of "
            f"{VALID_SURFACE_GEOMETRIES}")
    if p['fault_geometry'] not in VALID_FAULT_GEOMETRIES:
        errors.append(
            f"fault_geometry='{p['fault_geometry']}' must be one of "
            f"{VALID_FAULT_GEOMETRIES}")
    if p['geometry_mapping'] != 'transfinite':
        errors.append("geometry_mapping currently supports only transfinite")
    if p['geometry_interpolation'] != 'linear':
        errors.append("geometry_interpolation currently supports only linear")
    if p['geometry_file_units'] not in ('km', 'm'):
        errors.append("geometry_file_units must be one of ('km', 'm')")
    if p['surface_extrapolation'] != 'error':
        errors.append("surface_extrapolation currently supports only error")
    if p['fault_extrapolation'] != 'error':
        errors.append("fault_extrapolation currently supports only error")
    if p['geometry_smoothing'] != 'none':
        errors.append("geometry_smoothing currently supports only none")
    if p['geometry_metric_method'] != 'sbp':
        errors.append("geometry_metric_method currently supports only sbp")
    if p['surface_geometry'] == 'file' and not os.path.isfile(p['surface_file']):
        errors.append(f"surface_geometry=file requires surface_file='{p['surface_file']}'")
    if p['fault_geometry'] == 'file' and not os.path.isfile(p['fault_file']):
        errors.append(f"fault_geometry=file requires fault_file='{p['fault_file']}'")
    if p['surface_half_width'] <= 0.0 or p['surface_wavelength'] <= 0.0:
        errors.append("surface_half_width and surface_wavelength must be positive")
    if p['fault_wavelength'] <= 0.0:
        errors.append("fault_wavelength must be positive")
    if not 0.0 < p['fault_dip_deg'] < 180.0:
        errors.append("fault_dip_deg must be in (0, 180)")
    if not 0.0 < p['geometry_min_jacobian_ratio'] <= 1.0:
        errors.append("geometry_min_jacobian_ratio must be in (0, 1]")
    if p['geometry_max_aspect_ratio'] < 1.0:
        errors.append("geometry_max_aspect_ratio must be >= 1")
    if not 0.0 <= p['geometry_max_skew_deg'] < 90.0:
        errors.append("geometry_max_skew_deg must be in [0, 90)")
    if p['fault_coordinate'] not in ('depth', 'arc_length'):
        errors.append("fault_coordinate must be one of ('depth', 'arc_length')")
    if p['initial_stress_frame'] not in ('fault_local', 'global'):
        errors.append(
            f"initial_stress_frame must be 'fault_local' or 'global', "
            f"got {p['initial_stress_frame']!r}")
    if p['fault_parameter_tolerance'] <= 0.0:
        errors.append("fault_parameter_tolerance must be positive")
    if (
            p['fault_parameter_file'].lower() not in ('', 'none')
            and not os.path.isfile(p['fault_parameter_file'])):
        errors.append(
            f"fault_parameter_file not found: '{p['fault_parameter_file']}'")
    if p['topography_taper_width'] < 0:
        errors.append("topography_taper_width must be non-negative")
    if (
            p['geometry'] == 'curvilinear'
            and p['absorbing_method'] == 'pml'
            and p['require_cartesian_pml']
            and not p['topography_taper_to_pml']):
        errors.append(
            "topography_taper_to_pml=true is required when "
            "geometry=curvilinear and require_cartesian_pml=true")
    if p['geometry'] == 'cartesian':
        if p['surface_geometry'] != 'flat':
            errors.append("surface_geometry must be flat when geometry=cartesian")
        if p['fault_geometry'] != 'vertical':
            errors.append("fault_geometry must be vertical when geometry=cartesian")
    for key in ('boundary_x_left', 'boundary_x_right', 'boundary_y_surface', 'boundary_y_depth'):
        if p[key] not in VALID_BOUNDARY_TYPES:
            errors.append(f"{key}='{p[key]}' must be one of {VALID_BOUNDARY_TYPES}")
    _validate_boundary_alias('boundary_x_left', ('r_l_0',), p, errors)
    _validate_boundary_alias('boundary_x_right', ('r_r_0',), p, errors)
    _validate_boundary_alias('boundary_y_surface', ('r_l_2', 'r_r_2'), p, errors)
    _validate_boundary_alias('boundary_y_depth', ('r_l_3', 'r_r_3'), p, errors)
    _validate_geometry(p, errors)
    errors.extend(Q.validate_q_params(p))
    errors.extend(TP.validate_params(p))
    if p['response'] != Q.RESPONSE_ELASTIC:
        if p['mode'] not in ('II', 'III'):
            errors.append(f"response != elastic requires mode=II or mode=III, got {p['mode']!r}")
    if p['fd_type'] not in VALID_FD_TYPES and p['fd_type'] in PLANNED_FD_TYPES:
        errors.append(
            f"fd_type='{p['fd_type']}' is planned but not implemented yet "
            f"(implemented: {VALID_FD_TYPES}){_fd_status_note(p)}")
    elif p['fd_type'] not in VALID_FD_TYPES:
        errors.append(f"fd_type='{p['fd_type']}' must be one of {VALID_FD_TYPES}")
    if p['sbp_family'] not in VALID_SBP_FAMILIES:
        errors.append(
            f"sbp_family='{p['sbp_family']}' must be one of {VALID_SBP_FAMILIES}")
    if p.get('_fd_order_mismatch', False):
        errors.append(f"fd_order={p['fd_order']} must match order={p['order']}")
    implemented_fd_orders = FD.implemented_orders(p['fd_type'])
    planned_fd_orders = FD.planned_orders(p['fd_type'])
    if int(p['fd_order']) not in implemented_fd_orders and int(p['fd_order']) in planned_fd_orders:
        errors.append(
            f"fd_order={p['fd_order']} for fd_type='{p['fd_type']}' is planned "
            f"but not implemented yet (implemented: {implemented_fd_orders})"
            f"{_fd_status_note(p)}")
    elif int(p['fd_order']) not in implemented_fd_orders:
        errors.append(
            f"fd_order={p['fd_order']} is not valid for fd_type='{p['fd_type']}' "
            f"(implemented: {implemented_fd_orders}, planned: {planned_fd_orders})")

    min_grid = FD.minimum_grid_size(p['fd_type'], p['fd_order'], p['sbp_family'])
    if min_grid is not None:
        if p['nx_left'] < min_grid:
            errors.append(
                f"nx_left={p['nx_left']} is too small for fd_type='{p['fd_type']}', "
                f"fd_order={p['fd_order']} (minimum {min_grid})")
        if p['nx_right'] < min_grid:
            errors.append(
                f"nx_right={p['nx_right']} is too small for fd_type='{p['fd_type']}', "
                f"fd_order={p['fd_order']} (minimum {min_grid})")
        if p['ny_left'] < min_grid:
            errors.append(
                f"ny_left={p['ny_left']} is too small for fd_type='{p['fd_type']}', "
                f"fd_order={p['fd_order']} (minimum {min_grid})")
        if p['ny_right'] < min_grid:
            errors.append(
                f"ny_right={p['ny_right']} is too small for fd_type='{p['fd_type']}', "
                f"fd_order={p['fd_order']} (minimum {min_grid})")

    if p.get('asymmetric_y', False):
        from kernels.sbp_projection import validate_ncf_params
        ncf_err = validate_ncf_params(int(p['ny_left']), int(p['ny_right']))
        if ncf_err is not None:
            errors.append(ncf_err)
        if p.get('absorbing_method', 'sat') == 'pml':
            errors.append("nonconforming y grids (ny_left != ny_right) currently require absorbing_method=sat")
        if p.get('response', 'elastic') not in ('elastic',):
            errors.append("nonconforming y grids currently require response=elastic")
        if str(p.get('output_mode', 'domain')) in ('subdomain', 'subdomain_and_stations'):
            errors.append(
                "nonconforming y grids (ny_left != ny_right) do not support subdomain output")

    if not (0 < float(p['cfl']) <= 1.0):
        errors.append(f"cfl={p['cfl']} must be in (0, 1]")
    if float(p['tend']) <= 0:
        errors.append(f"tend={p['tend']} must be positive")
    if int(p['pml_width']) < 0:
        errors.append(f"pml_width={p['pml_width']} must be non-negative")
    if int(p['pml_profile_order']) < 1:
        errors.append(f"pml_profile_order={p['pml_profile_order']} must be >= 1")
    if not (0.0 < float(p['pml_reflection_target']) < 1.0):
        errors.append(
            f"pml_reflection_target={p['pml_reflection_target']} must be in (0, 1)")
    if p['pml_max_damping'] != 'auto' and float(p['pml_max_damping']) <= 0.0:
        errors.append(f"pml_max_damping={p['pml_max_damping']} must be positive or auto")
    if p['absorbing_method'] == 'pml':
        width = int(p['pml_width'])
        if min_grid is not None:
            if width < min_grid:
                errors.append(
                    f"pml_width={width} is too small for fd_type='{p['fd_type']}', "
                    f"fd_order={p['fd_order']} (minimum {min_grid})")
            if p['pml_x_left'] and width > p['nx_left'] - min_grid:
                errors.append(
                    f"pml_width={width} leaves too few x-left points for "
                    f"fd_type='{p['fd_type']}', fd_order={p['fd_order']}")
            if p['pml_x_right'] and width > p['nx_right'] - min_grid:
                errors.append(
                    f"pml_width={width} leaves too few x-right points for "
                    f"fd_type='{p['fd_type']}', fd_order={p['fd_order']}")
            y_layers = int(p['pml_y_surface']) + int(p['pml_y_depth'])
            if y_layers * width > p['ny'] - min_grid:
                errors.append(
                    f"pml_width={width} leaves too few y points for "
                    f"fd_type='{p['fd_type']}', fd_order={p['fd_order']}")
    if float(p['nucleation_half_width']) < 0:
        errors.append(
            f"nucleation_half_width={p['nucleation_half_width']} must be non-negative")
    if float(p['sw_nucleation_stress']) < 0:
        errors.append(
            f"sw_nucleation_stress={p['sw_nucleation_stress']} must be non-negative")
    if float(p['rs_nucleation_radius']) <= 0:
        errors.append(
            f"rs_nucleation_radius={p['rs_nucleation_radius']} must be positive")
    if float(p['rs_nucleation_stress']) < 0:
        errors.append(
            f"rs_nucleation_stress={p['rs_nucleation_stress']} must be non-negative")
    if float(p['rs_nucleation_rise_time']) <= 0:
        errors.append(
            f"rs_nucleation_rise_time={p['rs_nucleation_rise_time']} must be positive")

    if p['fric_law'] == 'SW':
        if float(p['alp_d']) >= float(p['alp_s']):
            errors.append(f"SW requires alp_d ({p['alp_d']}) < alp_s ({p['alp_s']})")
        if float(p['D_c']) <= 0:
            errors.append(f"D_c={p['D_c']} must be positive")
        if float(p['sw_cohesion']) < 0:
            errors.append("sw_cohesion must be nonnegative")
        if float(p['sigma_n']) <= 0:
            errors.append(f"sigma_n={p['sigma_n']} must be positive")

    if p['fric_law'] == 'RS':
        if float(p['a']) >= float(p['b']):
            errors.append(f"RS velocity-weakening requires b ({p['b']}) > a ({p['a']})")
        if float(p['V0']) <= 0:
            errors.append(f"V0={p['V0']} must be positive")
        if float(p['L0']) <= 0:
            errors.append(f"L0={p['L0']} must be positive")

    if errors:
        print("PARAMETER ERRORS:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)


def _validate_boundary_alias(boundary_key, legacy_keys, p, errors):
    coeff = _boundary_coeff(p[boundary_key])
    if coeff is None:
        return
    for legacy_key in legacy_keys:
        if not np.isclose(float(p[legacy_key]), coeff, atol=0.0, rtol=0.0):
            errors.append(
                f"{legacy_key}={p[legacy_key]} must agree with "
                f"{boundary_key}='{p[boundary_key]}' ({coeff})")


def _validate_geometry(p, errors):
    errors.extend(p.get('_geometry_mismatch', ()))
    for key in ('x_left_length', 'x_right_length', 'y_length', 'Lx', 'Ly'):
        if float(p[key]) <= 0.0:
            errors.append(f"{key}={p[key]} must be positive")
    for key in ('nx_left', 'nx_right', 'nx', 'ny', 'ny_left', 'ny_right'):
        if int(p[key]) < 2:
            errors.append(f"{key}={p[key]} must be >= 2")
    for key in (
            'x_left_resolution', 'x_right_resolution', 'y_resolution',
            'y_left_resolution', 'y_right_resolution'):
        if float(p[key]) <= 0.0:
            errors.append(f"{key}={p[key]} must be positive")

    if int(p['nx']) != int(p['nx_left']):
        errors.append(f"nx={p['nx']} must agree with nx_left={p['nx_left']} as the legacy left-grid alias")
    if not np.isclose(float(p['Lx']), float(p['x_left_length']), atol=1.0e-12, rtol=1.0e-12):
        errors.append(f"Lx={p['Lx']} must agree with x_left_length={p['x_left_length']}")
    if not np.isclose(float(p['Ly']), float(p['y_length']), atol=1.0e-12, rtol=1.0e-12):
        errors.append(f"Ly={p['Ly']} must agree with y_length={p['y_length']}")

    if int(p['nx_left']) > 1:
        expected = float(p['x_left_length']) / (int(p['nx_left']) - 1)
        if not np.isclose(float(p['x_left_resolution']), expected, atol=1.0e-9, rtol=1.0e-9):
            errors.append(
                f"x_left_resolution={p['x_left_resolution']} must equal "
                f"x_left_length/(nx_left-1)={expected}")
    if int(p['nx_right']) > 1:
        expected = float(p['x_right_length']) / (int(p['nx_right']) - 1)
        if not np.isclose(float(p['x_right_resolution']), expected, atol=1.0e-9, rtol=1.0e-9):
            errors.append(
                f"x_right_resolution={p['x_right_resolution']} must equal "
                f"x_right_length/(nx_right-1)={expected}")
    if int(p['ny']) > 1:
        expected = float(p['y_length']) / (int(p['ny']) - 1)
        if not np.isclose(float(p['y_resolution']), expected, atol=1.0e-9, rtol=1.0e-9):
            errors.append(
                f"y_resolution={p['y_resolution']} must equal y_length/(ny-1)={expected}")


def make_run_id(p):
    """Build a stable run id from physical/input parameters."""
    skip = {
        'dx', 'dy', 'dt', 'nt', 'nf', 'mu', 'Lambda', 'twomulam',
        '_fd_order_mismatch', '_geometry_mismatch', 'fd_type_code', 'sbp_family_code',
        '_user_keys',
        'asymmetric_x', 'asymmetric_y',
        'dy_left', 'dy_right',
        'y_left_length', 'y_right_length',
        'y_left_resolution', 'y_right_resolution',
        'ny_left', 'ny_right',
        'output_prefix', 'iplot', 'num_threads',
        'output_format', 'output_compression', 'output_streaming', 'output_timing',
        'output_mode', 'output_xlim', 'output_ylim', 'station_file', 'station_stride',
        'station_interpolation', 'station_include_fault',
        'scec_export', 'scec_problem', 'scec_author', 'scec_output_dir',
        'scec_time_stride', 'scec_validate',
        'compute_backend', 'gpu_device', 'gpu_block_x', 'gpu_block_y',
        'gpu_fault_threads', 'gpu_memory_fraction', 'gpu_output_buffers',
        'gpu_diagnostics_stride', 'requested_backend',
        'gpu_available', 'gpu_name', 'gpu_uuid', 'gpu_compute_capability',
        'gpu_driver_version', 'numba_cuda_version', 'device_memory_total',
        'device_memory_free_at_start', 'device_memory_estimate',
    }
    core = {k: v for k, v in sorted(p.items()) if k not in skip}
    blob = json.dumps(core, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def _optional_file_hash(path):
    if not path or str(path).lower() == 'none' or not os.path.isfile(path):
        return 'none'
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()[:16]
