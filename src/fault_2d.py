"""Fault state and friction parameter initialization."""

import csv
import os

import numpy as np


def _project_global_to_fault(p, mode, fault_nx, fault_ny):
    """Project uniform global stress scalars onto fault-local (sigma_n, Tau_0).

    Returns (sigma_n_arr, Tau_0_arr) as 1-D arrays over fault points.
    sigma_n_arr is negative (stored as compression-negative convention).
    """
    nx = np.asarray(fault_nx, dtype=np.float64)
    ny = np.asarray(fault_ny, dtype=np.float64)
    if mode == 'III':
        sxz0 = float(p.get('sxz0', 0.0))
        syz0 = float(p.get('syz0', 0.0))
        sigma_n_arr = np.zeros(nx.shape, dtype=np.float64)
        tau_0_arr = sxz0 * nx + syz0 * ny
    else:
        sxx0 = float(p.get('sxx0', 0.0))
        syy0 = float(p.get('syy0', 0.0))
        sxy0 = float(p.get('sxy0', 0.0))
        # Cauchy normal traction (negative = compression) stored directly
        sigma_n_arr = sxx0 * nx ** 2 + 2.0 * sxy0 * nx * ny + syy0 * ny ** 2
        tau_0_arr = (syy0 - sxx0) * nx * ny + sxy0 * (nx ** 2 - ny ** 2)
    return sigma_n_arr, tau_0_arr


def init_fault_state(p, Y_fault, fault_coordinate=None, fault_nx=None, fault_ny=None):
    """
    Initialize slip, psi, friction parameter arrays, and initial fault diagnostics.

    `slip` and `psi` are flat arrays for direct Numba compatibility.
    """
    # p['ny'] is already set to max(ny_left, ny_right) for NCF grids in config_2d
    ny = int(p['ny'])
    fric_law = p['fric_law']
    mode = str(p.get('mode', 'II')).upper()
    stress_frame = p.get('initial_stress_frame', 'fault_local')
    alpha = 1e30

    slip = np.zeros(ny, dtype=np.float64)
    psi = np.zeros(ny, dtype=np.float64)

    if fric_law == 'SW':
        if p.get('simulation_type', 'DynamicRupture').upper() in ('DYNAMICRUPTURE', 'BOTH'):
            Tau_0 = (
                np.ones((ny, 1))
                * (float(p['Tau_0_SW']) + float(p['sw_nucleation_stress']) * Y_fault)
            )
        else:
            Tau_0 = np.ones((ny, 1)) * float(p['Tau_0_SW'])
        alp_s = np.full((ny, 1), float(p['alp_s']))
        alp_d = np.full((ny, 1), float(p['alp_d']))
        D_c = np.full((ny, 1), float(p['D_c']))
        sigma_n = -np.full((ny, 1), float(p['sigma_n']))
        if stress_frame == 'global' and fault_nx is not None:
            sn_arr, t0_arr = _project_global_to_fault(p, mode, fault_nx, fault_ny)
            sigma_n = sn_arr[:, np.newaxis]
            nucleation = (
                float(p.get('sw_nucleation_stress', 0.0)) * np.ravel(Y_fault)
                if p.get('simulation_type', 'DynamicRupture').upper()
                in ('DYNAMICRUPTURE', 'BOTH') else 0.0
            )
            Tau_0 = (t0_arr + nucleation)[:, np.newaxis]
        L0 = np.ones((ny, 1))
        f0 = np.ones((ny, 1))
        a = np.ones((ny, 1))
        b = np.ones((ny, 1))
        V0 = np.ones((ny, 1))
    else:
        sigma_n = -np.full((ny, 1), float(p['sigma_n_RS']))
        Tau_0 = np.full((ny, 1), float(p['Tau_0_RS']))
        if stress_frame == 'global' and fault_nx is not None:
            sn_arr, t0_arr = _project_global_to_fault(p, mode, fault_nx, fault_ny)
            sigma_n = sn_arr[:, np.newaxis]
            Tau_0 = t0_arr[:, np.newaxis]
        L0 = np.full((ny, 1), float(p['L0']))
        f0 = np.full((ny, 1), float(p['f0']))
        a = np.full((ny, 1), float(p['a']))
        b = np.full((ny, 1), float(p['b']))
        V0 = np.full((ny, 1), float(p['V0']))
        Vin = np.full((ny, 1), float(p['Vin']))
        sigma_n_comp = -sigma_n
        theta = (L0 / V0 * np.exp(
            (a * np.log(2.0 * np.sinh(Tau_0 / (a * sigma_n_comp)))
             - f0 - a * np.log(Vin / V0)) / b))
        psi[:] = (f0[:, 0] + b[:, 0] * np.log(V0[:, 0] / L0[:, 0] * theta[:, 0]))
        alp_s = np.ones((ny, 1))
        alp_d = np.ones((ny, 1))
        D_c = np.ones((ny, 1))

    friction_parameters = np.zeros((13, ny), dtype=np.float64)
    friction_parameters[0, :] = alpha
    friction_parameters[1, :] = alpha
    friction_parameters[2, :] = Tau_0[:, 0]
    friction_parameters[3, :] = L0[:, 0]
    friction_parameters[4, :] = f0[:, 0]
    friction_parameters[5, :] = a[:, 0]
    friction_parameters[6, :] = b[:, 0]
    friction_parameters[7, :] = V0[:, 0]
    friction_parameters[8, :] = sigma_n[:, 0]
    friction_parameters[9, :] = alp_s[:, 0]
    friction_parameters[10, :] = alp_d[:, 0]
    friction_parameters[11, :] = D_c[:, 0]
    friction_parameters[12, :] = (
        float(p.get('sw_cohesion', 0.0)) if fric_law == 'SW' else 0.0)
    if p.get('fault_parameter_file', 'none').lower() not in ('', 'none'):
        if fault_coordinate is None:
            raise ValueError(
                "fault_parameter_file requires physical fault coordinates")
        _apply_fault_parameter_file(
            friction_parameters, np.asarray(fault_coordinate, dtype=np.float64),
            p['fault_parameter_file'], float(p['fault_parameter_tolerance']),
            fric_law, stress_frame=stress_frame, mode=mode,
            fault_nx=fault_nx, fault_ny=fault_ny)
        if fric_law == 'RS':
            sigma = -friction_parameters[8, :]
            a_values = friction_parameters[5, :]
            b_values = friction_parameters[6, :]
            f0_values = friction_parameters[4, :]
            v0_values = friction_parameters[7, :]
            l0_values = friction_parameters[3, :]
            vin = float(p['Vin'])
            theta = (
                l0_values / v0_values
                * np.exp(
                    (
                        a_values * np.log(
                            2.0 * np.sinh(
                                friction_parameters[2, :] / (a_values * sigma)))
                        - f0_values
                        - a_values * np.log(vin / v0_values)
                    ) / b_values
                )
            )
            psi[:] = (
                f0_values + b_values * np.log(v0_values / l0_values * theta))
    if fric_law == 'RS' and p.get('rs_state_law') == 'slip_strong_weakening':
        friction_parameters[9, :] = float(p['rs_fully_weakened_friction'])

    fault_output0 = np.zeros((ny, 6), dtype=np.float64)
    fault_output0[:, 2] = friction_parameters[8, :]
    fault_output0[:, 3] = friction_parameters[2, :]
    fault_output0[:, 4] = slip
    fault_output0[:, 5] = psi

    return slip, psi, friction_parameters, fault_output0


def _apply_fault_parameter_file(
        parameters, coordinates, path, tolerance, fric_law,
        stress_frame='fault_local', mode='II', fault_nx=None, fault_ny=None):
    """Apply exact grid-aligned fault parameters from a CSV file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"fault_parameter_file not found: {path}")
    with open(path, newline='') as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if 'coordinate' not in fields:
            raise ValueError("fault_parameter_file requires a coordinate column")
        rows = list(reader)
    if len(rows) != coordinates.size:
        raise ValueError(
            f"fault_parameter_file has {len(rows)} rows; expected {coordinates.size}")

    file_coordinates = np.asarray(
        [float(row['coordinate']) for row in rows], dtype=np.float64)
    if not np.allclose(
            file_coordinates, coordinates, atol=tolerance, rtol=0.0):
        maximum = float(np.max(np.abs(file_coordinates - coordinates)))
        raise ValueError(
            f"fault_parameter_file coordinates do not match the fault grid "
            f"(maximum error {maximum:.6g})")

    columns = {
        'Tau_0': 2,
        'sigma_n': 8,
        'alp_s': 9,
        'alp_d': 10,
        'D_c': 11,
        'cohesion': 12,
        'L0': 3,
        'f0': 4,
        'a': 5,
        'b': 6,
        'V0': 7,
    }

    if stress_frame == 'global':
        _apply_global_stress_columns(
            parameters, rows, fields, fric_law, mode, fault_nx, fault_ny)
    else:
        allowed = (
            ('Tau_0', 'sigma_n', 'alp_s', 'alp_d', 'D_c', 'cohesion')
            if fric_law == 'SW'
            else ('Tau_0', 'sigma_n', 'L0', 'f0', 'a', 'b', 'V0')
        )
        for name in allowed:
            if name not in fields:
                continue
            values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"fault_parameter_file column {name} must be finite")
            parameters[columns[name], :] = -values if name == 'sigma_n' else values

    if np.any(parameters[8, :] > 0.0):
        raise ValueError(
            "fault_parameter_file sigma_n values must be nonnegative compression")
    if fric_law == 'SW':
        if np.any(parameters[10, :] >= parameters[9, :]):
            raise ValueError("fault_parameter_file requires alp_d < alp_s")
        if np.any(parameters[11, :] <= 0.0):
            raise ValueError("fault_parameter_file D_c values must be positive")
        if np.any(parameters[12, :] < 0.0):
            raise ValueError("fault_parameter_file cohesion values must be nonnegative")


def _apply_global_stress_columns(parameters, rows, fields, fric_law, mode, fault_nx, fault_ny):
    """Project per-point global stress columns onto fault-local sigma_n and Tau_0."""
    if fault_nx is None or fault_ny is None:
        raise ValueError(
            "fault_parameter_file with initial_stress_frame=global requires fault normal arrays")
    nx = np.asarray(fault_nx, dtype=np.float64)
    ny = np.asarray(fault_ny, dtype=np.float64)

    if mode == 'III':
        global_cols = ('sxz', 'syz')
        has_any = any(c in fields for c in global_cols)
        if not has_any:
            return
        sxz = np.asarray([float(row.get('sxz', 0.0)) for row in rows], dtype=np.float64)
        syz = np.asarray([float(row.get('syz', 0.0)) for row in rows], dtype=np.float64)
        if not (np.isfinite(sxz).all() and np.isfinite(syz).all()):
            raise ValueError("fault_parameter_file global stress columns must be finite")
        parameters[2, :] = sxz * nx + syz * ny
    else:
        global_cols = ('sxx', 'syy', 'sxy')
        has_any = any(c in fields for c in global_cols)
        if not has_any:
            return
        sxx = np.asarray([float(row.get('sxx', 0.0)) for row in rows], dtype=np.float64)
        syy = np.asarray([float(row.get('syy', 0.0)) for row in rows], dtype=np.float64)
        sxy = np.asarray([float(row.get('sxy', 0.0)) for row in rows], dtype=np.float64)
        if not (np.isfinite(sxx).all() and np.isfinite(syy).all() and np.isfinite(sxy).all()):
            raise ValueError("fault_parameter_file global stress columns must be finite")
        sigma_n_comp = sxx * nx ** 2 + 2.0 * sxy * nx * ny + syy * ny ** 2
        parameters[8, :] = sigma_n_comp
        parameters[2, :] = (syy - sxx) * nx * ny + sxy * (nx ** 2 - ny ** 2)
