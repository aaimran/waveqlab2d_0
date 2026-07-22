"""PyTorch MPS backend for Apple silicon."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SUPPORTED_SLICE = {
    "precision": "float32",
}


def unsupported_features(p):
    issues = []
    for key, expected in SUPPORTED_SLICE.items():
        if p.get(key) != expected:
            issues.append(f"{key}={p.get(key)!r} (requires {expected!r})")
    if p.get("geometry") not in ("cartesian", "curvilinear"):
        issues.append("geometry must be cartesian or curvilinear")
    if p.get("fault_thermal_model") not in (
            "none", "thermal_pressurization"):
        issues.append(
            "fault_thermal_model must be none or thermal_pressurization")
    valid_orders = {
        "central": (2, 4, 6),
        "upwind": (4, 5, 6, 7),
        "upwind_drp": (4, 5, 6, 7),
    }
    if p.get("fd_type") not in valid_orders:
        issues.append("fd_type must be central, upwind, or upwind_drp")
    elif int(p.get("fd_order", -1)) not in valid_orders[p["fd_type"]]:
        issues.append(
            f"fd_order is invalid for fd_type={p.get('fd_type')}")
    if p.get("mode") not in ("II", "III"):
        issues.append("mode must be II or III")
    if p.get("response") != "elastic" and p.get("mode") not in ("II", "III"):
        issues.append(f"Q attenuation requires mode='II' or mode='III', got {p.get('mode')!r}")
    if p.get("absorbing_method") not in ("sat", "pml"):
        issues.append("absorbing_method must be sat or pml")
    if p.get("interface") not in ("none", "locked", "dynamic_rupture"):
        issues.append("interface must be none, locked, or dynamic_rupture")
    if str(p.get("source_type", "Gaussian")).strip().lower() not in (
            "gaussian", "cosinedoublecoupled"):
        issues.append(
            "source_type must be Gaussian or CosineDoubleCoupled")
    valid_output_modes = (
        "domain", "stations", "domain_and_stations",
        "subdomain", "subdomain_and_stations")
    if p.get("output_mode") not in valid_output_modes:
        issues.append(f"output_mode must be one of {valid_output_modes}")
    if (
            p.get("output_mode") in (
                "stations", "domain_and_stations", "subdomain_and_stations")
            and p.get("station_interpolation") not in ("nearest", "bilinear")):
        issues.append("station_interpolation must be nearest or bilinear")
    return issues


def require_supported(p):
    issues = unsupported_features(p)
    if issues:
        raise NotImplementedError(
            "MPS backend does not support this configuration:\n- "
            + "\n- ".join(issues))


def _derivative_x(out, state, spacing, closure, interior):
    rows, width = closure.shape
    radius = (interior.shape[0] - 1) // 2
    for row in range(rows):
        out[row].copy_(
            sum(closure[row, k] * state[k] for k in range(width)) / spacing)
        out[-1 - row].copy_(
            -sum(closure[row, k] * state[-1 - k] for k in range(width))
            / spacing)
    for k in range(2 * radius + 1):
        target = out[rows:-rows]
        source = state[
            rows + k - radius:state.shape[0] - rows + k - radius]
        if k == 0:
            target.copy_(interior[k] * source / spacing)
        else:
            target.add_(interior[k] * source / spacing)


def _derivative_y(out, state, spacing, closure, interior):
    rows, width = closure.shape
    radius = (interior.shape[0] - 1) // 2
    for row in range(rows):
        out[:, row].copy_(
            sum(closure[row, k] * state[:, k] for k in range(width))
            / spacing)
        out[:, -1 - row].copy_(
            -sum(closure[row, k] * state[:, -1 - k] for k in range(width))
            / spacing)
    for k in range(2 * radius + 1):
        target = out[:, rows:-rows]
        source = state[
            :, rows + k - radius:state.shape[1] - rows + k - radius]
        if k == 0:
            target.copy_(interior[k] * source / spacing)
        else:
            target.add_(interior[k] * source / spacing)


def _derivative_paired_x(out, state, spacing, operator):
    (left_starts, left_widths, left_coeffs,
     right_starts, right_widths, right_coeffs,
     lower, central, upper) = operator
    left_rows = len(left_starts)
    right_rows = len(right_starts)
    for row in range(left_rows):
        start = left_starts[row]
        width = left_widths[row]
        out[row].copy_(
            sum(left_coeffs[row, q] * state[start + q] for q in range(width))
            / spacing)
    for row in range(right_rows):
        start = right_starts[row]
        width = right_widths[row]
        out[-1 - row].copy_(
            sum(
                right_coeffs[row, q] * state[-1 - start - q]
                for q in range(width))
            / spacing)
    target = out[left_rows:state.shape[0] - right_rows]
    target.copy_(central * state[left_rows:state.shape[0] - right_rows] / spacing)
    for q in range(lower.shape[0]):
        target.add_(
            lower[q] * state[
                left_rows - q - 1:state.shape[0] - right_rows - q - 1]
            / spacing)
    for q in range(upper.shape[0]):
        target.add_(
            upper[q] * state[
                left_rows + q + 1:state.shape[0] - right_rows + q + 1]
            / spacing)


def _derivative_paired_y(out, state, spacing, operator):
    (left_starts, left_widths, left_coeffs,
     right_starts, right_widths, right_coeffs,
     lower, central, upper) = operator
    left_rows = len(left_starts)
    right_rows = len(right_starts)
    for row in range(left_rows):
        start = left_starts[row]
        width = left_widths[row]
        out[:, row].copy_(
            sum(
                left_coeffs[row, q] * state[:, start + q]
                for q in range(width))
            / spacing)
    for row in range(right_rows):
        start = right_starts[row]
        width = right_widths[row]
        out[:, -1 - row].copy_(
            sum(
                right_coeffs[row, q] * state[:, -1 - start - q]
                for q in range(width))
            / spacing)
    target = out[:, left_rows:state.shape[1] - right_rows]
    target.copy_(
        central * state[:, left_rows:state.shape[1] - right_rows] / spacing)
    for q in range(lower.shape[0]):
        target.add_(
            lower[q] * state[
                :, left_rows - q - 1:state.shape[1] - right_rows - q - 1]
            / spacing)
    for q in range(upper.shape[0]):
        target.add_(
            upper[q] * state[
                :, left_rows + q + 1:state.shape[1] - right_rows + q + 1]
            / spacing)


def _assemble(rate, dx_state, dy_state, rho, twomulam, mu):
    if rate.shape[2] == 3:
        rate[..., 0].copy_((dx_state[..., 1] + dy_state[..., 2]) / rho)
        rate[..., 1].copy_(mu * dx_state[..., 0])
        rate[..., 2].copy_(mu * dy_state[..., 0])
        return
    lam = twomulam - 2.0 * mu
    rate[..., 0].copy_((dx_state[..., 2] + dy_state[..., 4]) / rho)
    rate[..., 1].copy_((dx_state[..., 4] + dy_state[..., 3]) / rho)
    rate[..., 2].copy_(twomulam * dx_state[..., 0] + lam * dy_state[..., 1])
    rate[..., 3].copy_(twomulam * dy_state[..., 1] + lam * dx_state[..., 0])
    rate[..., 4].copy_(mu * (dy_state[..., 0] + dx_state[..., 1]))


def _assemble_paired(rate, dpx, dmx, dpy, dmy, rho, twomulam, mu):
    lam = twomulam - 2.0 * mu
    cp = (twomulam / rho) ** 0.5
    cs = (mu / rho) ** 0.5
    lam_over_zp = lam / (rho * cp)
    cx, cy = 0.5 * (dpx + dmx), 0.5 * (dpy + dmy)
    qx, qy = 0.5 * (dpx - dmx), 0.5 * (dpy - dmy)
    if rate.shape[2] == 3:
        rate[..., 0].copy_(
            (cx[..., 1] + cy[..., 2]) / rho
            + cs * (qx[..., 0] + qy[..., 0]))
        rate[..., 1].copy_(mu * cx[..., 0] + cs * qx[..., 1])
        rate[..., 2].copy_(mu * cy[..., 0] + cs * qy[..., 2])
        return
    rate[..., 0].copy_(
        (cx[..., 2] + cy[..., 4]) / rho
        + cp * qx[..., 0] + cs * qy[..., 0])
    rate[..., 1].copy_(
        (cx[..., 4] + cy[..., 3]) / rho
        + cs * qx[..., 1] + cp * qy[..., 1])
    rate[..., 2].copy_(
        twomulam * cx[..., 0] + lam * cy[..., 1]
        + cp * qx[..., 2] + lam_over_zp * qy[..., 3])
    rate[..., 3].copy_(
        twomulam * cy[..., 1] + lam * cx[..., 0]
        + lam_over_zp * qx[..., 2] + cp * qy[..., 3])
    rate[..., 4].copy_(
        mu * (cy[..., 0] + cx[..., 1])
        + cs * qx[..., 4] + cs * qy[..., 4])


def _boundary_x_left(rate, state, rho, twomulam, mu, hx, reflection):
    cp = (twomulam / rho) ** 0.5
    cs = (mu / rho) ** 0.5
    zp, zs = rho * cp, rho * cs
    lam = twomulam - 2.0 * mu
    if state.shape[2] == 3:
        zs = rho * cs
        vz, sxz = state[0, :, 0], state[0, :, 1]
        sat = 0.5 * (zs * vz - sxz) - reflection * 0.5 * (zs * vz + sxz)
        rate[0, :, 0].add_(-sat / (hx * rho))
        rate[0, :, 1].add_(mu * sat / (hx * zs))
        return
    vx, vy = state[0, :, 0], state[0, :, 1]
    sxx, sxy = state[0, :, 2], state[0, :, 4]
    sat_x = 0.5 * (zp * vx - sxx) - reflection * 0.5 * (zp * vx + sxx)
    sat_y = 0.5 * (zs * vy - sxy) - reflection * 0.5 * (zs * vy + sxy)
    rate[0, :, 0].add_(-sat_x / (hx * rho))
    rate[0, :, 1].add_(-sat_y / (hx * rho))
    rate[0, :, 2].add_(twomulam * sat_x / (hx * zp))
    rate[0, :, 3].add_(lam * sat_x / (hx * zp))
    rate[0, :, 4].add_(mu * sat_y / (hx * zs))


def _boundary_x_right(rate, state, rho, twomulam, mu, hx, reflection):
    cp = (twomulam / rho) ** 0.5
    cs = (mu / rho) ** 0.5
    zp, zs = rho * cp, rho * cs
    lam = twomulam - 2.0 * mu
    if state.shape[2] == 3:
        zs = rho * cs
        vz, sxz = state[-1, :, 0], state[-1, :, 1]
        sat = 0.5 * (zs * vz + sxz) - reflection * 0.5 * (zs * vz - sxz)
        rate[-1, :, 0].add_(-sat / (hx * rho))
        rate[-1, :, 1].add_(-mu * sat / (hx * zs))
        return
    vx, vy = state[-1, :, 0], state[-1, :, 1]
    sxx, sxy = state[-1, :, 2], state[-1, :, 4]
    sat_x = 0.5 * (zp * vx + sxx) - reflection * 0.5 * (zp * vx - sxx)
    sat_y = 0.5 * (zs * vy + sxy) - reflection * 0.5 * (zs * vy - sxy)
    rate[-1, :, 0].add_(-sat_x / (hx * rho))
    rate[-1, :, 1].add_(-sat_y / (hx * rho))
    rate[-1, :, 2].add_(-twomulam * sat_x / (hx * zp))
    rate[-1, :, 3].add_(-lam * sat_x / (hx * zp))
    rate[-1, :, 4].add_(-mu * sat_y / (hx * zs))


def _boundary_y(rate, state, rho, twomulam, mu, hy, reflection, upper):
    cp = (twomulam / rho) ** 0.5
    cs = (mu / rho) ** 0.5
    zp, zs = rho * cp, rho * cs
    lam = twomulam - 2.0 * mu
    j = -1 if upper else 0
    sign = 1.0 if upper else -1.0
    if state.shape[2] == 3:
        vz, syz = state[:, j, 0], state[:, j, 2]
        sat = 0.5 * (zs * vz + sign * syz) - reflection * 0.5 * (
            zs * vz - sign * syz)
        rate[:, j, 0].add_(-sat / (hy * rho))
        rate[:, j, 2].add_(-sign * mu * sat / (hy * zs))
        return
    vx, vy = state[:, j, 0], state[:, j, 1]
    syy, sxy = state[:, j, 3], state[:, j, 4]
    sat_x = (
        0.5 * (zs * vx + sign * sxy)
        - reflection * 0.5 * (zs * vx - sign * sxy))
    sat_y = (
        0.5 * (zp * vy + sign * syy)
        - reflection * 0.5 * (zp * vy - sign * syy))
    rate[:, j, 0].add_(-sat_x / (hy * rho))
    rate[:, j, 1].add_(-sat_y / (hy * rho))
    rate[:, j, 2].add_(-sign * lam * sat_y / (hy * zp))
    rate[:, j, 3].add_(-sign * twomulam * sat_y / (hy * zp))
    rate[:, j, 4].add_(-sign * mu * sat_x / (hy * zs))


def _locked_interface(
        rate_l, rate_r, state_l, state_r, friction, fault_output,
        rho, twomulam, mu, hx_l, hx_r):
    cp = (twomulam / rho) ** 0.5
    cs = (mu / rho) ** 0.5
    zp, zs = rho * cp, rho * cs
    lam = twomulam - 2.0 * mu
    if state_l.shape[2] == 3:
        vz_l, vz_r = state_l[-1, :, 0], state_r[0, :, 0]
        tz_l, tz_r = state_l[-1, :, 1], state_r[0, :, 1]
        q, p = zs * vz_l - tz_l, zs * vz_r + tz_r
        traction = 0.5 * (p - q)
        vz_m, vz_p = (p - traction) / zs, (q + traction) / zs
        ds_l = 0.5 * (zs * vz_l + tz_l) - 0.5 * (zs * vz_m + traction)
        ds_r = 0.5 * (zs * vz_r - tz_r) - 0.5 * (zs * vz_p - traction)
        rate_l[-1, :, 0].add_(-ds_l / (hx_l * rho))
        rate_l[-1, :, 1].add_(-mu * ds_l / (hx_l * zs))
        rate_r[0, :, 0].add_(-ds_r / (hx_r * rho))
        rate_r[0, :, 1].add_(mu * ds_r / (hx_r * zs))
        fault_output[:, 0].zero_()
        fault_output[:, 1].copy_(abs(vz_p - vz_m))
        fault_output[:, 2].copy_(friction[8])
        fault_output[:, 3].copy_(traction + friction[2])
        return
    vx_l, vy_l = state_l[-1, :, 0], state_l[-1, :, 1]
    vx_r, vy_r = state_r[0, :, 0], state_r[0, :, 1]
    tx_l, ty_l = state_l[-1, :, 2], state_l[-1, :, 4]
    tx_r, ty_r = state_r[0, :, 2], state_r[0, :, 4]
    q_mx, p_px = zp * vx_l - tx_l, zp * vx_r + tx_r
    tx_hat = 0.5 * (p_px - q_mx)
    vx_m, vx_p = (p_px - tx_hat) / zp, (q_mx + tx_hat) / zp
    q_sy, p_py = zs * vy_l - ty_l, zs * vy_r + ty_r
    ty_hat = 0.5 * (p_py - q_sy)
    vy_m, vy_p = (p_py - ty_hat) / zs, (q_sy + ty_hat) / zs

    dp_l = 0.5 * (zp * vx_l + tx_l) - 0.5 * (zp * vx_m + tx_hat)
    ds_l = 0.5 * (zs * vy_l + ty_l) - 0.5 * (zs * vy_m + ty_hat)
    rate_l[-1, :, 0].add_(-dp_l / (hx_l * rho))
    rate_l[-1, :, 1].add_(-ds_l / (hx_l * rho))
    rate_l[-1, :, 2].add_(-twomulam * dp_l / (hx_l * zp))
    rate_l[-1, :, 3].add_(-lam * dp_l / (hx_l * zp))
    rate_l[-1, :, 4].add_(-mu * ds_l / (hx_l * zs))

    dp_r = 0.5 * (zp * vx_r - tx_r) - 0.5 * (zp * vx_p - tx_hat)
    ds_r = 0.5 * (zs * vy_r - ty_r) - 0.5 * (zs * vy_p - ty_hat)
    rate_r[0, :, 0].add_(-dp_r / (hx_r * rho))
    rate_r[0, :, 1].add_(-ds_r / (hx_r * rho))
    rate_r[0, :, 2].add_(twomulam * dp_r / (hx_r * zp))
    rate_r[0, :, 3].add_(lam * dp_r / (hx_r * zp))
    rate_r[0, :, 4].add_(mu * ds_r / (hx_r * zs))
    fault_output[:, 0].copy_(abs(vx_p - vx_m))
    fault_output[:, 1].copy_(abs(vy_p - vy_m))
    fault_output[:, 2].copy_(tx_hat + friction[8])
    fault_output[:, 3].copy_(ty_hat + friction[2])


@dataclass
class MpsElasticPrototype:
    state_l: object
    state_r: object
    stage_l: object
    stage_r: object
    rate_l: object
    rate_r: object
    accumulator_l: object
    accumulator_r: object
    derivative_x_l: object
    derivative_y_l: object
    derivative_x_r: object
    derivative_y_r: object
    derivative_x_minus_l: object
    derivative_y_minus_l: object
    derivative_x_minus_r: object
    derivative_y_minus_r: object
    aux_l: object
    aux_r: object
    aux_stage_l: object
    aux_stage_r: object
    aux_rate_l: object
    aux_rate_r: object
    aux_accumulator_l: object
    aux_accumulator_r: object
    q_l: object
    q_r: object
    q_stage_l: object
    q_stage_r: object
    q_rate_l: object
    q_rate_r: object
    q_accumulator_l: object
    q_accumulator_r: object
    q_id_l: object
    q_id_r: object
    tau_p: object
    weight_p: object
    tau_s: object
    weight_s: object
    q_enabled: bool
    q_storage_code: int
    q_n_mech: int
    slip: object
    psi: object
    slip_stage: object
    psi_stage: object
    slip_rate: object
    psi_rate: object
    slip_accumulator: object
    psi_accumulator: object
    friction_parameters: object
    fault_output: object
    fault_output_k1: object
    fault_y: object
    dynamic_interface: bool
    sigma_x_l: object
    sigma_x_r: object
    sigma_y: object
    pml_enabled: bool
    source_vector: object
    closure: object
    interior: object
    paired_plus: object
    paired_minus: object
    norm_factor: float
    x_l: object
    x_r: object
    y: object
    station_interpolation_code: int
    mapped_geometry: object
    mapped_derivatives: object
    mapped_source_sigma: float
    thermal: object
    thermal_enabled: bool
    shader: object
    pinned_output_l: object
    pinned_output_r: object

    @classmethod
    def allocate(
            cls, state_l, state_r, source_vector, p, pml_state=None,
            q_model=None, fault_state=None, geometry=None,
            thermal_model=None, thermal_state=None):
        require_supported(p)

        import q_2d as Q
        from gpu.central_coefficients import boundary_norm_factor, central_tables
        from gpu.mps.metal import library
        from gpu.paired_coefficients import paired_tables

        # Host-side coefficient tables must be ready before Metal/MPS is
        # initialized. Numba OpenMP kernels can segfault after torch.mps starts
        # (macOS); central_tables is pure NumPy, but keep this order for safety.
        if p["fd_type"] == "central":
            closure, interior, _, _, _ = central_tables(p["fd_order"])
            paired_plus = paired_minus = None
            norm_factor = boundary_norm_factor(p["fd_order"])
        else:
            closure = np.zeros((1, 1))
            interior = np.zeros(1)
            operators, norm_factor = paired_tables(
                p["fd_type"], p["fd_order"])
            paired_plus, paired_minus = operators

        import torch

        device = torch.device("mps")
        dtype = torch.float32
        left = torch.as_tensor(state_l, dtype=dtype, device=device).contiguous()
        right = torch.as_tensor(state_r, dtype=dtype, device=device).contiguous()
        if pml_state is None:
            aux_l = torch.zeros(
                (*state_l.shape[:2], 2 * state_l.shape[2]),
                dtype=dtype, device=device)
            aux_r = torch.zeros(
                (*state_r.shape[:2], 2 * state_r.shape[2]),
                dtype=dtype, device=device)
            sigma_x_l = torch.zeros(state_l.shape[0], dtype=dtype, device=device)
            sigma_x_r = torch.zeros(state_r.shape[0], dtype=dtype, device=device)
            sigma_y = torch.zeros(state_l.shape[1], dtype=dtype, device=device)
            pml_enabled = False
        else:
            aux_l = torch.as_tensor(
                pml_state.aux_l, dtype=dtype, device=device).contiguous()
            aux_r = torch.as_tensor(
                pml_state.aux_r, dtype=dtype, device=device).contiguous()
            sigma_x_l = torch.as_tensor(
                pml_state.sigma_x_l, dtype=dtype, device=device)
            sigma_x_r = torch.as_tensor(
                pml_state.sigma_x_r, dtype=dtype, device=device)
            sigma_y = torch.as_tensor(
                pml_state.sigma_y, dtype=dtype, device=device)
            pml_enabled = bool(pml_state.enabled)

        def empty_like(value):
            return torch.empty_like(value)

        q_enabled = bool(q_model is not None and q_model.enabled)
        if q_enabled:
            q_shape_l = Q.q_memory_shape(p, "left")
            q_shape_r = Q.q_memory_shape(p, "right")
            q_l = torch.zeros(q_shape_l, dtype=dtype, device=device)
            q_r = torch.zeros(q_shape_r, dtype=dtype, device=device)
            ids_l, ids_r = Q.build_coarse_mechanism_ids(p)
            q_id_l = torch.as_tensor(ids_l, dtype=torch.long, device=device)
            q_id_r = torch.as_tensor(ids_r, dtype=torch.long, device=device)
            tau_p = torch.as_tensor(
                q_model.tau_p, dtype=dtype, device=device)
            weight_p = torch.as_tensor(
                q_model.weight_p, dtype=dtype, device=device)
            tau_s = torch.as_tensor(
                q_model.tau_s, dtype=dtype, device=device)
            weight_s = torch.as_tensor(
                q_model.weight_s, dtype=dtype, device=device)
            q_storage_code = int(q_model.storage_code)
            q_n_mech = int(q_model.n_mech)
        else:
            q_l = torch.zeros((1, 1, 1, 3), dtype=dtype, device=device)
            q_r = torch.zeros((1, 1, 1, 3), dtype=dtype, device=device)
            q_id_l = torch.zeros((1, 1), dtype=torch.long, device=device)
            q_id_r = torch.zeros((1, 1), dtype=torch.long, device=device)
            tau_p = torch.ones(1, dtype=dtype, device=device)
            weight_p = torch.zeros(1, dtype=dtype, device=device)
            tau_s = torch.ones(1, dtype=dtype, device=device)
            weight_s = torch.zeros(1, dtype=dtype, device=device)
            q_storage_code = 0
            q_n_mech = 0

        dynamic_interface = p.get("interface") == "dynamic_rupture"
        if fault_state is None:
            host_slip = np.zeros(state_l.shape[1], dtype=np.float32)
            host_psi = np.zeros(state_l.shape[1], dtype=np.float32)
            host_friction = np.zeros(
                (13, state_l.shape[1]), dtype=np.float32)
            host_fault_output = np.zeros(
                (state_l.shape[1], 6), dtype=np.float32)
            host_fault_y = np.arange(
                state_l.shape[1], dtype=np.float32) * float(p["dy"])
        else:
            (host_slip, host_psi, host_friction,
             host_fault_output, host_fault_y) = fault_state
        slip = torch.as_tensor(
            host_slip, dtype=dtype, device=device).contiguous()
        psi = torch.as_tensor(
            host_psi, dtype=dtype, device=device).contiguous()
        friction_parameters = torch.as_tensor(
            host_friction, dtype=dtype, device=device).contiguous()
        fault_output = torch.as_tensor(
            host_fault_output, dtype=dtype, device=device).contiguous()
        fault_y = torch.as_tensor(
            host_fault_y, dtype=dtype, device=device).contiguous()

        def device_operator(operator):
            if operator is None:
                return None
            return (
                tuple(int(value) for value in operator[0]),
                tuple(int(value) for value in operator[1]),
                torch.as_tensor(operator[2], dtype=dtype, device=device),
                tuple(int(value) for value in operator[3]),
                tuple(int(value) for value in operator[4]),
                torch.as_tensor(operator[5], dtype=dtype, device=device),
                torch.as_tensor(operator[6], dtype=dtype, device=device),
                float(operator[7]),
                torch.as_tensor(operator[8], dtype=dtype, device=device),
            )

        mapped_geometry = None
        mapped_derivatives = None
        mapped_source_sigma = 0.0
        if geometry is not None and geometry.kind == "curvilinear":
            names = (
                "X_l", "Y_l", "X_r", "Y_r",
                "J_l", "J_r",
                "x_xi_l", "x_eta_l", "y_xi_l", "y_eta_l",
                "x_xi_r", "x_eta_r", "y_xi_r", "y_eta_r",
                "fault_nx", "fault_ny", "fault_tx", "fault_ty",
            )
            mapped_geometry = {
                name: torch.as_tensor(
                    getattr(geometry, name), dtype=dtype, device=device
                ).contiguous()
                for name in names
            }
            mapped_derivatives = (
                tuple(empty_like(left) for _ in range(4)),
                tuple(empty_like(right) for _ in range(4)),
            )
            distances = []
            for x, y in (
                    (geometry.X_l, geometry.Y_l),
                    (geometry.X_r, geometry.Y_r)):
                distances.extend((
                    np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)).min(),
                    np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).min(),
                ))
            mapped_source_sigma = max(
                2.0 * float(min(distances)), 1.0e-12)

        thermal_enabled = bool(
            thermal_model is not None and thermal_model.enabled)
        if thermal_enabled:
            host_temperature, host_pressure, host_vw, host_total_normal = (
                thermal_state)
            temperature = torch.as_tensor(
                host_temperature, dtype=dtype, device=device).contiguous()
            pressure = torch.as_tensor(
                host_pressure, dtype=dtype, device=device).contiguous()
            thermal = {
                "temperature": temperature,
                "pressure": pressure,
                "temperature_stage": empty_like(temperature),
                "pressure_stage": empty_like(pressure),
                "temperature_rate": empty_like(temperature),
                "pressure_rate": empty_like(pressure),
                "temperature_accumulator": empty_like(temperature),
                "pressure_accumulator": empty_like(pressure),
                "gaussian": torch.as_tensor(
                    thermal_model.gaussian, dtype=dtype, device=device),
                "vw": torch.as_tensor(
                    host_vw, dtype=dtype, device=device),
                "total_normal": torch.as_tensor(
                    host_total_normal, dtype=dtype, device=device),
                "normal_prestress": torch.empty(
                    host_total_normal.shape, dtype=dtype, device=device),
                "alpha_th": float(thermal_model.alpha_th),
                "alpha_hy": float(thermal_model.alpha_hy),
                "pressurization": float(thermal_model.pressurization),
                "dz": float(thermal_model.dz),
                "z": np.asarray(thermal_model.z, dtype=np.float32),
            }
        else:
            thermal = None

        return cls(
            left, right,
            empty_like(left), empty_like(right),
            empty_like(left), empty_like(right),
            empty_like(left), empty_like(right),
            empty_like(left), empty_like(left),
            empty_like(right), empty_like(right),
            empty_like(left), empty_like(left),
            empty_like(right), empty_like(right),
            aux_l, aux_r,
            empty_like(aux_l), empty_like(aux_r),
            empty_like(aux_l), empty_like(aux_r),
            empty_like(aux_l), empty_like(aux_r),
            q_l, q_r,
            empty_like(q_l), empty_like(q_r),
            empty_like(q_l), empty_like(q_r),
            empty_like(q_l), empty_like(q_r),
            q_id_l, q_id_r,
            tau_p, weight_p, tau_s, weight_s,
            q_enabled, q_storage_code, q_n_mech,
            slip, psi,
            empty_like(slip), empty_like(psi),
            empty_like(slip), empty_like(psi),
            empty_like(slip), empty_like(psi),
            friction_parameters, fault_output, empty_like(fault_output),
            fault_y, dynamic_interface,
            sigma_x_l, sigma_x_r, sigma_y, pml_enabled,
            torch.as_tensor(source_vector, dtype=dtype, device=device),
            torch.as_tensor(closure, dtype=dtype, device=device).contiguous(),
            torch.as_tensor(interior, dtype=dtype, device=device).contiguous(),
            device_operator(paired_plus),
            device_operator(paired_minus),
            norm_factor,
            torch.arange(left.shape[0], dtype=dtype, device=device)
            * p["dx_left"] - p["x_left_length"],
            torch.arange(right.shape[0], dtype=dtype, device=device)
            * p["dx_right"],
            torch.arange(left.shape[1], dtype=dtype, device=device) * p["dy"],
            1 if p.get("station_interpolation") == "bilinear" else 0,
            mapped_geometry,
            mapped_derivatives,
            mapped_source_sigma,
            thermal,
            thermal_enabled,
            library(),
            torch.empty_like(left, device='cpu'),
            torch.empty_like(right, device='cpu'),
        )

    def _source(self, rate, x, time, p, moment, spacing):
        if moment == 0.0:
            return
        import torch

        sigma_x, sigma_y = 2.0 * spacing, 2.0 * p["dy"]
        gx = torch.exp(-((x - p["x0"]) ** 2) / (2.0 * sigma_x**2))
        gy = torch.exp(-((self.y - p["y0"]) ** 2) / (2.0 * sigma_y**2))
        if str(p["source_type"]).strip().lower() == "cosinedoublecoupled":
            delta = time - p["t0"]
            temporal = (
                (1.0 / p["T"])
                * (1.0 + math.cos(2.0 * math.pi * delta / p["T"]))
                if abs(delta) <= 0.5 * p["T"] else 0.0)
            temporal_norm = 1.0
        else:
            temporal = math.exp(
                -((time - p["t0"]) ** 2) / (2.0 * p["T"]**2))
            temporal_norm = (
                1.0 / math.sqrt(2.0 * math.pi * p["T"]**2))
        spatial_norm = (
            1.0 / math.sqrt(2.0 * math.pi * sigma_x**2)
            * 1.0 / math.sqrt(2.0 * math.pi * sigma_y**2))
        spatial = gx[:, None] * gy[None, :]
        rate.add_(
            spatial[:, :, None] * self.source_vector[None, None, :]
            * (moment * spatial_norm * temporal_norm * temporal))

    def _mapped_source(self, rate, x, y, time, p):
        if float(p["M0"]) == 0.0:
            return
        import torch

        sigma = self.mapped_source_sigma
        if str(p["source_type"]).strip().lower() == "cosinedoublecoupled":
            delta = time - p["t0"]
            temporal = (
                (1.0 / p["T"])
                * (1.0 + math.cos(2.0 * math.pi * delta / p["T"]))
                if abs(delta) <= 0.5 * p["T"] else 0.0)
            temporal_norm = 1.0
        else:
            temporal = math.exp(
                -((time - p["t0"]) ** 2) / (2.0 * p["T"]**2))
            temporal_norm = (
                1.0 / math.sqrt(2.0 * math.pi * p["T"]**2))
        spatial = torch.exp(
            -0.5 * ((x - p["x0"]) ** 2 + (y - p["y0"]) ** 2)
            / (sigma * sigma))
        spatial_norm = 1.0 / (2.0 * math.pi * sigma * sigma)
        rate.add_(
            spatial[:, :, None] * self.source_vector[None, None, :]
            * (
                float(p["M0"]) * spatial_norm
                * temporal_norm * temporal))

    @staticmethod
    def _rotate_mode_ii(state, ex1, ey1, ex2, ey2):
        vx, vy = state[..., 0], state[..., 1]
        sxx, syy, sxy = state[..., 2], state[..., 3], state[..., 4]
        v1 = ex1 * vx + ey1 * vy
        v2 = ex2 * vx + ey2 * vy
        s11 = ex1 * ex1 * sxx + 2.0 * ex1 * ey1 * sxy + ey1 * ey1 * syy
        s22 = ex2 * ex2 * sxx + 2.0 * ex2 * ey2 * sxy + ey2 * ey2 * syy
        s12 = (
            ex1 * ex2 * sxx + ey1 * ey2 * syy
            + (ex1 * ey2 + ey1 * ex2) * sxy)
        return v1, v2, s11, s22, s12

    @staticmethod
    def _add_rotated_mode_ii(
            rate, ex1, ey1, ex2, ey2, dv1, dv2, ds11, ds22, ds12):
        rate[..., 0].add_(ex1 * dv1 + ex2 * dv2)
        rate[..., 1].add_(ey1 * dv1 + ey2 * dv2)
        rate[..., 2].add_(
            ex1 * ex1 * ds11 + ex2 * ex2 * ds22
            + 2.0 * ex1 * ex2 * ds12)
        rate[..., 3].add_(
            ey1 * ey1 * ds11 + ey2 * ey2 * ds22
            + 2.0 * ey1 * ey2 * ds12)
        rate[..., 4].add_(
            ex1 * ey1 * ds11 + ex2 * ey2 * ds22
            + (ex1 * ey2 + ex2 * ey1) * ds12)

    def _mapped_boundary_sat(
            self, rate, state, tx, ty, nx, ny, inv_h, reflection, p):
        rho, twomulam, mu = p["rho"], p["twomulam"], p["mu"]
        if state.shape[-1] == 3:
            vz = state[..., 0]
            traction = nx * state[..., 1] + ny * state[..., 2]
            zs = math.sqrt(rho * mu)
            incoming = 0.5 * (zs * vz + traction)
            outgoing = 0.5 * (zs * vz - traction)
            sat = incoming - reflection * outgoing
            rate[..., 0].add_(-inv_h * sat / rho)
            stress_rate = -inv_h * mu / zs * sat
            rate[..., 1].add_(nx * stress_rate)
            rate[..., 2].add_(ny * stress_rate)
            return

        ix, iy = -nx, -ny
        vt, vi, _, sii, sti = self._rotate_mode_ii(
            state, tx, ty, ix, iy)
        zp = rho * math.sqrt(twomulam / rho)
        zs = rho * math.sqrt(mu / rho)
        lam = twomulam - 2.0 * mu
        pt = 0.5 * (zs * vt - sti)
        qt = 0.5 * (zs * vt + sti)
        pi = 0.5 * (zp * vi - sii)
        qi = 0.5 * (zp * vi + sii)
        sat_t = pt - reflection * qt
        sat_i = pi - reflection * qi
        self._add_rotated_mode_ii(
            rate, tx, ty, ix, iy,
            -inv_h * sat_t / rho,
            -inv_h * sat_i / rho,
            inv_h * lam / zp * sat_i,
            inv_h * twomulam / zp * sat_i,
            inv_h * mu / zs * sat_t)

    def _mapped_boundaries(self, rate, state, geometry, p, outer_left):
        import torch

        nx_grid, ny_grid = state.shape[:2]
        hxi = self.norm_factor / (nx_grid - 1)
        heta = self.norm_factor / (ny_grid - 1)
        outer_i = 0 if outer_left else nx_grid - 1
        sx = geometry["x_eta"][outer_i]
        sy = geometry["y_eta"][outer_i]
        surface_j = torch.sqrt(sx * sx + sy * sy)
        tx, ty = sx / surface_j, sy / surface_j
        if outer_left:
            nx, ny = -ty, tx
            reflection = p["r_l_0"]
        else:
            nx, ny = ty, -tx
            reflection = p["r_r_0"]
        inv_h = surface_j / (hxi * geometry["J"][outer_i])
        self._mapped_boundary_sat(
            rate[outer_i], state[outer_i], tx, ty, nx, ny,
            inv_h, reflection, p)

        for j, reflection, surface in (
                (0, p["r_l_2"], True),
                (ny_grid - 1, p["r_l_3"], False)):
            sx = geometry["x_xi"][:, j]
            sy = geometry["y_xi"][:, j]
            surface_j = torch.sqrt(sx * sx + sy * sy)
            tx, ty = sx / surface_j, sy / surface_j
            nx, ny = ty, -tx
            if not surface:
                nx, ny = -nx, -ny
            inv_h = surface_j / (heta * geometry["J"][:, j])
            self._mapped_boundary_sat(
                rate[:, j], state[:, j], tx, ty, nx, ny,
                inv_h, reflection, p)

    def _mapped_interface(
            self, rate_l, rate_r, state_l, state_r,
            slip, psi, slip_rate, psi_rate, time, p):
        import torch

        g = self.mapped_geometry
        nxv, nyv = g["fault_nx"], g["fault_ny"]
        tx, ty = g["fault_tx"], g["fault_ty"]
        rho, twomulam, mu = p["rho"], p["twomulam"], p["mu"]
        zp = rho * math.sqrt(twomulam / rho)
        zs = rho * math.sqrt(mu / rho)
        lam = twomulam - 2.0 * mu
        h_l = self.norm_factor / (state_l.shape[0] - 1)
        h_r = self.norm_factor / (state_r.shape[0] - 1)
        sj_l = torch.sqrt(
            g["x_eta_l"][-1] ** 2 + g["y_eta_l"][-1] ** 2)
        sj_r = torch.sqrt(
            g["x_eta_r"][0] ** 2 + g["y_eta_r"][0] ** 2)
        inv_h_l = sj_l / (h_l * g["J_l"][-1])
        inv_h_r = sj_r / (h_r * g["J_r"][0])

        if state_l.shape[2] == 3:
            vz_l, vz_r = state_l[-1, :, 0], state_r[0, :, 0]
            tz_l = nxv * state_l[-1, :, 1] + nyv * state_l[-1, :, 2]
            tz_r = nxv * state_r[0, :, 1] + nyv * state_r[0, :, 2]
            q, incoming = zs * vz_l - tz_l, zs * vz_r + tz_r
            phi = 0.5 * (incoming - q)
            tau = self.friction_parameters[2]
            if self.dynamic_interface:
                sigma = torch.clamp(
                    -self.friction_parameters[8], min=0.0)
                if p["fric_law"] == "SW":
                    static = self.friction_parameters[9]
                    dynamic = self.friction_parameters[10]
                    dc = self.friction_parameters[11]
                    coefficient = (
                        static - (static - dynamic)
                        * torch.minimum(slip, dc) / dc)
                    strength = self.friction_parameters[12] + coefficient * sigma
                    velocity = torch.clamp(
                        (phi + tau - strength) / (0.5 * zs), min=0.0)
                else:
                    velocity = self._rs_slip_rate(
                        phi + tau, 0.5 * zs, sigma, psi,
                        self.friction_parameters[7],
                        self.friction_parameters[5])
            else:
                velocity = torch.zeros_like(phi)
            traction_hat = phi + tau - 0.5 * zs * velocity
            tz_hat = traction_hat - tau
            vz_hat_l = (incoming - tz_hat) / zs - velocity
            vz_hat_r = (q + tz_hat) / zs + velocity
            dl = (
                0.5 * (zs * vz_l + tz_l)
                - 0.5 * (zs * vz_hat_l + tz_hat))
            dr = (
                0.5 * (zs * vz_r - tz_r)
                - 0.5 * (zs * vz_hat_r - tz_hat))
            rate_l[-1, :, 0].add_(-inv_h_l * dl / rho)
            rate_l[-1, :, 1].add_(-inv_h_l * nxv * mu / zs * dl)
            rate_l[-1, :, 2].add_(-inv_h_l * nyv * mu / zs * dl)
            rate_r[0, :, 0].add_(-inv_h_r * dr / rho)
            rate_r[0, :, 1].add_(inv_h_r * nxv * mu / zs * dr)
            rate_r[0, :, 2].add_(inv_h_r * nyv * mu / zs * dr)
            relative_rate = torch.abs(vz_hat_r - vz_hat_l)
            slip_rate.copy_(
                relative_rate if self.dynamic_interface
                else torch.zeros_like(relative_rate))
            psi_rate.zero_()
            self.fault_output[:, 0].zero_()
            self.fault_output[:, 1].copy_(relative_rate)
            self.fault_output[:, 2].zero_()
            self.fault_output[:, 3].copy_(tz_hat + tau)
            return

        vn_l, vt_l, snn_l, _, snt_l = self._rotate_mode_ii(
            state_l[-1], nxv, nyv, tx, ty)
        vn_r, vt_r, snn_r, _, snt_r = self._rotate_mode_ii(
            state_r[0], nxv, nyv, tx, ty)
        qn, pn = zp * vn_l - snn_l, zp * vn_r + snn_r
        snn_hat = 0.5 * (pn - qn)
        vn_hat_l = (pn - snn_hat) / zp
        vn_hat_r = (qn + snn_hat) / zp
        sigma_n = torch.clamp(
            -(snn_hat + self.friction_parameters[8]), min=0.0)
        qt, pt = zs * vt_l - snt_l, zs * vt_r + snt_r
        phi_t = 0.5 * (pt - qt)
        tau = self.friction_parameters[2]
        if self.dynamic_interface and p["fric_law"] == "RS":
            radius = float(p["rs_nucleation_radius"])
            distance = torch.abs(self.fault_y - float(p["Y0"]))
            r2 = distance * distance
            spatial = torch.where(
                distance < radius,
                torch.exp(r2 / torch.clamp(
                    r2 - radius * radius, max=-1.0e-30)),
                torch.zeros_like(distance))
            rise = float(p["rs_nucleation_rise_time"])
            if 0.0 < time < rise:
                shifted = time - rise
                temporal = math.exp(
                    shifted * shifted / (time * (time - 2.0 * rise)))
            else:
                temporal = 1.0 if time >= rise else 0.0
            tau = (
                tau + float(p["rs_nucleation_stress"]) * spatial * temporal)
        if self.dynamic_interface:
            if p["fric_law"] == "SW":
                static = self.friction_parameters[9]
                dynamic = self.friction_parameters[10]
                dc = self.friction_parameters[11]
                coefficient = (
                    static - (static - dynamic)
                    * torch.minimum(slip, dc) / dc)
                strength = self.friction_parameters[12] + coefficient * sigma_n
                velocity = torch.clamp(
                    (phi_t + tau - strength) / (0.5 * zs), min=0.0)
            else:
                velocity = self._rs_slip_rate(
                    phi_t + tau, 0.5 * zs, sigma_n, psi,
                    self.friction_parameters[7],
                    self.friction_parameters[5])
        else:
            velocity = torch.zeros_like(phi_t)
        shear_hat = phi_t + tau - 0.5 * zs * velocity
        snt_hat = shear_hat - tau
        vt_hat_l = (pt - snt_hat) / zs - velocity
        vt_hat_r = (qt + snt_hat) / zs + velocity

        dn_l = (
            0.5 * (zp * vn_l + snn_l)
            - 0.5 * (zp * vn_hat_l + snn_hat))
        dt_l = (
            0.5 * (zs * vt_l + snt_l)
            - 0.5 * (zs * vt_hat_l + snt_hat))
        self._add_rotated_mode_ii(
            rate_l[-1], nxv, nyv, tx, ty,
            -inv_h_l * dn_l / rho, -inv_h_l * dt_l / rho,
            -inv_h_l * twomulam / zp * dn_l,
            -inv_h_l * lam / zp * dn_l,
            -inv_h_l * mu / zs * dt_l)
        dn_r = (
            0.5 * (zp * vn_r - snn_r)
            - 0.5 * (zp * vn_hat_r - snn_hat))
        dt_r = (
            0.5 * (zs * vt_r - snt_r)
            - 0.5 * (zs * vt_hat_r - snt_hat))
        self._add_rotated_mode_ii(
            rate_r[0], nxv, nyv, tx, ty,
            -inv_h_r * dn_r / rho, -inv_h_r * dt_r / rho,
            inv_h_r * twomulam / zp * dn_r,
            inv_h_r * lam / zp * dn_r,
            inv_h_r * mu / zs * dt_r)
        relative_rate = torch.abs(vt_hat_r - vt_hat_l)
        if self.dynamic_interface:
            slip_rate.copy_(relative_rate)
            b = self.friction_parameters[6]
            psi_rate.copy_(
                b * self.friction_parameters[7] / self.friction_parameters[3]
                * torch.exp(
                    -(psi - self.friction_parameters[4]) / b)
                - relative_rate * b / self.friction_parameters[3])
        else:
            slip_rate.zero_()
            psi_rate.zero_()
        self.fault_output[:, 0].copy_(torch.abs(vn_hat_r - vn_hat_l))
        self.fault_output[:, 1].copy_(relative_rate)
        self.fault_output[:, 2].copy_(
            snn_hat + self.friction_parameters[8])
        self.fault_output[:, 3].copy_(snt_hat + tau)

    def _rate_curvilinear(
            self, state_l, state_r, rate_l, rate_r, time, p,
            aux_l, aux_r, aux_rate_l, aux_rate_r,
            q_l, q_r, q_rate_l, q_rate_r,
            slip, psi, slip_rate, psi_rate):
        import torch

        paired = p["fd_type"] != "central"
        sides = (
            (
                state_l, self.derivative_x_l, self.derivative_x_minus_l,
                self.derivative_y_l, self.derivative_y_minus_l,
                self.mapped_derivatives[0], "l"),
            (
                state_r, self.derivative_x_r, self.derivative_x_minus_r,
                self.derivative_y_r, self.derivative_y_minus_r,
                self.mapped_derivatives[1], "r"),
        )
        for state, dxi_p, dxi_m, deta_p, deta_m, output, suffix in sides:
            dxi = 1.0 / (state.shape[0] - 1)
            deta = 1.0 / (state.shape[1] - 1)
            if paired:
                _derivative_paired_x(
                    dxi_p, state, dxi, self.paired_plus)
                _derivative_paired_x(
                    dxi_m, state, dxi, self.paired_minus)
                _derivative_paired_y(
                    deta_p, state, deta, self.paired_plus)
                _derivative_paired_y(
                    deta_m, state, deta, self.paired_minus)
            else:
                _derivative_x(dxi_p, state, dxi, self.closure, self.interior)
                _derivative_y(
                    deta_p, state, deta, self.closure, self.interior)
            g = self.mapped_geometry
            jacobian = g[f"J_{suffix}"][..., None]
            ax = g[f"y_eta_{suffix}"][..., None] / jacobian
            bx = -g[f"y_xi_{suffix}"][..., None] / jacobian
            ay = -g[f"x_eta_{suffix}"][..., None] / jacobian
            by = g[f"x_xi_{suffix}"][..., None] / jacobian
            if paired:
                output[0].copy_(
                    ax * torch.where(ax >= 0.0, dxi_p, dxi_m)
                    + bx * torch.where(bx >= 0.0, deta_p, deta_m))
                output[1].copy_(
                    ax * torch.where(ax >= 0.0, dxi_m, dxi_p)
                    + bx * torch.where(bx >= 0.0, deta_m, deta_p))
                output[2].copy_(
                    ay * torch.where(ay >= 0.0, dxi_p, dxi_m)
                    + by * torch.where(by >= 0.0, deta_p, deta_m))
                output[3].copy_(
                    ay * torch.where(ay >= 0.0, dxi_m, dxi_p)
                    + by * torch.where(by >= 0.0, deta_m, deta_p))
            else:
                output[0].copy_(ax * dxi_p + bx * deta_p)
                output[2].copy_(ay * dxi_p + by * deta_p)

        for output, aux, aux_rate, sx in (
                (self.mapped_derivatives[0], aux_l, aux_rate_l,
                 self.sigma_x_l),
                (self.mapped_derivatives[1], aux_r, aux_rate_r,
                 self.sigma_x_r)):
            if not self.pml_enabled:
                continue
            nf = state_l.shape[2]
            ax_aux, ay_aux = aux[..., :nf], aux[..., nf:]
            if paired:
                cx = 0.5 * (output[0] + output[1])
                cy = 0.5 * (output[2] + output[3])
                qx = 0.5 * (output[0] - output[1])
                qy = 0.5 * (output[2] - output[3])
            else:
                cx, cy = output[0], output[2]
            aux_rate[..., :nf].copy_(
                -sx[:, None, None] * (ax_aux + cx))
            aux_rate[..., nf:].copy_(
                -self.sigma_y[None, :, None] * (ay_aux + cy))
            if paired:
                output[0].copy_(cx + ax_aux + qx)
                output[1].copy_(cx + ax_aux - qx)
                output[2].copy_(cy + ay_aux + qy)
                output[3].copy_(cy + ay_aux - qy)
            else:
                output[0].add_(ax_aux)
                output[2].add_(ay_aux)

        for rate, output in (
                (rate_l, self.mapped_derivatives[0]),
                (rate_r, self.mapped_derivatives[1])):
            if paired:
                _assemble_paired(
                    rate, output[0], output[1], output[2], output[3],
                    p["rho"], p["twomulam"], p["mu"])
            else:
                _assemble(
                    rate, output[0], output[2],
                    p["rho"], p["twomulam"], p["mu"])
        if self.q_enabled:
            self._apply_q_memory(rate_l, q_l, q_rate_l, self.q_id_l)
            self._apply_q_memory(rate_r, q_r, q_rate_r, self.q_id_r)
        self._mapped_source(
            rate_l, self.mapped_geometry["X_l"],
            self.mapped_geometry["Y_l"], time, p)
        self._mapped_source(
            rate_r, self.mapped_geometry["X_r"],
            self.mapped_geometry["Y_r"], time, p)
        self._mapped_interface(
            rate_l, rate_r, state_l, state_r,
            slip, psi, slip_rate, psi_rate, time, p)
        geometry_l = {
            "J": self.mapped_geometry["J_l"],
            "x_xi": self.mapped_geometry["x_xi_l"],
            "x_eta": self.mapped_geometry["x_eta_l"],
            "y_xi": self.mapped_geometry["y_xi_l"],
            "y_eta": self.mapped_geometry["y_eta_l"],
        }
        geometry_r = {
            "J": self.mapped_geometry["J_r"],
            "x_xi": self.mapped_geometry["x_xi_r"],
            "x_eta": self.mapped_geometry["x_eta_r"],
            "y_xi": self.mapped_geometry["y_xi_r"],
            "y_eta": self.mapped_geometry["y_eta_r"],
        }
        self._mapped_boundaries(rate_l, state_l, geometry_l, p, True)
        self._mapped_boundaries(rate_r, state_r, geometry_r, p, False)

    def _rate(
            self, state_l, state_r, rate_l, rate_r, time, p,
            aux_l=None, aux_r=None, aux_rate_l=None, aux_rate_r=None,
            q_l=None, q_r=None, q_rate_l=None, q_rate_r=None,
            slip=None, psi=None, slip_rate=None, psi_rate=None,
            temperature=None, pressure=None,
            temperature_rate=None, pressure_rate=None):
        if self.pml_enabled and aux_l is None:
            aux_l, aux_r = self.aux_l, self.aux_r
            aux_rate_l, aux_rate_r = self.aux_rate_l, self.aux_rate_r
        if slip is None:
            slip, psi = self.slip, self.psi
            slip_rate, psi_rate = self.slip_rate, self.psi_rate
        if (
                self.mapped_geometry is not None
                or
                p.get("asymmetric_x", False)
                or self.pml_enabled
                or self.q_enabled
                or self.dynamic_interface
                or p["fd_type"] != "central"
                or p["mode"] == "III"):
            self._rate_tensor(
                state_l, state_r, rate_l, rate_r, time, p,
                aux_l, aux_r, aux_rate_l, aux_rate_r,
                q_l, q_r, q_rate_l, q_rate_r,
                slip, psi, slip_rate, psi_rate,
                temperature, pressure, temperature_rate, pressure_rate)
            return
        self.shader.fused_rate(
            rate_l, rate_r, state_l, state_r, self.source_vector,
            self.closure, self.interior,
            int(state_l.shape[0]), int(state_l.shape[1]),
            int(self.closure.shape[0]), int(self.closure.shape[1]),
            int((self.interior.shape[0] - 1) // 2),
            int(p["fd_order"]),
            float(p["dx"]), float(p["dy"]),
            float(p["rho"]), float(p["twomulam"]), float(p["mu"]),
            float(p["r_l_0"]), float(p["r_r_0"]),
            float(p["r_l_2"]), float(p["r_l_3"]),
            float(time), float(p["x0"]), float(p["y0"]),
            float(p["t0"]), float(p["T"]), 0.0)
        moment = float(p["M0"])
        if abs(float(p["x0"])) <= 0.5 * float(p["dx"]):
            self._source(rate_l, self.x_l, time, p, 0.5 * moment, p["dx"])
            self._source(rate_r, self.x_r, time, p, 0.5 * moment, p["dx"])
        elif float(p["x0"]) < 0.0:
            self._source(rate_l, self.x_l, time, p, moment, p["dx"])
        else:
            self._source(rate_r, self.x_r, time, p, moment, p["dx"])

    def _rate_tensor(
            self, state_l, state_r, rate_l, rate_r, time, p,
            aux_l, aux_r, aux_rate_l, aux_rate_r,
            q_l, q_r, q_rate_l, q_rate_r,
            slip, psi, slip_rate, psi_rate,
            temperature=None, pressure=None,
            temperature_rate=None, pressure_rate=None):
        if self.q_enabled and q_l is None:
            q_l, q_r = self.q_l, self.q_r
            q_rate_l, q_rate_r = self.q_rate_l, self.q_rate_r
        if slip is None:
            slip, psi = self.slip, self.psi
            slip_rate, psi_rate = self.slip_rate, self.psi_rate
        if self.thermal_enabled and temperature is None:
            temperature = self.thermal["temperature"]
            pressure = self.thermal["pressure"]
            temperature_rate = self.thermal["temperature_rate"]
            pressure_rate = self.thermal["pressure_rate"]
        if self.mapped_geometry is not None:
            self._rate_curvilinear(
                state_l, state_r, rate_l, rate_r, time, p,
                aux_l, aux_r, aux_rate_l, aux_rate_r,
                q_l, q_r, q_rate_l, q_rate_r,
                slip, psi, slip_rate, psi_rate)
            return
        paired = p["fd_type"] != "central"
        if paired:
            for state, spacing, dpx, dmx, dpy, dmy in (
                    (state_l, p["dx_left"],
                     self.derivative_x_l, self.derivative_x_minus_l,
                     self.derivative_y_l, self.derivative_y_minus_l),
                    (state_r, p["dx_right"],
                     self.derivative_x_r, self.derivative_x_minus_r,
                     self.derivative_y_r, self.derivative_y_minus_r)):
                _derivative_paired_x(
                    dpx, state, spacing, self.paired_plus)
                _derivative_paired_x(
                    dmx, state, spacing, self.paired_minus)
                _derivative_paired_y(
                    dpy, state, p["dy"], self.paired_plus)
                _derivative_paired_y(
                    dmy, state, p["dy"], self.paired_minus)
        else:
            _derivative_x(
                self.derivative_x_l, state_l, p["dx_left"],
                self.closure, self.interior)
            _derivative_y(
                self.derivative_y_l, state_l, p["dy"],
                self.closure, self.interior)
            _derivative_x(
                self.derivative_x_r, state_r, p["dx_right"],
                self.closure, self.interior)
            _derivative_y(
                self.derivative_y_r, state_r, p["dy"],
                self.closure, self.interior)
        if self.pml_enabled and not paired:
            nf = state_l.shape[2]
            sx_l = self.sigma_x_l[:, None, None]
            sx_r = self.sigma_x_r[:, None, None]
            sy = self.sigma_y[None, :, None]
            ax_l, ay_l = aux_l[..., :nf], aux_l[..., nf:]
            ax_r, ay_r = aux_r[..., :nf], aux_r[..., nf:]
            aux_rate_l[..., :nf].copy_(
                -sx_l * (ax_l + self.derivative_x_l))
            aux_rate_l[..., nf:].copy_(
                -sy * (ay_l + self.derivative_y_l))
            aux_rate_r[..., :nf].copy_(
                -sx_r * (ax_r + self.derivative_x_r))
            aux_rate_r[..., nf:].copy_(
                -sy * (ay_r + self.derivative_y_r))
            self.derivative_x_l.add_(ax_l)
            self.derivative_y_l.add_(ay_l)
            self.derivative_x_r.add_(ax_r)
            self.derivative_y_r.add_(ay_r)
        elif self.pml_enabled:
            nf = state_l.shape[2]
            for dpx, dmx, dpy, dmy, aux, aux_rate, sx in (
                    (self.derivative_x_l, self.derivative_x_minus_l,
                     self.derivative_y_l, self.derivative_y_minus_l,
                     aux_l, aux_rate_l, self.sigma_x_l),
                    (self.derivative_x_r, self.derivative_x_minus_r,
                     self.derivative_y_r, self.derivative_y_minus_r,
                     aux_r, aux_rate_r, self.sigma_x_r)):
                cx, qx = 0.5 * (dpx + dmx), 0.5 * (dpx - dmx)
                cy, qy = 0.5 * (dpy + dmy), 0.5 * (dpy - dmy)
                ax, ay = aux[..., :nf], aux[..., nf:]
                aux_rate[..., :nf].copy_(
                    -sx[:, None, None] * (ax + cx))
                aux_rate[..., nf:].copy_(
                    -self.sigma_y[None, :, None] * (ay + cy))
                dpx.copy_(cx + ax + qx)
                dmx.copy_(cx + ax - qx)
                dpy.copy_(cy + ay + qy)
                dmy.copy_(cy + ay - qy)
        if paired:
            _assemble_paired(
                rate_l, self.derivative_x_l, self.derivative_x_minus_l,
                self.derivative_y_l, self.derivative_y_minus_l,
                p["rho"], p["twomulam"], p["mu"])
            _assemble_paired(
                rate_r, self.derivative_x_r, self.derivative_x_minus_r,
                self.derivative_y_r, self.derivative_y_minus_r,
                p["rho"], p["twomulam"], p["mu"])
        else:
            _assemble(
                rate_l, self.derivative_x_l, self.derivative_y_l,
                p["rho"], p["twomulam"], p["mu"])
            _assemble(
                rate_r, self.derivative_x_r, self.derivative_y_r,
                p["rho"], p["twomulam"], p["mu"])
        if self.q_enabled:
            self._apply_q_memory(
                rate_l, q_l, q_rate_l, self.q_id_l)
            self._apply_q_memory(
                rate_r, q_r, q_rate_r, self.q_id_r)
        hx_l, hx_r, hy = (
            self.norm_factor * p["dx_left"],
            self.norm_factor * p["dx_right"],
            self.norm_factor * p["dy"])
        _boundary_x_left(
            rate_l, state_l, p["rho"], p["twomulam"], p["mu"],
            hx_l, p["r_l_0"])
        _boundary_x_right(
            rate_r, state_r, p["rho"], p["twomulam"], p["mu"],
            hx_r, p["r_r_0"])
        for upper, reflection in ((False, p["r_l_2"]), (True, p["r_l_3"])):
            _boundary_y(
                rate_l, state_l, p["rho"], p["twomulam"], p["mu"],
                hy, reflection, upper)
            _boundary_y(
                rate_r, state_r, p["rho"], p["twomulam"], p["mu"],
                hy, reflection, upper)
        if self.dynamic_interface:
            self._dynamic_fault_interface(
                rate_l, rate_r, state_l, state_r,
                slip, psi, slip_rate, psi_rate, time, p, hx_l, hx_r,
                pressure)
        else:
            _locked_interface(
                rate_l, rate_r, state_l, state_r,
                self.friction_parameters, self.fault_output,
                p["rho"], p["twomulam"], p["mu"], hx_l, hx_r)
        moment = float(p["M0"])
        if abs(float(p["x0"])) <= 0.5 * min(
                float(p["dx_left"]), float(p["dx_right"])):
            self._source(
                rate_l, self.x_l, time, p, 0.5 * moment, p["dx_left"])
            self._source(
                rate_r, self.x_r, time, p, 0.5 * moment, p["dx_right"])
        elif float(p["x0"]) < 0.0:
            self._source(rate_l, self.x_l, time, p, moment, p["dx_left"])
        else:
            self._source(rate_r, self.x_r, time, p, moment, p["dx_right"])
        if self.thermal_enabled:
            self._thermal_rates(
                temperature, pressure, temperature_rate, pressure_rate,
                psi, psi_rate)

    def _apply_q_memory(self, rate, q, q_rate, mechanism_ids):
        stress_xx = rate[..., 2]
        stress_yy = rate[..., 3]
        stress_xy = rate[..., 4]
        if self.q_storage_code == 1:
            tau_p = self.tau_p[mechanism_ids]
            tau_s = self.tau_s[mechanism_ids]
            weight_p = self.q_n_mech * self.weight_p[mechanism_ids]
            weight_s = self.q_n_mech * self.weight_s[mechanism_ids]
            q_rate[..., 0, 0].copy_(
                (weight_p * stress_xx - q[..., 0, 0]) / tau_p)
            q_rate[..., 0, 1].copy_(
                (weight_p * stress_yy - q[..., 0, 1]) / tau_p)
            q_rate[..., 0, 2].copy_(
                (weight_s * stress_xy - q[..., 0, 2]) / tau_s)
            rate[..., 2].sub_(q[..., 0, 0])
            rate[..., 3].sub_(q[..., 0, 1])
            rate[..., 4].sub_(q[..., 0, 2])
            return
        tau_p = self.tau_p[None, None, :]
        tau_s = self.tau_s[None, None, :]
        weight_p = self.weight_p[None, None, :]
        weight_s = self.weight_s[None, None, :]
        q_rate[..., 0].copy_(
            (weight_p * stress_xx[..., None] - q[..., 0]) / tau_p)
        q_rate[..., 1].copy_(
            (weight_p * stress_yy[..., None] - q[..., 1]) / tau_p)
        q_rate[..., 2].copy_(
            (weight_s * stress_xy[..., None] - q[..., 2]) / tau_s)
        rate[..., 2].sub_(q[..., 0].sum(dim=2))
        rate[..., 3].sub_(q[..., 1].sum(dim=2))
        rate[..., 4].sub_(q[..., 2].sum(dim=2))

    def _thermal_rates(
            self, temperature, pressure, temperature_rate, pressure_rate,
            psi, psi_rate):
        import torch

        model = self.thermal
        velocity = self.fault_output[:, 1]
        velocity_eval = torch.clamp(velocity, min=1.0e-30)
        a = self.friction_parameters[5]
        b = self.friction_parameters[6]
        f0 = self.friction_parameters[4]
        v0 = self.friction_parameters[7]
        length = self.friction_parameters[3]
        fw = self.friction_parameters[9]
        f_lv = f0 - (b - a) * torch.log(velocity_eval / v0)
        ratio = velocity_eval / model["vw"]
        f_ss = fw + (f_lv - fw) / torch.pow(1.0 + ratio**8, 0.125)
        scaled = f_ss / a
        log_sinh = torch.where(
            scaled > 40.0,
            scaled - math.log(2.0),
            torch.log(torch.clamp(torch.sinh(scaled), min=1.0e-30)))
        psi_ss = a * (
            torch.log(2.0 * v0 / velocity_eval) + log_sinh)
        psi_rate.copy_(
            -(velocity / length) * (psi - psi_ss))

        inv_dz2 = 1.0 / (model["dz"] * model["dz"])
        temperature_rate.zero_()
        pressure_rate.zero_()
        temperature_rate[:, 0].copy_(
            2.0 * (temperature[:, 1] - temperature[:, 0]) * inv_dz2)
        pressure_rate[:, 0].copy_(
            2.0 * (pressure[:, 1] - pressure[:, 0]) * inv_dz2)
        temperature_rate[:, 1:-1].copy_(
            (
                temperature[:, 2:] - 2.0 * temperature[:, 1:-1]
                + temperature[:, :-2]) * inv_dz2)
        pressure_rate[:, 1:-1].copy_(
            (
                pressure[:, 2:] - 2.0 * pressure[:, 1:-1]
                + pressure[:, :-2]) * inv_dz2)
        heat_rate = torch.abs(
            self.fault_output[:, 3] * velocity)
        temperature_rate.mul_(model["alpha_th"]).add_(
            heat_rate[:, None] * model["gaussian"][None, :])
        pressure_rate.mul_(model["alpha_hy"]).add_(
            model["pressurization"] * temperature_rate)
        temperature_rate[:, -1].zero_()
        pressure_rate[:, -1].zero_()

    def _rs_slip_rate(self, phi, eta, sigma_n, psi, v0, a):
        import torch

        lower = torch.zeros_like(phi)
        upper = torch.clamp(phi / eta, min=0.0)
        for _ in range(48):
            velocity = 0.5 * (lower + upper)
            safe_velocity = torch.clamp(velocity, min=1.0e-30)
            log_arg = torch.log(0.5 * safe_velocity / v0) + psi / a
            regular = torch.asinh(torch.exp(torch.clamp(log_arg, -40.0, 40.0)))
            asinh_term = torch.where(
                log_arg > 40.0,
                torch.log(safe_velocity / v0) + psi / a,
                torch.where(log_arg < -40.0, torch.exp(log_arg), regular),
            )
            residual = (
                velocity + (a * sigma_n / eta) * asinh_term - phi / eta)
            upper = torch.where(residual > 0.0, velocity, upper)
            lower = torch.where(residual <= 0.0, velocity, lower)
        return 0.5 * (lower + upper)

    def _dynamic_fault_interface(
            self, rate_l, rate_r, state_l, state_r,
            slip, psi, slip_rate, psi_rate, time, p, hx_l, hx_r,
            pressure=None):
        import torch

        rho, twomulam, mu = p["rho"], p["twomulam"], p["mu"]
        cp = (twomulam / rho) ** 0.5
        cs = (mu / rho) ** 0.5
        zp, zs = rho * cp, rho * cs
        lam = twomulam - 2.0 * mu
        if state_l.shape[2] == 3:
            vx_l = vx_r = torch.zeros_like(slip)
            vy_l, vy_r = state_l[-1, :, 0], state_r[0, :, 0]
            tx_l = tx_r = torch.zeros_like(slip)
            ty_l, ty_r = state_l[-1, :, 1], state_r[0, :, 1]
        else:
            vx_l, vx_r = state_l[-1, :, 0], state_r[0, :, 0]
            vy_l, vy_r = state_l[-1, :, 1], state_r[0, :, 1]
            tx_l, tx_r = state_l[-1, :, 2], state_r[0, :, 2]
            ty_l, ty_r = state_l[-1, :, 4], state_r[0, :, 4]

        if state_l.shape[2] == 3:
            tx_hat = vx_m = vx_p = torch.zeros_like(slip)
        else:
            q_mx = zp * vx_l - tx_l
            p_px = zp * vx_r + tx_r
            tx_hat = 0.5 * (p_px - q_mx)
            vx_m = (p_px - tx_hat) / zp
            vx_p = (q_mx + tx_hat) / zp

        normal_prestress = self.friction_parameters[8]
        if self.thermal_enabled:
            effective = torch.clamp(
                self.thermal["total_normal"] - pressure[:, 0], min=0.1)
            self.thermal["normal_prestress"].copy_(-effective)
            normal_prestress = self.thermal["normal_prestress"]
        sigma_n = torch.clamp(
            -(tx_hat + normal_prestress), min=0.0)
        q_sy = zs * vy_l - ty_l
        p_py = zs * vy_r + ty_r
        phi_y = 0.5 * (p_py - q_sy)
        tau = self.friction_parameters[2]
        if p["fric_law"] == "RS":
            radius = float(p["rs_nucleation_radius"])
            if radius > 0.0:
                distance = torch.abs(self.fault_y - float(p["Y0"]))
                inside = distance < radius
                r2 = distance * distance
                spatial = torch.where(
                    inside,
                    torch.exp(r2 / torch.clamp(
                        r2 - radius * radius, max=-1.0e-30)),
                    torch.zeros_like(distance))
            else:
                spatial = torch.zeros_like(self.fault_y)
            rise = float(p["rs_nucleation_rise_time"])
            if 0.0 < time < rise:
                shifted = time - rise
                temporal = math.exp(
                    shifted * shifted / (time * (time - 2.0 * rise)))
            elif time >= rise:
                temporal = 1.0
            else:
                temporal = 0.0
            nucleation = (
                1.0 if str(p.get("simulation_type", "")).upper()
                in ("DYNAMICRUPTURE", "BOTH") else 0.0)
            tau = (
                tau + float(p["rs_nucleation_stress"])
                * spatial * temporal * nucleation)

        locked_traction = phi_y + tau
        eta_s = 0.5 * zs
        if p["fric_law"] == "SW":
            static = self.friction_parameters[9]
            dynamic = self.friction_parameters[10]
            dc = self.friction_parameters[11]
            coefficient = (
                static - (static - dynamic)
                * torch.minimum(slip, dc) / dc)
            strength = self.friction_parameters[12] + coefficient * sigma_n
            velocity = torch.clamp(
                (locked_traction - strength) / eta_s, min=0.0)
        else:
            velocity = self._rs_slip_rate(
                locked_traction, eta_s, sigma_n, psi,
                self.friction_parameters[7], self.friction_parameters[5])
        traction_hat = locked_traction - eta_s * velocity
        ty_hat = traction_hat - tau
        vy_m = (p_py - ty_hat) / zs - velocity
        vy_p = (q_sy + ty_hat) / zs + velocity

        if state_l.shape[2] == 5:
            dp_l = (
                0.5 * (zp * vx_l + tx_l)
                - 0.5 * (zp * vx_m + tx_hat))
            rate_l[-1, :, 0].add_(-dp_l / (hx_l * rho))
            rate_l[-1, :, 2].add_(-twomulam * dp_l / (hx_l * zp))
            rate_l[-1, :, 3].add_(-lam * dp_l / (hx_l * zp))
            dp_r = (
                0.5 * (zp * vx_r - tx_r)
                - 0.5 * (zp * vx_p - tx_hat))
            rate_r[0, :, 0].add_(-dp_r / (hx_r * rho))
            rate_r[0, :, 2].add_(twomulam * dp_r / (hx_r * zp))
            rate_r[0, :, 3].add_(lam * dp_r / (hx_r * zp))
            velocity_component = 1
            traction_component = 4
        else:
            velocity_component = 0
            traction_component = 1
        ds_l = (
            0.5 * (zs * vy_l + ty_l)
            - 0.5 * (zs * vy_m + ty_hat))
        rate_l[-1, :, velocity_component].add_(-ds_l / (hx_l * rho))
        rate_l[-1, :, traction_component].add_(
            -mu * ds_l / (hx_l * zs))
        ds_r = (
            0.5 * (zs * vy_r - ty_r)
            - 0.5 * (zs * vy_p - ty_hat))
        rate_r[0, :, velocity_component].add_(-ds_r / (hx_r * rho))
        rate_r[0, :, traction_component].add_(
            mu * ds_r / (hx_r * zs))

        relative_rate = torch.abs(vy_p - vy_m)
        slip_rate.copy_(relative_rate)
        b = self.friction_parameters[6]
        v0 = self.friction_parameters[7]
        l0 = self.friction_parameters[3]
        f0 = self.friction_parameters[4]
        psi_rate.copy_(
            b * v0 / l0 * torch.exp(-(psi - f0) / b)
            - relative_rate * b / l0)
        self.fault_output[:, 0].copy_(torch.abs(vx_p - vx_m))
        self.fault_output[:, 1].copy_(relative_rate)
        self.fault_output[:, 2].copy_(
            tx_hat + normal_prestress)
        self.fault_output[:, 3].copy_(ty_hat + tau)

    def step(self, time, p):
        if (
                self.mapped_geometry is not None
                or
                p.get("asymmetric_x", False)
                or self.pml_enabled
                or self.q_enabled
                or self.dynamic_interface
                or p["fd_type"] != "central"
                or p["mode"] == "III"):
            self._step_tensor(time, p)
            return
        stages = (
            (self.state_l, self.state_r, time, 0.5, 1.0),
            (self.stage_l, self.stage_r, time + 0.5 * p["dt"], 0.5, 2.0),
            (self.stage_l, self.stage_r, time + 0.5 * p["dt"], 1.0, 2.0),
            (self.stage_l, self.stage_r, time + p["dt"], 0.0, 1.0),
        )
        for index, (input_l, input_r, stage_time, next_scale, weight) in enumerate(stages):
            self._rate(input_l, input_r, self.rate_l, self.rate_r, stage_time, p)
            self.shader.stage_update(
                self.stage_l, self.stage_r, self.state_l, self.state_r,
                self.rate_l, self.rate_r,
                self.accumulator_l, self.accumulator_r,
                float(next_scale * p["dt"]), float(weight),
                int(index == 0), int(self.state_l.numel()))
        self.shader.finalize_rk(
            self.state_l, self.state_r, self.accumulator_l, self.accumulator_r,
            float(p["dt"] / 6.0), int(self.state_l.numel()))

    def _step_tensor(self, time, p):
        temperature = (
            self.thermal["temperature"] if self.thermal_enabled else None)
        pressure = (
            self.thermal["pressure"] if self.thermal_enabled else None)
        temperature_stage = (
            self.thermal["temperature_stage"]
            if self.thermal_enabled else None)
        pressure_stage = (
            self.thermal["pressure_stage"] if self.thermal_enabled else None)
        stages = (
            (self.state_l, self.state_r, self.aux_l, self.aux_r,
             self.q_l, self.q_r,
             self.slip, self.psi, temperature, pressure,
             time, 0.5, 1.0),
            (self.stage_l, self.stage_r, self.aux_stage_l, self.aux_stage_r,
             self.q_stage_l, self.q_stage_r,
             self.slip_stage, self.psi_stage,
             temperature_stage, pressure_stage,
             time + 0.5 * p["dt"], 0.5, 2.0),
            (self.stage_l, self.stage_r, self.aux_stage_l, self.aux_stage_r,
             self.q_stage_l, self.q_stage_r,
             self.slip_stage, self.psi_stage,
             temperature_stage, pressure_stage,
             time + 0.5 * p["dt"], 1.0, 2.0),
            (self.stage_l, self.stage_r, self.aux_stage_l, self.aux_stage_r,
             self.q_stage_l, self.q_stage_r,
             self.slip_stage, self.psi_stage,
             temperature_stage, pressure_stage,
             time + p["dt"], 0.0, 1.0),
        )
        for index, (
                input_l, input_r, input_aux_l, input_aux_r,
                input_q_l, input_q_r,
                input_slip, input_psi,
                input_temperature, input_pressure,
                stage_time, next_scale, weight) in enumerate(stages):
            self._rate(
                input_l, input_r, self.rate_l, self.rate_r, stage_time, p,
                input_aux_l, input_aux_r, self.aux_rate_l, self.aux_rate_r,
                input_q_l, input_q_r, self.q_rate_l, self.q_rate_r,
                input_slip, input_psi, self.slip_rate, self.psi_rate,
                input_temperature, input_pressure,
                self.thermal["temperature_rate"]
                if self.thermal_enabled else None,
                self.thermal["pressure_rate"]
                if self.thermal_enabled else None)
            if index == 0:
                self.fault_output_k1.copy_(self.fault_output)
            if index == 0:
                self.accumulator_l.copy_(weight * self.rate_l)
                self.accumulator_r.copy_(weight * self.rate_r)
            else:
                self.accumulator_l.add_(weight * self.rate_l)
                self.accumulator_r.add_(weight * self.rate_r)
            if self.pml_enabled:
                if index == 0:
                    self.aux_accumulator_l.copy_(weight * self.aux_rate_l)
                    self.aux_accumulator_r.copy_(weight * self.aux_rate_r)
                else:
                    self.aux_accumulator_l.add_(weight * self.aux_rate_l)
                    self.aux_accumulator_r.add_(weight * self.aux_rate_r)
            if self.q_enabled:
                if index == 0:
                    self.q_accumulator_l.copy_(weight * self.q_rate_l)
                    self.q_accumulator_r.copy_(weight * self.q_rate_r)
                else:
                    self.q_accumulator_l.add_(weight * self.q_rate_l)
                    self.q_accumulator_r.add_(weight * self.q_rate_r)
            if self.dynamic_interface:
                if index == 0:
                    self.slip_accumulator.copy_(weight * self.slip_rate)
                    self.psi_accumulator.copy_(weight * self.psi_rate)
                else:
                    self.slip_accumulator.add_(weight * self.slip_rate)
                    self.psi_accumulator.add_(weight * self.psi_rate)
            if self.thermal_enabled:
                if index == 0:
                    self.thermal["temperature_accumulator"].copy_(
                        weight * self.thermal["temperature_rate"])
                    self.thermal["pressure_accumulator"].copy_(
                        weight * self.thermal["pressure_rate"])
                else:
                    self.thermal["temperature_accumulator"].add_(
                        weight * self.thermal["temperature_rate"])
                    self.thermal["pressure_accumulator"].add_(
                        weight * self.thermal["pressure_rate"])
            if next_scale:
                self.stage_l.copy_(
                    self.state_l + next_scale * p["dt"] * self.rate_l)
                self.stage_r.copy_(
                    self.state_r + next_scale * p["dt"] * self.rate_r)
                if self.pml_enabled:
                    self.aux_stage_l.copy_(
                        self.aux_l + next_scale * p["dt"] * self.aux_rate_l)
                    self.aux_stage_r.copy_(
                        self.aux_r + next_scale * p["dt"] * self.aux_rate_r)
                if self.q_enabled:
                    self.q_stage_l.copy_(
                        self.q_l + next_scale * p["dt"] * self.q_rate_l)
                    self.q_stage_r.copy_(
                        self.q_r + next_scale * p["dt"] * self.q_rate_r)
                if self.dynamic_interface:
                    self.slip_stage.copy_(
                        self.slip + next_scale * p["dt"] * self.slip_rate)
                    self.psi_stage.copy_(
                        self.psi + next_scale * p["dt"] * self.psi_rate)
                if self.thermal_enabled:
                    self.thermal["temperature_stage"].copy_(
                        self.thermal["temperature"]
                        + next_scale * p["dt"]
                        * self.thermal["temperature_rate"])
                    self.thermal["pressure_stage"].copy_(
                        self.thermal["pressure"]
                        + next_scale * p["dt"]
                        * self.thermal["pressure_rate"])
        self.state_l.add_(p["dt"] / 6.0 * self.accumulator_l)
        self.state_r.add_(p["dt"] / 6.0 * self.accumulator_r)
        if self.pml_enabled:
            self.aux_l.add_(p["dt"] / 6.0 * self.aux_accumulator_l)
            self.aux_r.add_(p["dt"] / 6.0 * self.aux_accumulator_r)
        if self.q_enabled:
            self.q_l.add_(p["dt"] / 6.0 * self.q_accumulator_l)
            self.q_r.add_(p["dt"] / 6.0 * self.q_accumulator_r)
        if self.dynamic_interface:
            self.slip.add_(p["dt"] / 6.0 * self.slip_accumulator)
            self.psi.add_(p["dt"] / 6.0 * self.psi_accumulator)
        if self.thermal_enabled:
            self.thermal["temperature"].add_(
                p["dt"] / 6.0 * self.thermal["temperature_accumulator"])
            self.thermal["pressure"].add_(
                p["dt"] / 6.0 * self.thermal["pressure_accumulator"])
        else:
            self.fault_output.copy_(self.fault_output_k1)

    def allocate_station_history(self, station_spec, n_samples):
        import torch

        device = self.state_l.device
        sides = torch.as_tensor(
            station_spec.sides, dtype=torch.long, device=device)
        indices_i = torch.as_tensor(
            station_spec.i, dtype=torch.long, device=device)
        indices_j = torch.as_tensor(
            station_spec.j, dtype=torch.long, device=device)
        left_positions = torch.nonzero(sides == 0).flatten()
        right_positions = torch.nonzero(sides != 0).flatten()
        return (
            torch.empty(
                (station_spec.n_stations, int(n_samples), self.state_l.shape[2]),
                dtype=torch.float32, device=device),
            self.station_interpolation_code,
            left_positions,
            right_positions,
            indices_i,
            indices_j,
            torch.as_tensor(
                station_spec.i0, dtype=torch.long, device=device),
            torch.as_tensor(
                station_spec.j0, dtype=torch.long, device=device),
            torch.as_tensor(
                station_spec.i1, dtype=torch.long, device=device),
            torch.as_tensor(
                station_spec.j1, dtype=torch.long, device=device),
            torch.as_tensor(
                station_spec.wx, dtype=torch.float32, device=device),
            torch.as_tensor(
                station_spec.wy, dtype=torch.float32, device=device),
        )

    def allocate_fault_history(self, n_samples):
        import torch

        return torch.empty(
            (self.slip.shape[0], int(n_samples), 6),
            dtype=torch.float32,
            device=self.state_l.device,
        )

    def sample_fault(self, history, sample_index):
        history[:, sample_index, :4] = self.fault_output[:, :4]
        history[:, sample_index, 4] = self.slip
        history[:, sample_index, 5] = self.psi

    def allocate_thermal_history(self, n_samples):
        import torch

        return torch.empty(
            (self.slip.shape[0], int(n_samples), 4),
            dtype=torch.float32,
            device=self.state_l.device,
        )

    def sample_thermal(self, history, sample_index):
        import torch

        history[:, sample_index, 0] = self.thermal["temperature"][:, 0]
        history[:, sample_index, 1] = self.thermal["pressure"][:, 0]
        history[:, sample_index, 2] = torch.clamp(
            -self.fault_output[:, 2], min=0.0)
        history[:, sample_index, 3] = torch.abs(
            self.fault_output[:, 3] * self.fault_output[:, 1])

    def sample_stations(self, history_data, sample_index):
        (
            history, interpolation, left, right, indices_i, indices_j,
            i0, j0, i1, j1, wx, wy,
        ) = history_data
        if interpolation:
            for positions, state in (
                    (left, self.state_l), (right, self.state_r)):
                if not positions.numel():
                    continue
                px = wx[positions, None]
                py = wy[positions, None]
                f00 = state[i0[positions], j0[positions]]
                f10 = state[i1[positions], j0[positions]]
                f01 = state[i0[positions], j1[positions]]
                f11 = state[i1[positions], j1[positions]]
                history[positions, sample_index] = (
                    (1.0 - px) * (1.0 - py) * f00
                    + px * (1.0 - py) * f10
                    + (1.0 - px) * py * f01
                    + px * py * f11)
            return
        if left.numel():
            history[left, sample_index] = self.state_l[
                indices_i[left], indices_j[left]]
        if right.numel():
            history[right, sample_index] = self.state_r[
                indices_i[right], indices_j[right]]

    def synchronize(self):
        import torch

        torch.mps.synchronize()

    def copy_to_host(self):
        import torch

        self.pinned_output_l.copy_(self.state_l, non_blocking=True)
        self.pinned_output_r.copy_(self.state_r, non_blocking=True)
        torch.mps.synchronize()
        return self.pinned_output_l.numpy(), self.pinned_output_r.numpy()

    def copy_fault_to_host(self):
        return (
            self.slip.cpu().numpy(),
            self.psi.cpu().numpy(),
            self.fault_output.cpu().numpy(),
        )
