"""First-slice CUDA kernels: Mode II, central order 2, SAT, locked interface."""

from __future__ import annotations

import math

import numpy as np
from numba import cuda


@cuda.jit
def derivative_x_central(
        out, state, spacing, closure, interior,
        closure_rows, closure_width, radius):
    i, j = cuda.grid(2)
    nx, ny, nf = state.shape
    if i >= nx or j >= ny:
        return
    inv = 1.0 / spacing
    for field in range(nf):
        if i < closure_rows:
            value = 0.0
            for k in range(closure_width):
                value += closure[i, k] * state[k, j, field]
        elif i >= nx - closure_rows:
            row = nx - 1 - i
            value = 0.0
            for k in range(closure_width):
                value -= closure[row, k] * state[nx - 1 - k, j, field]
        else:
            value = 0.0
            for k in range(2 * radius + 1):
                value += interior[k] * state[i + k - radius, j, field]
        out[i, j, field] = value * inv


@cuda.jit
def derivative_y_central(
        out, state, spacing, closure, interior,
        closure_rows, closure_width, radius):
    i, j = cuda.grid(2)
    nx, ny, nf = state.shape
    if i >= nx or j >= ny:
        return
    inv = 1.0 / spacing
    for field in range(nf):
        if j < closure_rows:
            value = 0.0
            for k in range(closure_width):
                value += closure[j, k] * state[i, k, field]
        elif j >= ny - closure_rows:
            row = ny - 1 - j
            value = 0.0
            for k in range(closure_width):
                value -= closure[row, k] * state[i, ny - 1 - k, field]
        else:
            value = 0.0
            for k in range(2 * radius + 1):
                value += interior[k] * state[i, j + k - radius, field]
        out[i, j, field] = value * inv


@cuda.jit
def derivative_x_paired(
        out, state, spacing,
        left_starts, left_widths, left_coeffs,
        right_starts, right_widths, right_coeffs,
        lower, central, upper):
    i, j = cuda.grid(2)
    nx, ny, nf = state.shape
    if i >= nx or j >= ny:
        return
    inv = 1.0 / spacing
    for field in range(nf):
        value = 0.0
        if i < left_starts.shape[0]:
            start = left_starts[i]
            for q in range(left_widths[i]):
                value += left_coeffs[i, q] * state[start + q, j, field]
        elif i >= nx - right_starts.shape[0]:
            row = nx - 1 - i
            start = right_starts[row]
            for q in range(right_widths[row]):
                value += right_coeffs[row, q] * state[
                    nx - 1 - start - q, j, field]
        else:
            value = central * state[i, j, field]
            for q in range(lower.shape[0]):
                value += lower[q] * state[i - q - 1, j, field]
            for q in range(upper.shape[0]):
                value += upper[q] * state[i + q + 1, j, field]
        out[i, j, field] = value * inv


@cuda.jit
def derivative_y_paired(
        out, state, spacing,
        left_starts, left_widths, left_coeffs,
        right_starts, right_widths, right_coeffs,
        lower, central, upper):
    i, j = cuda.grid(2)
    nx, ny, nf = state.shape
    if i >= nx or j >= ny:
        return
    inv = 1.0 / spacing
    for field in range(nf):
        value = 0.0
        if j < left_starts.shape[0]:
            start = left_starts[j]
            for q in range(left_widths[j]):
                value += left_coeffs[j, q] * state[i, start + q, field]
        elif j >= ny - right_starts.shape[0]:
            row = ny - 1 - j
            start = right_starts[row]
            for q in range(right_widths[row]):
                value += right_coeffs[row, q] * state[
                    i, ny - 1 - start - q, field]
        else:
            value = central * state[i, j, field]
            for q in range(lower.shape[0]):
                value += lower[q] * state[i, j - q - 1, field]
            for q in range(upper.shape[0]):
                value += upper[q] * state[i, j + q + 1, field]
        out[i, j, field] = value * inv


@cuda.jit
def derivative_x_order2(out, state, spacing):
    i, j = cuda.grid(2)
    nx, ny, nf = state.shape
    if i >= nx or j >= ny:
        return
    for field in range(nf):
        if i == 0:
            value = state[1, j, field] - state[0, j, field]
        elif i == nx - 1:
            value = state[i, j, field] - state[i - 1, j, field]
        else:
            value = 0.5 * (state[i + 1, j, field] - state[i - 1, j, field])
        out[i, j, field] = value / spacing


@cuda.jit
def derivative_y_order2(out, state, spacing):
    i, j = cuda.grid(2)
    nx, ny, nf = state.shape
    if i >= nx or j >= ny:
        return
    for field in range(nf):
        if j == 0:
            value = state[i, 1, field] - state[i, 0, field]
        elif j == ny - 1:
            value = state[i, j, field] - state[i, j - 1, field]
        else:
            value = 0.5 * (state[i, j + 1, field] - state[i, j - 1, field])
        out[i, j, field] = value / spacing


@cuda.jit
def assemble_mode_ii(rate, dx_state, dy_state, rho, twomulam, mu):
    i, j = cuda.grid(2)
    nx, ny, _ = rate.shape
    if i >= nx or j >= ny:
        return
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu
    rate[i, j, 0] = inv_rho * (dx_state[i, j, 2] + dy_state[i, j, 4])
    rate[i, j, 1] = inv_rho * (dx_state[i, j, 4] + dy_state[i, j, 3])
    rate[i, j, 2] = twomulam * dx_state[i, j, 0] + lam * dy_state[i, j, 1]
    rate[i, j, 3] = twomulam * dy_state[i, j, 1] + lam * dx_state[i, j, 0]
    rate[i, j, 4] = mu * (dy_state[i, j, 0] + dx_state[i, j, 1])


@cuda.jit
def assemble_mode_iii(rate, dx_state, dy_state, rho, mu):
    i, j = cuda.grid(2)
    nx, ny, _ = rate.shape
    if i >= nx or j >= ny:
        return
    rate[i, j, 0] = (dx_state[i, j, 1] + dy_state[i, j, 2]) / rho
    rate[i, j, 1] = mu * dx_state[i, j, 0]
    rate[i, j, 2] = mu * dy_state[i, j, 0]


@cuda.jit
def apply_pml_aux(
        dx_state, dy_state, aux, aux_rate, sigma_x, sigma_y):
    i, j = cuda.grid(2)
    nx, ny, nf = dx_state.shape
    if i >= nx or j >= ny:
        return
    sx = sigma_x[i]
    sy = sigma_y[j]
    for field in range(nf):
        ax = aux[i, j, field]
        ay = aux[i, j, nf + field]
        dx = dx_state[i, j, field]
        dy = dy_state[i, j, field]
        aux_rate[i, j, field] = -sx * (ax + dx)
        aux_rate[i, j, nf + field] = -sy * (ay + dy)
        dx_state[i, j, field] = dx + ax
        dy_state[i, j, field] = dy + ay


@cuda.jit
def apply_pml_aux_paired(
        dpx, dmx, dpy, dmy, aux, aux_rate, sigma_x, sigma_y):
    i, j = cuda.grid(2)
    nx, ny, nf = dpx.shape
    if i >= nx or j >= ny:
        return
    sx = sigma_x[i]
    sy = sigma_y[j]
    for field in range(nf):
        cx = 0.5 * (dpx[i, j, field] + dmx[i, j, field])
        qx = 0.5 * (dpx[i, j, field] - dmx[i, j, field])
        cy = 0.5 * (dpy[i, j, field] + dmy[i, j, field])
        qy = 0.5 * (dpy[i, j, field] - dmy[i, j, field])
        ax = aux[i, j, field]
        ay = aux[i, j, nf + field]
        aux_rate[i, j, field] = -sx * (ax + cx)
        aux_rate[i, j, nf + field] = -sy * (ay + cy)
        dpx[i, j, field] = cx + ax + qx
        dmx[i, j, field] = cx + ax - qx
        dpy[i, j, field] = cy + ay + qy
        dmy[i, j, field] = cy + ay - qy


@cuda.jit
def apply_q_memory_mode_ii(
        rate, q, q_rate, mechanism_ids,
        tau_p, weight_p, tau_s, weight_s, n_mech, storage_code):
    i, j = cuda.grid(2)
    if i >= rate.shape[0] or j >= rate.shape[1]:
        return
    stress_xx = rate[i, j, 2]
    stress_yy = rate[i, j, 3]
    stress_xy = rate[i, j, 4]
    memory_xx = 0.0
    memory_yy = 0.0
    memory_xy = 0.0
    if storage_code == 1:
        mechanism = mechanism_ids[i, j]
        scale = float(n_mech)
        q_rate[i, j, 0, 0] = (
            scale * weight_p[mechanism] * stress_xx - q[i, j, 0, 0]
        ) / tau_p[mechanism]
        q_rate[i, j, 0, 1] = (
            scale * weight_p[mechanism] * stress_yy - q[i, j, 0, 1]
        ) / tau_p[mechanism]
        q_rate[i, j, 0, 2] = (
            scale * weight_s[mechanism] * stress_xy - q[i, j, 0, 2]
        ) / tau_s[mechanism]
        memory_xx = q[i, j, 0, 0]
        memory_yy = q[i, j, 0, 1]
        memory_xy = q[i, j, 0, 2]
    else:
        for mechanism in range(n_mech):
            q_rate[i, j, mechanism, 0] = (
                weight_p[mechanism] * stress_xx
                - q[i, j, mechanism, 0]
            ) / tau_p[mechanism]
            q_rate[i, j, mechanism, 1] = (
                weight_p[mechanism] * stress_yy
                - q[i, j, mechanism, 1]
            ) / tau_p[mechanism]
            q_rate[i, j, mechanism, 2] = (
                weight_s[mechanism] * stress_xy
                - q[i, j, mechanism, 2]
            ) / tau_s[mechanism]
            memory_xx += q[i, j, mechanism, 0]
            memory_yy += q[i, j, mechanism, 1]
            memory_xy += q[i, j, mechanism, 2]
    rate[i, j, 2] = stress_xx - memory_xx
    rate[i, j, 3] = stress_yy - memory_yy
    rate[i, j, 4] = stress_xy - memory_xy


@cuda.jit
def assemble_mode_ii_paired(
        rate, dpx, dmx, dpy, dmy, rho, twomulam, mu):
    i, j = cuda.grid(2)
    nx, ny, _ = rate.shape
    if i >= nx or j >= ny:
        return
    inv_rho = 1.0 / rho
    lam = twomulam - 2.0 * mu
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    lam_over_zp = lam / zp
    vx_x = 0.5 * (dpx[i, j, 0] + dmx[i, j, 0])
    vy_x = 0.5 * (dpx[i, j, 1] + dmx[i, j, 1])
    sxx_x = 0.5 * (dpx[i, j, 2] + dmx[i, j, 2])
    sxy_x = 0.5 * (dpx[i, j, 4] + dmx[i, j, 4])
    vx_y = 0.5 * (dpy[i, j, 0] + dmy[i, j, 0])
    vy_y = 0.5 * (dpy[i, j, 1] + dmy[i, j, 1])
    syy_y = 0.5 * (dpy[i, j, 3] + dmy[i, j, 3])
    sxy_y = 0.5 * (dpy[i, j, 4] + dmy[i, j, 4])
    vx_dx = 0.5 * (dpx[i, j, 0] - dmx[i, j, 0])
    vy_dx = 0.5 * (dpx[i, j, 1] - dmx[i, j, 1])
    sxx_dx = 0.5 * (dpx[i, j, 2] - dmx[i, j, 2])
    sxy_dx = 0.5 * (dpx[i, j, 4] - dmx[i, j, 4])
    vx_dy = 0.5 * (dpy[i, j, 0] - dmy[i, j, 0])
    vy_dy = 0.5 * (dpy[i, j, 1] - dmy[i, j, 1])
    syy_dy = 0.5 * (dpy[i, j, 3] - dmy[i, j, 3])
    sxy_dy = 0.5 * (dpy[i, j, 4] - dmy[i, j, 4])
    rate[i, j, 0] = inv_rho * (sxx_x + sxy_y) + cp * vx_dx + cs * vx_dy
    rate[i, j, 1] = inv_rho * (sxy_x + syy_y) + cs * vy_dx + cp * vy_dy
    rate[i, j, 2] = (
        twomulam * vx_x + lam * vy_y
        + cp * sxx_dx + lam_over_zp * syy_dy)
    rate[i, j, 3] = (
        twomulam * vy_y + lam * vx_x
        + lam_over_zp * sxx_dx + cp * syy_dy)
    rate[i, j, 4] = (
        mu * (vy_x + vx_y) + cs * sxy_dx + cs * sxy_dy)


@cuda.jit
def assemble_mode_iii_paired(rate, dpx, dmx, dpy, dmy, rho, mu):
    i, j = cuda.grid(2)
    nx, ny, _ = rate.shape
    if i >= nx or j >= ny:
        return
    cs = math.sqrt(mu / rho)
    vz_x = 0.5 * (dpx[i, j, 0] + dmx[i, j, 0])
    sxz_x = 0.5 * (dpx[i, j, 1] + dmx[i, j, 1])
    syz_y = 0.5 * (dpy[i, j, 2] + dmy[i, j, 2])
    vz_y = 0.5 * (dpy[i, j, 0] + dmy[i, j, 0])
    vz_dx = 0.5 * (dpx[i, j, 0] - dmx[i, j, 0])
    sxz_dx = 0.5 * (dpx[i, j, 1] - dmx[i, j, 1])
    vz_dy = 0.5 * (dpy[i, j, 0] - dmy[i, j, 0])
    syz_dy = 0.5 * (dpy[i, j, 2] - dmy[i, j, 2])
    rate[i, j, 0] = (sxz_x + syz_y) / rho + cs * (vz_dx + vz_dy)
    rate[i, j, 1] = mu * vz_x + cs * sxz_dx
    rate[i, j, 2] = mu * vz_y + cs * syz_dy


@cuda.jit
def boundary_x_left_mode_ii(rate, state, rho, twomulam, mu, hx, reflection):
    j = cuda.grid(1)
    if j >= state.shape[1]:
        return
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    vx, vy = state[0, j, 0], state[0, j, 1]
    sxx, sxy = state[0, j, 2], state[0, j, 4]
    sat_x = 0.5 * (zp * vx - sxx) - reflection * 0.5 * (zp * vx + sxx)
    sat_y = 0.5 * (zs * vy - sxy) - reflection * 0.5 * (zs * vy + sxy)
    inv_h = 1.0 / hx
    rate[0, j, 0] -= inv_h / rho * sat_x
    rate[0, j, 1] -= inv_h / rho * sat_y
    rate[0, j, 2] += inv_h * twomulam / zp * sat_x
    rate[0, j, 3] += inv_h * lam / zp * sat_x
    rate[0, j, 4] += inv_h * mu / zs * sat_y


@cuda.jit
def boundary_x_right_mode_ii(rate, state, rho, twomulam, mu, hx, reflection):
    j = cuda.grid(1)
    if j >= state.shape[1]:
        return
    i = state.shape[0] - 1
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    vx, vy = state[i, j, 0], state[i, j, 1]
    sxx, sxy = state[i, j, 2], state[i, j, 4]
    sat_x = 0.5 * (zp * vx + sxx) - reflection * 0.5 * (zp * vx - sxx)
    sat_y = 0.5 * (zs * vy + sxy) - reflection * 0.5 * (zs * vy - sxy)
    inv_h = 1.0 / hx
    rate[i, j, 0] -= inv_h / rho * sat_x
    rate[i, j, 1] -= inv_h / rho * sat_y
    rate[i, j, 2] -= inv_h * twomulam / zp * sat_x
    rate[i, j, 3] -= inv_h * lam / zp * sat_x
    rate[i, j, 4] -= inv_h * mu / zs * sat_y


@cuda.jit
def boundary_y_mode_ii(rate, state, rho, twomulam, mu, hy, reflection, upper):
    i = cuda.grid(1)
    if i >= state.shape[0]:
        return
    j = state.shape[1] - 1 if upper else 0
    sign = 1.0 if upper else -1.0
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    vx, vy = state[i, j, 0], state[i, j, 1]
    syy, sxy = state[i, j, 3], state[i, j, 4]
    incoming_x = 0.5 * (zs * vx + sign * sxy)
    outgoing_x = 0.5 * (zs * vx - sign * sxy)
    incoming_y = 0.5 * (zp * vy + sign * syy)
    outgoing_y = 0.5 * (zp * vy - sign * syy)
    sat_x = incoming_x - reflection * outgoing_x
    sat_y = incoming_y - reflection * outgoing_y
    inv_h = 1.0 / hy
    rate[i, j, 0] -= inv_h / rho * sat_x
    rate[i, j, 1] -= inv_h / rho * sat_y
    rate[i, j, 2] -= sign * inv_h * lam / zp * sat_y
    rate[i, j, 3] -= sign * inv_h * twomulam / zp * sat_y
    rate[i, j, 4] -= sign * inv_h * mu / zs * sat_x


@cuda.jit
def boundary_x_mode_iii(rate, state, rho, mu, hx, reflection, right):
    j = cuda.grid(1)
    if j >= state.shape[1]:
        return
    i = state.shape[0] - 1 if right else 0
    sign = 1.0 if right else -1.0
    zs = rho * math.sqrt(mu / rho)
    vz = state[i, j, 0]
    sxz = state[i, j, 1]
    sat = 0.5 * (zs * vz + sign * sxz) - reflection * 0.5 * (
        zs * vz - sign * sxz)
    rate[i, j, 0] -= sat / (hx * rho)
    rate[i, j, 1] -= sign * mu * sat / (hx * zs)


@cuda.jit
def boundary_y_mode_iii(rate, state, rho, mu, hy, reflection, upper):
    i = cuda.grid(1)
    if i >= state.shape[0]:
        return
    j = state.shape[1] - 1 if upper else 0
    sign = 1.0 if upper else -1.0
    zs = rho * math.sqrt(mu / rho)
    vz = state[i, j, 0]
    syz = state[i, j, 2]
    sat = 0.5 * (zs * vz + sign * syz) - reflection * 0.5 * (
        zs * vz - sign * syz)
    rate[i, j, 0] -= sat / (hy * rho)
    rate[i, j, 2] -= sign * mu * sat / (hy * zs)


@cuda.jit
def locked_interface_mode_ii(
        rate_l, rate_r, state_l, state_r, friction, fault_output,
        rho, twomulam, mu, hx_l, hx_r):
    j = cuda.grid(1)
    if j >= state_l.shape[1]:
        return
    il = state_l.shape[0] - 1
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    inv_h_l = 1.0 / hx_l
    inv_h_r = 1.0 / hx_r

    vx_l, vy_l = state_l[il, j, 0], state_l[il, j, 1]
    vx_r, vy_r = state_r[0, j, 0], state_r[0, j, 1]
    tx_l, ty_l = state_l[il, j, 2], state_l[il, j, 4]
    tx_r, ty_r = state_r[0, j, 2], state_r[0, j, 4]

    q_mx = zp * vx_l - tx_l
    p_px = zp * vx_r + tx_r
    tx_hat = 0.5 * (p_px - q_mx)
    vx_m = (p_px - tx_hat) / zp
    vx_p = (q_mx + tx_hat) / zp

    q_sy = zs * vy_l - ty_l
    p_py = zs * vy_r + ty_r
    ty_hat = 0.5 * (p_py - q_sy)
    vy_m = (p_py - ty_hat) / zs
    vy_p = (q_sy + ty_hat) / zs

    dp_l = 0.5 * (zp * vx_l + tx_l) - 0.5 * (zp * vx_m + tx_hat)
    ds_l = 0.5 * (zs * vy_l + ty_l) - 0.5 * (zs * vy_m + ty_hat)
    rate_l[il, j, 0] -= inv_h_l / rho * dp_l
    rate_l[il, j, 1] -= inv_h_l / rho * ds_l
    rate_l[il, j, 2] -= inv_h_l * twomulam / zp * dp_l
    rate_l[il, j, 3] -= inv_h_l * lam / zp * dp_l
    rate_l[il, j, 4] -= inv_h_l * mu / zs * ds_l

    dp_r = 0.5 * (zp * vx_r - tx_r) - 0.5 * (zp * vx_p - tx_hat)
    ds_r = 0.5 * (zs * vy_r - ty_r) - 0.5 * (zs * vy_p - ty_hat)
    rate_r[0, j, 0] -= inv_h_r / rho * dp_r
    rate_r[0, j, 1] -= inv_h_r / rho * ds_r
    rate_r[0, j, 2] += inv_h_r * twomulam / zp * dp_r
    rate_r[0, j, 3] += inv_h_r * lam / zp * dp_r
    rate_r[0, j, 4] += inv_h_r * mu / zs * ds_r
    fault_output[j, 0] = math.fabs(vx_p - vx_m)
    fault_output[j, 1] = math.fabs(vy_p - vy_m)
    fault_output[j, 2] = tx_hat + friction[8, j]
    fault_output[j, 3] = ty_hat + friction[2, j]


@cuda.jit
def locked_interface_mode_iii(
        rate_l, rate_r, state_l, state_r, friction, fault_output,
        rho, mu, hx_l, hx_r):
    j = cuda.grid(1)
    if j >= state_l.shape[1]:
        return
    il = state_l.shape[0] - 1
    zs = rho * math.sqrt(mu / rho)
    vz_l, vz_r = state_l[il, j, 0], state_r[0, j, 0]
    tz_l, tz_r = state_l[il, j, 1], state_r[0, j, 1]
    q = zs * vz_l - tz_l
    p = zs * vz_r + tz_r
    traction = 0.5 * (p - q)
    vz_m = (p - traction) / zs
    vz_p = (q + traction) / zs
    ds_l = 0.5 * (zs * vz_l + tz_l) - 0.5 * (zs * vz_m + traction)
    ds_r = 0.5 * (zs * vz_r - tz_r) - 0.5 * (zs * vz_p - traction)
    rate_l[il, j, 0] -= ds_l / (hx_l * rho)
    rate_l[il, j, 1] -= mu * ds_l / (hx_l * zs)
    rate_r[0, j, 0] -= ds_r / (hx_r * rho)
    rate_r[0, j, 1] += mu * ds_r / (hx_r * zs)
    fault_output[j, 0] = 0.0
    fault_output[j, 1] = math.fabs(vz_p - vz_m)
    fault_output[j, 2] = friction[8, j]
    fault_output[j, 3] = traction + friction[2, j]


@cuda.jit(device=True)
def _rs_asinh_term(velocity, psi, v0, a):
    if velocity <= 0.0:
        return 0.0
    log_arg = math.log(0.5 * velocity / v0) + psi / a
    if log_arg > 40.0:
        return math.log(velocity / v0) + psi / a
    if log_arg < -40.0:
        return math.exp(log_arg)
    return math.asinh(math.exp(log_arg))


@cuda.jit(device=True)
def _rs_slip_rate(phi, eta, sigma_n, psi, v0, a):
    lower = 0.0
    upper = phi / eta
    if upper < 0.0:
        upper = 0.0
    for _ in range(64):
        velocity = 0.5 * (lower + upper)
        residual = (
            velocity
            + a * sigma_n / eta * _rs_asinh_term(
                velocity, psi, v0, a)
            - phi / eta)
        if residual > 0.0:
            upper = velocity
        else:
            lower = velocity
    return 0.5 * (lower + upper)


@cuda.jit
def dynamic_interface(
        rate_l, rate_r, state_l, state_r,
        slip, psi, slip_rate, psi_rate,
        friction, normal_prestress, fault_output, fault_y,
        time, y0, rho, twomulam, mu, hx_l, hx_r,
        mode, fric_flag, nucleation_flag,
        nucleation_radius, nucleation_stress, nucleation_rise_time):
    j = cuda.grid(1)
    if j >= state_l.shape[1]:
        return
    cp = math.sqrt(twomulam / rho)
    cs = math.sqrt(mu / rho)
    zp = rho * cp
    zs = rho * cs
    lam = twomulam - 2.0 * mu
    left_i = state_l.shape[0] - 1
    if mode == 2:
        vx_l = state_l[left_i, j, 0]
        vx_r = state_r[0, j, 0]
        vy_l = state_l[left_i, j, 1]
        vy_r = state_r[0, j, 1]
        tx_l = state_l[left_i, j, 2]
        tx_r = state_r[0, j, 2]
        ty_l = state_l[left_i, j, 4]
        ty_r = state_r[0, j, 4]
        q_mx = zp * vx_l - tx_l
        p_px = zp * vx_r + tx_r
        tx_hat = 0.5 * (p_px - q_mx)
        vx_m = (p_px - tx_hat) / zp
        vx_p = (q_mx + tx_hat) / zp
    else:
        vx_l = 0.0
        vx_r = 0.0
        vy_l = state_l[left_i, j, 0]
        vy_r = state_r[0, j, 0]
        tx_l = 0.0
        tx_r = 0.0
        ty_l = state_l[left_i, j, 1]
        ty_r = state_r[0, j, 1]
        tx_hat = 0.0
        vx_m = 0.0
        vx_p = 0.0

    sigma_n = -(tx_hat + normal_prestress[j])
    if sigma_n < 0.0:
        sigma_n = 0.0
    q_sy = zs * vy_l - ty_l
    p_py = zs * vy_r + ty_r
    phi_y = 0.5 * (p_py - q_sy)
    tau = friction[2, j]
    if fric_flag == 1:
        distance = math.fabs(fault_y[j] - y0)
        spatial = 0.0
        if distance < nucleation_radius:
            r2 = distance * distance
            radius2 = nucleation_radius * nucleation_radius
            spatial = math.exp(r2 / (r2 - radius2))
        temporal = 0.0
        if time > 0.0 and time < nucleation_rise_time:
            shifted = time - nucleation_rise_time
            temporal = math.exp(
                shifted * shifted
                / (time * (time - 2.0 * nucleation_rise_time)))
        elif time >= nucleation_rise_time:
            temporal = 1.0
        tau += (
            nucleation_stress * spatial * temporal * nucleation_flag)

    locked_traction = phi_y + tau
    eta_s = 0.5 * zs
    if fric_flag == 0:
        static = friction[9, j]
        dynamic = friction[10, j]
        dc = friction[11, j]
        capped_slip = slip[j] if slip[j] < dc else dc
        coefficient = static - (static - dynamic) * capped_slip / dc
        strength = friction[12, j] + coefficient * sigma_n
        velocity = (locked_traction - strength) / eta_s
        if velocity < 0.0:
            velocity = 0.0
    else:
        velocity = _rs_slip_rate(
            locked_traction, eta_s, sigma_n, psi[j],
            friction[7, j], friction[5, j])
    traction_hat = locked_traction - eta_s * velocity
    ty_hat = traction_hat - tau
    vy_m = (p_py - ty_hat) / zs - velocity
    vy_p = (q_sy + ty_hat) / zs + velocity

    if mode == 2:
        dp_l = (
            0.5 * (zp * vx_l + tx_l)
            - 0.5 * (zp * vx_m + tx_hat))
        rate_l[left_i, j, 0] -= dp_l / (hx_l * rho)
        rate_l[left_i, j, 2] -= twomulam * dp_l / (hx_l * zp)
        rate_l[left_i, j, 3] -= lam * dp_l / (hx_l * zp)
        dp_r = (
            0.5 * (zp * vx_r - tx_r)
            - 0.5 * (zp * vx_p - tx_hat))
        rate_r[0, j, 0] -= dp_r / (hx_r * rho)
        rate_r[0, j, 2] += twomulam * dp_r / (hx_r * zp)
        rate_r[0, j, 3] += lam * dp_r / (hx_r * zp)
        velocity_component = 1
        traction_component = 4
    else:
        velocity_component = 0
        traction_component = 1

    ds_l = (
        0.5 * (zs * vy_l + ty_l)
        - 0.5 * (zs * vy_m + ty_hat))
    rate_l[left_i, j, velocity_component] -= ds_l / (hx_l * rho)
    rate_l[left_i, j, traction_component] -= mu * ds_l / (hx_l * zs)
    ds_r = (
        0.5 * (zs * vy_r - ty_r)
        - 0.5 * (zs * vy_p - ty_hat))
    rate_r[0, j, velocity_component] -= ds_r / (hx_r * rho)
    rate_r[0, j, traction_component] += mu * ds_r / (hx_r * zs)

    relative_rate = math.fabs(vy_p - vy_m)
    slip_rate[j] = relative_rate
    b = friction[6, j]
    v0 = friction[7, j]
    l0 = friction[3, j]
    f0 = friction[4, j]
    psi_rate[j] = (
        b * v0 / l0 * math.exp(-(psi[j] - f0) / b)
        - relative_rate * b / l0)
    fault_output[j, 0] = math.fabs(vx_p - vx_m)
    fault_output[j, 1] = relative_rate
    fault_output[j, 2] = tx_hat + normal_prestress[j]
    fault_output[j, 3] = ty_hat + tau


@cuda.jit
def transform_mapped_central(
        dx, dy, dxi, deta, jacobian, x_xi, x_eta, y_xi, y_eta):
    i, j = cuda.grid(2)
    if i >= dx.shape[0] or j >= dx.shape[1]:
        return
    inv_j = 1.0 / jacobian[i, j]
    ax = y_eta[i, j] * inv_j
    bx = -y_xi[i, j] * inv_j
    ay = -x_eta[i, j] * inv_j
    by = x_xi[i, j] * inv_j
    for field in range(dx.shape[2]):
        xi = dxi[i, j, field]
        eta = deta[i, j, field]
        dx[i, j, field] = ax * xi + bx * eta
        dy[i, j, field] = ay * xi + by * eta


@cuda.jit
def transform_mapped_paired(
        dpx, dmx, dpy, dmy, xi_plus, xi_minus, eta_plus, eta_minus,
        jacobian, x_xi, x_eta, y_xi, y_eta):
    i, j = cuda.grid(2)
    if i >= dpx.shape[0] or j >= dpx.shape[1]:
        return
    inv_j = 1.0 / jacobian[i, j]
    ax = y_eta[i, j] * inv_j
    bx = -y_xi[i, j] * inv_j
    ay = -x_eta[i, j] * inv_j
    by = x_xi[i, j] * inv_j
    for field in range(dpx.shape[2]):
        xp = xi_plus[i, j, field]
        xm = xi_minus[i, j, field]
        ep = eta_plus[i, j, field]
        em = eta_minus[i, j, field]
        dpx[i, j, field] = (
            ax * (xp if ax >= 0.0 else xm)
            + bx * (ep if bx >= 0.0 else em))
        dmx[i, j, field] = (
            ax * (xm if ax >= 0.0 else xp)
            + bx * (em if bx >= 0.0 else ep))
        dpy[i, j, field] = (
            ay * (xp if ay >= 0.0 else xm)
            + by * (ep if by >= 0.0 else em))
        dmy[i, j, field] = (
            ay * (xm if ay >= 0.0 else xp)
            + by * (em if by >= 0.0 else ep))


@cuda.jit(device=True)
def _rotate_mode_ii(state, i, j, ex1, ey1, ex2, ey2):
    vx = state[i, j, 0]
    vy = state[i, j, 1]
    sxx = state[i, j, 2]
    syy = state[i, j, 3]
    sxy = state[i, j, 4]
    return (
        ex1 * vx + ey1 * vy,
        ex2 * vx + ey2 * vy,
        ex1 * ex1 * sxx + 2.0 * ex1 * ey1 * sxy + ey1 * ey1 * syy,
        ex2 * ex2 * sxx + 2.0 * ex2 * ey2 * sxy + ey2 * ey2 * syy,
        ex1 * ex2 * sxx + ey1 * ey2 * syy
        + (ex1 * ey2 + ey1 * ex2) * sxy,
    )


@cuda.jit(device=True)
def _add_rotated_mode_ii(
        rate, i, j, ex1, ey1, ex2, ey2,
        dv1, dv2, ds11, ds22, ds12):
    rate[i, j, 0] += ex1 * dv1 + ex2 * dv2
    rate[i, j, 1] += ey1 * dv1 + ey2 * dv2
    rate[i, j, 2] += (
        ex1 * ex1 * ds11 + ex2 * ex2 * ds22
        + 2.0 * ex1 * ex2 * ds12)
    rate[i, j, 3] += (
        ey1 * ey1 * ds11 + ey2 * ey2 * ds22
        + 2.0 * ey1 * ey2 * ds12)
    rate[i, j, 4] += (
        ex1 * ey1 * ds11 + ex2 * ey2 * ds22
        + (ex1 * ey2 + ex2 * ey1) * ds12)


@cuda.jit(device=True)
def _mapped_local_sat(
        rate, state, i, j, tx, ty, nx, ny, inv_h, reflection,
        rho, twomulam, mu, mode):
    if mode == 3:
        vz = state[i, j, 0]
        traction = nx * state[i, j, 1] + ny * state[i, j, 2]
        zs = math.sqrt(rho * mu)
        incoming = 0.5 * (zs * vz + traction)
        outgoing = 0.5 * (zs * vz - traction)
        sat = incoming - reflection * outgoing
        rate[i, j, 0] -= inv_h * sat / rho
        stress_rate = -inv_h * mu / zs * sat
        rate[i, j, 1] += nx * stress_rate
        rate[i, j, 2] += ny * stress_rate
        return

    ix = -nx
    iy = -ny
    vt, vi, _, sii, sti = _rotate_mode_ii(
        state, i, j, tx, ty, ix, iy)
    zp = rho * math.sqrt(twomulam / rho)
    zs = rho * math.sqrt(mu / rho)
    lam = twomulam - 2.0 * mu
    pt = 0.5 * (zs * vt - sti)
    qt = 0.5 * (zs * vt + sti)
    pi = 0.5 * (zp * vi - sii)
    qi = 0.5 * (zp * vi + sii)
    sat_t = pt - reflection * qt
    sat_i = pi - reflection * qi
    _add_rotated_mode_ii(
        rate, i, j, tx, ty, ix, iy,
        -inv_h * sat_t / rho,
        -inv_h * sat_i / rho,
        inv_h * lam / zp * sat_i,
        inv_h * twomulam / zp * sat_i,
        inv_h * mu / zs * sat_t)


@cuda.jit
def mapped_boundary_outer(
        rate, state, jacobian, x_eta, y_eta, hxi, reflection,
        rho, twomulam, mu, mode, outer_left):
    j = cuda.grid(1)
    if j >= state.shape[1]:
        return
    i = 0 if outer_left else state.shape[0] - 1
    sx = x_eta[i, j]
    sy = y_eta[i, j]
    surface_j = math.sqrt(sx * sx + sy * sy)
    tx = sx / surface_j
    ty = sy / surface_j
    if outer_left:
        nx = -ty
        ny = tx
    else:
        nx = ty
        ny = -tx
    inv_h = surface_j / (hxi * jacobian[i, j])
    _mapped_local_sat(
        rate, state, i, j, tx, ty, nx, ny, inv_h, reflection,
        rho, twomulam, mu, mode)


@cuda.jit
def mapped_boundary_y(
        rate, state, jacobian, x_xi, y_xi, heta, reflection,
        rho, twomulam, mu, mode, surface):
    i = cuda.grid(1)
    if i >= state.shape[0]:
        return
    j = 0 if surface else state.shape[1] - 1
    sx = x_xi[i, j]
    sy = y_xi[i, j]
    surface_j = math.sqrt(sx * sx + sy * sy)
    tx = sx / surface_j
    ty = sy / surface_j
    nx = ty
    ny = -tx
    if not surface:
        nx = -nx
        ny = -ny
    inv_h = surface_j / (heta * jacobian[i, j])
    _mapped_local_sat(
        rate, state, i, j, tx, ty, nx, ny, inv_h, reflection,
        rho, twomulam, mu, mode)


@cuda.jit
def mapped_interface(
        rate_l, rate_r, state_l, state_r,
        slip, psi, slip_rate, psi_rate, friction, fault_output,
        fault_coordinate, fault_nx, fault_ny, fault_tx, fault_ty,
        jacobian_l, jacobian_r, x_eta_l, y_eta_l, x_eta_r, y_eta_r,
        time, center, rho, twomulam, mu, hxi_l, hxi_r, mode, fric_flag,
        nucleation_flag, nucleation_radius, nucleation_stress,
        nucleation_rise_time):
    j = cuda.grid(1)
    if j >= state_l.shape[1]:
        return
    il = state_l.shape[0] - 1
    nxv, nyv = fault_nx[j], fault_ny[j]
    tx, ty = fault_tx[j], fault_ty[j]
    zp = rho * math.sqrt(twomulam / rho)
    zs = rho * math.sqrt(mu / rho)
    lam = twomulam - 2.0 * mu
    sj_l = math.sqrt(x_eta_l[il, j] ** 2 + y_eta_l[il, j] ** 2)
    sj_r = math.sqrt(x_eta_r[0, j] ** 2 + y_eta_r[0, j] ** 2)
    inv_h_l = sj_l / (hxi_l * jacobian_l[il, j])
    inv_h_r = sj_r / (hxi_r * jacobian_r[0, j])

    if mode == 3:
        vz_l = state_l[il, j, 0]
        vz_r = state_r[0, j, 0]
        tz_l = nxv * state_l[il, j, 1] + nyv * state_l[il, j, 2]
        tz_r = nxv * state_r[0, j, 1] + nyv * state_r[0, j, 2]
        q = zs * vz_l - tz_l
        incoming = zs * vz_r + tz_r
        phi = 0.5 * (incoming - q)
        tau = friction[2, j]
        velocity = 0.0
        if fric_flag == 0:
            sigma = max(-friction[8, j], 0.0)
            coefficient = (
                friction[9, j]
                - (friction[9, j] - friction[10, j])
                * min(slip[j], friction[11, j]) / friction[11, j])
            strength = friction[12, j] + coefficient * sigma
            velocity = max(
                (phi + tau - strength) / (0.5 * zs), 0.0)
        elif fric_flag == 1:
            velocity = _rs_slip_rate(
                phi + tau, 0.5 * zs, max(-friction[8, j], 0.0),
                psi[j], friction[7, j], friction[5, j])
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
        rate_l[il, j, 0] -= inv_h_l * dl / rho
        rate_l[il, j, 1] -= inv_h_l * nxv * mu / zs * dl
        rate_l[il, j, 2] -= inv_h_l * nyv * mu / zs * dl
        rate_r[0, j, 0] -= inv_h_r * dr / rho
        rate_r[0, j, 1] += inv_h_r * nxv * mu / zs * dr
        rate_r[0, j, 2] += inv_h_r * nyv * mu / zs * dr
        relative_rate = math.fabs(vz_hat_r - vz_hat_l)
        slip_rate[j] = relative_rate if fric_flag >= 0 else 0.0
        psi_rate[j] = 0.0
        fault_output[j, 0] = 0.0
        fault_output[j, 1] = relative_rate
        fault_output[j, 2] = 0.0
        fault_output[j, 3] = tz_hat + tau
        return

    vn_l, vt_l, snn_l, _, snt_l = _rotate_mode_ii(
        state_l, il, j, nxv, nyv, tx, ty)
    vn_r, vt_r, snn_r, _, snt_r = _rotate_mode_ii(
        state_r, 0, j, nxv, nyv, tx, ty)
    qn = zp * vn_l - snn_l
    pn = zp * vn_r + snn_r
    snn_hat = 0.5 * (pn - qn)
    vn_hat_l = (pn - snn_hat) / zp
    vn_hat_r = (qn + snn_hat) / zp
    sigma_n = max(-(snn_hat + friction[8, j]), 0.0)
    qt = zs * vt_l - snt_l
    pt = zs * vt_r + snt_r
    phi_t = 0.5 * (pt - qt)
    tau = friction[2, j]
    if fric_flag == 1:
        distance = math.fabs(fault_coordinate[j] - center)
        spatial = 0.0
        if distance < nucleation_radius:
            r2 = distance * distance
            rr = nucleation_radius * nucleation_radius
            spatial = math.exp(r2 / (r2 - rr))
        temporal = 0.0
        if 0.0 < time < nucleation_rise_time:
            shifted = time - nucleation_rise_time
            temporal = math.exp(
                shifted * shifted
                / (time * (time - 2.0 * nucleation_rise_time)))
        elif time >= nucleation_rise_time:
            temporal = 1.0
        tau += nucleation_stress * spatial * temporal * nucleation_flag
    velocity = 0.0
    if fric_flag == 0:
        coefficient = (
            friction[9, j]
            - (friction[9, j] - friction[10, j])
            * min(slip[j], friction[11, j]) / friction[11, j])
        strength = friction[12, j] + coefficient * sigma_n
        velocity = max(
            (phi_t + tau - strength) / (0.5 * zs), 0.0)
    elif fric_flag == 1:
        velocity = _rs_slip_rate(
            phi_t + tau, 0.5 * zs, sigma_n, psi[j],
            friction[7, j], friction[5, j])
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
    _add_rotated_mode_ii(
        rate_l, il, j, nxv, nyv, tx, ty,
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
    _add_rotated_mode_ii(
        rate_r, 0, j, nxv, nyv, tx, ty,
        -inv_h_r * dn_r / rho, -inv_h_r * dt_r / rho,
        inv_h_r * twomulam / zp * dn_r,
        inv_h_r * lam / zp * dn_r,
        inv_h_r * mu / zs * dt_r)
    relative_rate = math.fabs(vt_hat_r - vt_hat_l)
    if fric_flag >= 0:
        slip_rate[j] = relative_rate
        b = friction[6, j]
        psi_rate[j] = (
            b * friction[7, j] / friction[3, j]
            * math.exp(-(psi[j] - friction[4, j]) / b)
            - relative_rate * b / friction[3, j])
    else:
        slip_rate[j] = 0.0
        psi_rate[j] = 0.0
    fault_output[j, 0] = math.fabs(vn_hat_r - vn_hat_l)
    fault_output[j, 1] = relative_rate
    fault_output[j, 2] = snn_hat + friction[8, j]
    fault_output[j, 3] = snt_hat + tau


@cuda.jit
def inject_mapped_gaussian_source(
        rate, x, y, time, x0, y0, t0, duration, moment,
        source_vector, sigma, source_type_flag):
    i, j = cuda.grid(2)
    if i >= rate.shape[0] or j >= rate.shape[1] or moment == 0.0:
        return
    if source_type_flag == 1:
        temporal = 0.0
        if math.fabs(time - t0) <= 0.5 * duration:
            temporal = (
                (1.0 / duration)
                * (1.0 + math.cos(
                    2.0 * math.pi * (time - t0) / duration)))
        temporal_norm = 1.0
    else:
        temporal = math.exp(
            -((time - t0) ** 2) / (2.0 * duration * duration))
        temporal_norm = (
            1.0 / math.sqrt(2.0 * math.pi * duration * duration))
    r2 = (x[i, j] - x0) ** 2 + (y[i, j] - y0) ** 2
    spatial = math.exp(-0.5 * r2 / (sigma * sigma))
    spatial_norm = 1.0 / (2.0 * math.pi * sigma * sigma)
    value = (
        moment * spatial_norm * spatial * temporal_norm * temporal)
    for field in range(rate.shape[2]):
        rate[i, j, field] += source_vector[field] * value


@cuda.jit
def inject_gaussian_source(
        rate, time, x_min, x0, y0, t0, duration, moment, source_vector,
        dx, dy, source_type_flag):
    i, j = cuda.grid(2)
    nx, ny, nf = rate.shape
    if i >= nx or j >= ny or moment == 0.0:
        return
    sigma_x = 2.0 * dx
    sigma_y = 2.0 * dy
    x = x_min + i * dx
    y = j * dy
    gx = math.exp(-((x - x0) ** 2) / (2.0 * sigma_x * sigma_x))
    gy = math.exp(-((y - y0) ** 2) / (2.0 * sigma_y * sigma_y))
    if source_type_flag == 1:
        temporal = 0.0
        if math.fabs(time - t0) <= 0.5 * duration:
            temporal = (
                (1.0 / duration)
                * (1.0 + math.cos(
                    2.0 * math.pi * (time - t0) / duration)))
        temporal_norm = 1.0
    else:
        temporal = math.exp(
            -((time - t0) ** 2) / (2.0 * duration * duration))
        temporal_norm = (
            1.0 / math.sqrt(2.0 * math.pi * duration * duration))
    spatial_norm = (
        1.0 / math.sqrt(2.0 * math.pi * sigma_x * sigma_x)
        * 1.0 / math.sqrt(2.0 * math.pi * sigma_y * sigma_y))
    value = (
        moment * spatial_norm * gx * gy * temporal_norm * temporal)
    for field in range(nf):
        rate[i, j, field] += source_vector[field] * value


@cuda.jit
def update_thermal_normal_prestress(normal_prestress, total_normal, pressure):
    j = cuda.grid(1)
    if j >= normal_prestress.shape[0]:
        return
    effective = total_normal[j] - pressure[j, 0]
    if effective < 0.1:
        effective = 0.1
    normal_prestress[j] = -effective


@cuda.jit(device=True)
def _log_sinh_positive(value):
    if value > 40.0:
        return value - math.log(2.0)
    if value < 1.0e-12:
        return math.log(value)
    return math.log(math.sinh(value))


@cuda.jit
def thermal_rates(
        temperature_rate, pressure_rate, temperature, pressure,
        fault_output, psi, psi_rate, friction, vw, gaussian,
        alpha_th, alpha_hy, pressurization, dz):
    j, k = cuda.grid(2)
    if j >= temperature.shape[0] or k >= temperature.shape[1]:
        return
    velocity = fault_output[j, 1]
    if k == 0:
        velocity_eval = max(velocity, 1.0e-30)
        a = friction[5, j]
        b = friction[6, j]
        f0 = friction[4, j]
        v0 = friction[7, j]
        length = friction[3, j]
        fw = friction[9, j]
        f_lv = f0 - (b - a) * math.log(velocity_eval / v0)
        ratio = velocity_eval / vw[j]
        f_ss = fw + (f_lv - fw) / ((1.0 + ratio**8) ** 0.125)
        psi_ss = a * (
            math.log(2.0 * v0 / velocity_eval)
            + _log_sinh_positive(f_ss / a))
        psi_rate[j] = -(velocity / length) * (psi[j] - psi_ss)
    if k == temperature.shape[1] - 1:
        temperature_rate[j, k] = 0.0
        pressure_rate[j, k] = 0.0
        return
    inv_dz2 = 1.0 / (dz * dz)
    if k == 0:
        t_second = 2.0 * (
            temperature[j, 1] - temperature[j, 0]) * inv_dz2
        p_second = 2.0 * (
            pressure[j, 1] - pressure[j, 0]) * inv_dz2
    else:
        t_second = (
            temperature[j, k + 1] - 2.0 * temperature[j, k]
            + temperature[j, k - 1]) * inv_dz2
        p_second = (
            pressure[j, k + 1] - 2.0 * pressure[j, k]
            + pressure[j, k - 1]) * inv_dz2
    heat_rate = math.fabs(fault_output[j, 3] * velocity)
    t_rate = alpha_th * t_second + heat_rate * gaussian[k]
    temperature_rate[j, k] = t_rate
    pressure_rate[j, k] = alpha_hy * p_second + pressurization * t_rate


@cuda.jit
def build_stage_scalar_2d(stage, state, rate, scale):
    i, j = cuda.grid(2)
    if i < state.shape[0] and j < state.shape[1]:
        stage[i, j] = state[i, j] + scale * rate[i, j]


@cuda.jit
def set_scaled_scalar_2d(accumulator, rate, scale):
    i, j = cuda.grid(2)
    if i < rate.shape[0] and j < rate.shape[1]:
        accumulator[i, j] = scale * rate[i, j]


@cuda.jit
def add_scaled_scalar_2d(accumulator, rate, scale):
    i, j = cuda.grid(2)
    if i < rate.shape[0] and j < rate.shape[1]:
        accumulator[i, j] += scale * rate[i, j]


@cuda.jit
def finalize_rk_scalar_2d(state, accumulator, dt):
    i, j = cuda.grid(2)
    if i < state.shape[0] and j < state.shape[1]:
        state[i, j] += dt / 6.0 * accumulator[i, j]


@cuda.jit
def build_stage(stage, state, rate, scale):
    i, j = cuda.grid(2)
    if i >= state.shape[0] or j >= state.shape[1]:
        return
    for field in range(state.shape[2]):
        stage[i, j, field] = state[i, j, field] + scale * rate[i, j, field]


@cuda.jit
def set_scaled(accumulator, rate, scale):
    i, j = cuda.grid(2)
    if i >= rate.shape[0] or j >= rate.shape[1]:
        return
    for field in range(rate.shape[2]):
        accumulator[i, j, field] = scale * rate[i, j, field]


@cuda.jit
def add_scaled(accumulator, rate, scale):
    i, j = cuda.grid(2)
    if i >= rate.shape[0] or j >= rate.shape[1]:
        return
    for field in range(rate.shape[2]):
        accumulator[i, j, field] += scale * rate[i, j, field]


@cuda.jit
def finalize_rk(state, accumulator, dt):
    i, j = cuda.grid(2)
    if i >= state.shape[0] or j >= state.shape[1]:
        return
    scale = dt / 6.0
    for field in range(state.shape[2]):
        state[i, j, field] += scale * accumulator[i, j, field]


@cuda.jit
def build_stage_q(stage, state, rate, scale):
    i, j = cuda.grid(2)
    if i >= state.shape[0] or j >= state.shape[1]:
        return
    for mechanism in range(state.shape[2]):
        for component in range(state.shape[3]):
            stage[i, j, mechanism, component] = (
                state[i, j, mechanism, component]
                + scale * rate[i, j, mechanism, component])


@cuda.jit
def set_scaled_q(accumulator, rate, scale):
    i, j = cuda.grid(2)
    if i >= rate.shape[0] or j >= rate.shape[1]:
        return
    for mechanism in range(rate.shape[2]):
        for component in range(rate.shape[3]):
            accumulator[i, j, mechanism, component] = (
                scale * rate[i, j, mechanism, component])


@cuda.jit
def add_scaled_q(accumulator, rate, scale):
    i, j = cuda.grid(2)
    if i >= rate.shape[0] or j >= rate.shape[1]:
        return
    for mechanism in range(rate.shape[2]):
        for component in range(rate.shape[3]):
            accumulator[i, j, mechanism, component] += (
                scale * rate[i, j, mechanism, component])


@cuda.jit
def finalize_rk_q(state, accumulator, dt):
    i, j = cuda.grid(2)
    if i >= state.shape[0] or j >= state.shape[1]:
        return
    scale = dt / 6.0
    for mechanism in range(state.shape[2]):
        for component in range(state.shape[3]):
            state[i, j, mechanism, component] += (
                scale * accumulator[i, j, mechanism, component])


@cuda.jit
def build_stage_1d(stage, state, rate, scale):
    index = cuda.grid(1)
    if index < state.shape[0]:
        stage[index] = state[index] + scale * rate[index]


@cuda.jit
def set_scaled_1d(accumulator, rate, scale):
    index = cuda.grid(1)
    if index < rate.shape[0]:
        accumulator[index] = scale * rate[index]


@cuda.jit
def add_scaled_1d(accumulator, rate, scale):
    index = cuda.grid(1)
    if index < rate.shape[0]:
        accumulator[index] += scale * rate[index]


@cuda.jit
def finalize_rk_1d(state, accumulator, dt):
    index = cuda.grid(1)
    if index < state.shape[0]:
        state[index] += dt / 6.0 * accumulator[index]


@cuda.jit
def sample_stations(
        history, sample_index, state_l, state_r, sides, indices_i, indices_j,
        i0, j0, i1, j1, wx, wy, interpolation):
    station = cuda.grid(1)
    if station >= sides.shape[0]:
        return
    for field in range(history.shape[2]):
        if interpolation == 0:
            if sides[station] == 0:
                value = state_l[
                    indices_i[station], indices_j[station], field]
            else:
                value = state_r[
                    indices_i[station], indices_j[station], field]
        else:
            px = wx[station]
            py = wy[station]
            if sides[station] == 0:
                value = (
                    (1.0 - px) * (1.0 - py)
                    * state_l[i0[station], j0[station], field]
                    + px * (1.0 - py)
                    * state_l[i1[station], j0[station], field]
                    + (1.0 - px) * py
                    * state_l[i0[station], j1[station], field]
                    + px * py
                    * state_l[i1[station], j1[station], field])
            else:
                value = (
                    (1.0 - px) * (1.0 - py)
                    * state_r[i0[station], j0[station], field]
                    + px * (1.0 - py)
                    * state_r[i1[station], j0[station], field]
                    + (1.0 - px) * py
                    * state_r[i0[station], j1[station], field]
                    + px * py
                    * state_r[i1[station], j1[station], field])
        history[station, sample_index, field] = value


@cuda.jit
def sample_fault(history, sample_index, fault_output, slip, psi):
    point = cuda.grid(1)
    if point >= slip.shape[0]:
        return
    for field in range(4):
        history[point, sample_index, field] = fault_output[point, field]
    history[point, sample_index, 4] = slip[point]
    history[point, sample_index, 5] = psi[point]


@cuda.jit
def sample_thermal(
        history, sample_index, temperature, pressure, fault_output):
    point = cuda.grid(1)
    if point >= temperature.shape[0]:
        return
    history[point, sample_index, 0] = temperature[point, 0]
    history[point, sample_index, 1] = pressure[point, 0]
    effective = -fault_output[point, 2]
    history[point, sample_index, 2] = max(effective, 0.0)
    history[point, sample_index, 3] = math.fabs(
        fault_output[point, 3] * fault_output[point, 1])


@cuda.jit
def copy_fault_output(target, source):
    point = cuda.grid(1)
    if point >= source.shape[0]:
        return
    for field in range(source.shape[1]):
        target[point, field] = source[point, field]


def blocks_2d(shape, threads):
    return (
        (shape[0] + threads[0] - 1) // threads[0],
        (shape[1] + threads[1] - 1) // threads[1],
    )


def device_array_like(array):
    return cuda.device_array(array.shape, dtype=array.dtype)


def to_device(array):
    return cuda.to_device(np.ascontiguousarray(array))
