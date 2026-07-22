"""Thermal-pressurization model construction and TPV105 friction helpers."""

from dataclasses import dataclass

import numpy as np

THERMAL_NONE = 'none'
THERMAL_PRESSURIZATION = 'thermal_pressurization'
VALID_THERMAL_MODELS = (THERMAL_NONE, THERMAL_PRESSURIZATION)

RS_STATE_AGING = 'aging'
RS_STATE_SLIP_STRONG_WEAKENING = 'slip_strong_weakening'
VALID_RS_STATE_LAWS = (RS_STATE_AGING, RS_STATE_SLIP_STRONG_WEAKENING)

THERMAL_FAULT_FIELDS = (
    'temperature_K',
    'pore_pressure_MPa',
    'effective_normal_stress_MPa',
    'heat_rate_MW_m2',
)


@dataclass(frozen=True)
class ThermalPressurizationModel:
    enabled: bool
    z: np.ndarray
    gaussian: np.ndarray
    alpha_th: float
    alpha_hy: float
    rho_c: float
    pressurization: float
    dz: float
    initial_temperature: float
    initial_pore_pressure: float
    dt_limit: float
    memory_mib: float


def normalize_thermal_model(value):
    text = str(value).strip().lower().replace('-', '_')
    if text in ('', 'off', 'false'):
        return THERMAL_NONE
    return text


def build_model(p):
    enabled = p['fault_thermal_model'] == THERMAL_PRESSURIZATION
    if not enabled:
        empty = np.zeros(1, dtype=np.float64)
        return ThermalPressurizationModel(
            False, empty, empty, 0.0, 0.0, 1.0, 0.0, 1.0,
            0.0, 0.0, np.inf, 0.0)

    nz = int(p['tp_nz'])
    z_max = float(p['tp_z_max'])
    z = np.linspace(0.0, z_max, nz, dtype=np.float64)
    dz = float(z[1] - z[0])
    width = float(p['tp_gaussian_width'])
    gaussian = np.exp(-0.5 * (z / width) ** 2)
    gaussian /= float(p['tp_volumetric_heat_capacity']) * width * np.sqrt(2.0 * np.pi)
    max_diffusivity = max(
        float(p['tp_thermal_diffusivity']),
        float(p['tp_hydraulic_diffusivity']))
    dt_limit = 0.60 * dz * dz / max_diffusivity
    memory_mib = 2.0 * int(p['ny']) * nz * 8.0 / 1024.0**2
    return ThermalPressurizationModel(
        True,
        np.ascontiguousarray(z),
        np.ascontiguousarray(gaussian),
        float(p['tp_thermal_diffusivity']),
        float(p['tp_hydraulic_diffusivity']),
        float(p['tp_volumetric_heat_capacity']),
        float(p['tp_pressurization_coefficient']),
        dz,
        float(p['tp_initial_temperature']),
        float(p['tp_initial_pore_pressure']),
        dt_limit,
        memory_mib,
    )


def initialize_state(p, model, friction_parameters, fault_coordinate):
    """Return TP state, TPV105 Vw, total normal stress, and consistent psi."""
    ny = int(p['ny'])
    if not model.enabled:
        return (
            np.zeros((1, 1), dtype=np.float64),
            np.zeros((1, 1), dtype=np.float64),
            np.ones(1, dtype=np.float64),
            np.ones(1, dtype=np.float64),
            None,
        )

    temperature = np.full(
        (ny, model.z.size), model.initial_temperature, dtype=np.float64)
    pressure = np.full(
        (ny, model.z.size), model.initial_pore_pressure, dtype=np.float64)
    total_normal = -friction_parameters[8, :] + model.initial_pore_pressure

    coordinate = np.asarray(fault_coordinate, dtype=np.float64)
    center = float(p['rs_transition_center'])
    half_width = float(p['rs_transition_half_width'])
    transition_width = float(p['rs_transition_width'])
    box = smooth_boxcar(coordinate - center, half_width, transition_width)
    vw = (
        float(p['rs_weakening_velocity'])
        + float(p['rs_strengthening_velocity_increment']) * (1.0 - box))

    a = friction_parameters[5, :]
    tau = friction_parameters[2, :]
    sigma_eff = -friction_parameters[8, :]
    vin = float(p['Vin'])
    v0 = friction_parameters[7, :]
    psi = a * (
        np.log(2.0 * v0 / vin)
        + np.asarray([_log_sinh(value) for value in tau / (a * sigma_eff)])
    )
    return temperature, pressure, np.ascontiguousarray(vw), total_normal, psi


def smooth_boxcar(values, half_width, transition_width):
    """TPV105 smooth boxcar B(x; W, w)."""
    values = np.abs(np.asarray(values, dtype=np.float64))
    result = np.ones_like(values)
    result[values >= half_width + transition_width] = 0.0
    mask = (values > half_width) & (values < half_width + transition_width)
    distance = values[mask] - half_width
    result[mask] = 0.5 * (
        1.0
        + np.tanh(
            transition_width / distance
            + transition_width / (distance - transition_width)))
    return result


def validate_params(p):
    errors = []
    if p['fault_thermal_model'] not in VALID_THERMAL_MODELS:
        errors.append(
            f"fault_thermal_model='{p['fault_thermal_model']}' must be one of "
            f"{VALID_THERMAL_MODELS}")
    if p['rs_state_law'] not in VALID_RS_STATE_LAWS:
        errors.append(
            f"rs_state_law='{p['rs_state_law']}' must be one of "
            f"{VALID_RS_STATE_LAWS}")
    if p['fault_thermal_model'] != THERMAL_PRESSURIZATION:
        return errors

    if p['interface'] != 'dynamic_rupture':
        errors.append("thermal_pressurization requires interface=dynamic_rupture")
    if p['fric_law'] != 'RS':
        errors.append("thermal_pressurization currently requires fric_law=RS")
    if p['rs_state_law'] != RS_STATE_SLIP_STRONG_WEAKENING:
        errors.append(
            "thermal_pressurization benchmark path requires "
            "rs_state_law=slip_strong_weakening")
    if p['mode'] != 'II':
        errors.append("thermal_pressurization currently requires mode=II")
    if p['geometry'] != 'cartesian':
        errors.append("thermal_pressurization currently requires geometry=cartesian")
    if p['response'] not in ('elastic', 'constant-Q', 'frequency-Q'):
        errors.append(
            f"thermal_pressurization does not support response='{p['response']}'")
    if p['response'] in ('constant-Q', 'frequency-Q') and bool(p.get('asymmetric_x', False)):
        errors.append(
            "thermal_pressurization with Q attenuation currently requires symmetric x grids")
    for key in (
            'tp_thermal_diffusivity', 'tp_hydraulic_diffusivity',
            'tp_volumetric_heat_capacity', 'tp_pressurization_coefficient',
            'tp_gaussian_width', 'tp_z_max', 'rs_weakening_velocity',
            'rs_transition_width'):
        if float(p[key]) <= 0.0:
            errors.append(f"{key}={p[key]} must be positive")
    if int(p['tp_nz']) < 3:
        errors.append("tp_nz must be >= 3")
    if float(p['rs_fully_weakened_friction']) <= 0.0:
        errors.append("rs_fully_weakened_friction must be positive")
    return errors


def _log_sinh(value):
    value = float(value)
    if value > 40.0:
        return value - np.log(2.0)
    return float(np.log(np.sinh(value)))
