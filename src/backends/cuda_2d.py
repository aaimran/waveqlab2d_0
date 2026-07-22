"""Device-resident CUDA backend orchestration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SUPPORTED_SLICE = {}


def unsupported_features(p):
    issues = []
    for key, expected in SUPPORTED_SLICE.items():
        if p.get(key) != expected:
            issues.append(f"{key}={p.get(key)!r} (requires {expected!r})")
    if p.get("geometry") not in ("cartesian", "curvilinear"):
        issues.append("geometry must be cartesian or curvilinear")
    if p.get("precision") not in ("float32", "float64"):
        issues.append("precision must be float32 or float64")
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
            "CUDA backend does not support this configuration:\n- "
            + "\n- ".join(issues))


@dataclass
class CudaElasticPrototype:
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
    normal_prestress: object
    dynamic_interface: bool
    sigma_x_l: object
    sigma_x_r: object
    sigma_y: object
    pml_enabled: bool
    source_vector: object
    closure: object
    interior: object
    closure_rows: int
    closure_width: int
    radius: int
    paired_plus: object
    paired_minus: object
    norm_factor: float
    threads_2d: tuple[int, int]
    fault_threads: int
    station_interpolation_code: int
    mapped_geometry: object
    mapped_derivatives: object
    mapped_source_sigma: float
    thermal: object
    thermal_enabled: bool
    pinned_output_l: object
    pinned_output_r: object

    @classmethod
    def allocate(
            cls, state_l, state_r, source_vector, p, pml_state=None,
            q_model=None, fault_state=None, geometry=None,
            thermal_model=None, thermal_state=None):
        require_supported(p)
        from numba import cuda

        import q_2d as Q
        from gpu.central_coefficients import boundary_norm_factor, central_tables
        from gpu.paired_coefficients import paired_tables

        dtype = (
            np.float32 if p["precision"] == "float32" else np.float64)
        if p["fd_type"] == "central":
            closure, interior, rows, width, radius = central_tables(p["fd_order"])
            paired_plus = paired_minus = None
            norm_factor = boundary_norm_factor(p["fd_order"])
        else:
            closure = np.zeros((1, 1))
            interior = np.zeros(1)
            rows = width = 1
            radius = 0
            operators, norm_factor = paired_tables(
                p["fd_type"], p["fd_order"])
            paired_plus, paired_minus = operators
        left = cuda.to_device(np.ascontiguousarray(state_l, dtype=dtype))
        right = cuda.to_device(np.ascontiguousarray(state_r, dtype=dtype))
        if pml_state is None:
            aux_l = np.zeros((*state_l.shape[:2], 2 * state_l.shape[2]))
            aux_r = np.zeros((*state_r.shape[:2], 2 * state_r.shape[2]))
            sigma_x_l = np.zeros(state_l.shape[0])
            sigma_x_r = np.zeros(state_r.shape[0])
            sigma_y = np.zeros(state_l.shape[1])
            pml_enabled = False
        else:
            aux_l, aux_r = pml_state.aux_l, pml_state.aux_r
            sigma_x_l, sigma_x_r = pml_state.sigma_x_l, pml_state.sigma_x_r
            sigma_y = pml_state.sigma_y
            pml_enabled = bool(pml_state.enabled)
        device_aux_l = cuda.to_device(np.ascontiguousarray(aux_l, dtype=dtype))
        device_aux_r = cuda.to_device(np.ascontiguousarray(aux_r, dtype=dtype))

        def empty_like(device_array):
            return cuda.device_array(device_array.shape, dtype=device_array.dtype)

        q_enabled = bool(q_model is not None and q_model.enabled)
        if q_enabled:
            q_l = cuda.to_device(np.zeros(
                Q.q_memory_shape(p, "left"), dtype=dtype))
            q_r = cuda.to_device(np.zeros(
                Q.q_memory_shape(p, "right"), dtype=dtype))
            ids_l, ids_r = Q.build_coarse_mechanism_ids(p)
            q_id_l = cuda.to_device(np.asarray(ids_l, dtype=np.int32))
            q_id_r = cuda.to_device(np.asarray(ids_r, dtype=np.int32))
            tau_p = cuda.to_device(np.asarray(q_model.tau_p, dtype=dtype))
            weight_p = cuda.to_device(np.asarray(q_model.weight_p, dtype=dtype))
            tau_s = cuda.to_device(np.asarray(q_model.tau_s, dtype=dtype))
            weight_s = cuda.to_device(np.asarray(q_model.weight_s, dtype=dtype))
            q_storage_code = int(q_model.storage_code)
            q_n_mech = int(q_model.n_mech)
        else:
            q_l = cuda.to_device(np.zeros((1, 1, 1, 3), dtype=dtype))
            q_r = cuda.to_device(np.zeros((1, 1, 1, 3), dtype=dtype))
            q_id_l = cuda.to_device(np.zeros((1, 1), dtype=np.int32))
            q_id_r = cuda.to_device(np.zeros((1, 1), dtype=np.int32))
            tau_p = cuda.to_device(np.ones(1, dtype=dtype))
            weight_p = cuda.to_device(np.zeros(1, dtype=dtype))
            tau_s = cuda.to_device(np.ones(1, dtype=dtype))
            weight_s = cuda.to_device(np.zeros(1, dtype=dtype))
            q_storage_code = 0
            q_n_mech = 0

        dynamic_interface = p.get("interface") == "dynamic_rupture"
        if fault_state is None:
            host_slip = np.zeros(state_l.shape[1], dtype=dtype)
            host_psi = np.zeros(state_l.shape[1], dtype=dtype)
            host_friction = np.zeros((13, state_l.shape[1]), dtype=dtype)
            host_fault_output = np.zeros((state_l.shape[1], 6), dtype=dtype)
            host_fault_y = (
                np.arange(state_l.shape[1], dtype=dtype) * float(p["dy"]))
        else:
            (host_slip, host_psi, host_friction,
             host_fault_output, host_fault_y) = fault_state
        slip = cuda.to_device(np.asarray(host_slip, dtype=dtype))
        psi = cuda.to_device(np.asarray(host_psi, dtype=dtype))
        friction_parameters = cuda.to_device(
            np.ascontiguousarray(host_friction, dtype=dtype))
        fault_output = cuda.to_device(
            np.ascontiguousarray(host_fault_output, dtype=dtype))
        fault_y = cuda.to_device(np.asarray(host_fault_y, dtype=dtype))
        normal_prestress = cuda.to_device(np.asarray(
            host_friction[8], dtype=dtype))

        def device_operator(operator):
            if operator is None:
                return None
            return (
                cuda.to_device(operator[0]),
                cuda.to_device(operator[1]),
                cuda.to_device(np.ascontiguousarray(operator[2], dtype=dtype)),
                cuda.to_device(operator[3]),
                cuda.to_device(operator[4]),
                cuda.to_device(np.ascontiguousarray(operator[5], dtype=dtype)),
                cuda.to_device(np.ascontiguousarray(operator[6], dtype=dtype)),
                float(operator[7]),
                cuda.to_device(np.ascontiguousarray(operator[8], dtype=dtype)),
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
                name: cuda.to_device(np.ascontiguousarray(
                    getattr(geometry, name), dtype=dtype))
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
            temperature = cuda.to_device(np.ascontiguousarray(
                host_temperature, dtype=dtype))
            pressure = cuda.to_device(np.ascontiguousarray(
                host_pressure, dtype=dtype))
            thermal = {
                "temperature": temperature,
                "pressure": pressure,
                "temperature_stage": empty_like(temperature),
                "pressure_stage": empty_like(pressure),
                "temperature_rate": empty_like(temperature),
                "pressure_rate": empty_like(pressure),
                "temperature_accumulator": empty_like(temperature),
                "pressure_accumulator": empty_like(pressure),
                "gaussian": cuda.to_device(np.asarray(
                    thermal_model.gaussian, dtype=dtype)),
                "vw": cuda.to_device(np.asarray(host_vw, dtype=dtype)),
                "total_normal": cuda.to_device(np.asarray(
                    host_total_normal, dtype=dtype)),
                "normal_prestress": normal_prestress,
                "alpha_th": float(thermal_model.alpha_th),
                "alpha_hy": float(thermal_model.alpha_hy),
                "pressurization": float(thermal_model.pressurization),
                "dz": float(thermal_model.dz),
                "z": np.asarray(thermal_model.z, dtype=np.float32),
            }
        else:
            thermal = None

        return cls(
            left,
            right,
            empty_like(left),
            empty_like(right),
            empty_like(left),
            empty_like(right),
            empty_like(left),
            empty_like(right),
            empty_like(left),
            empty_like(left),
            empty_like(right),
            empty_like(right),
            empty_like(left),
            empty_like(left),
            empty_like(right),
            empty_like(right),
            device_aux_l,
            device_aux_r,
            empty_like(device_aux_l),
            empty_like(device_aux_r),
            empty_like(device_aux_l),
            empty_like(device_aux_r),
            empty_like(device_aux_l),
            empty_like(device_aux_r),
            q_l,
            q_r,
            empty_like(q_l),
            empty_like(q_r),
            empty_like(q_l),
            empty_like(q_r),
            empty_like(q_l),
            empty_like(q_r),
            q_id_l,
            q_id_r,
            tau_p,
            weight_p,
            tau_s,
            weight_s,
            q_enabled,
            q_storage_code,
            q_n_mech,
            slip,
            psi,
            empty_like(slip),
            empty_like(psi),
            empty_like(slip),
            empty_like(psi),
            empty_like(slip),
            empty_like(psi),
            friction_parameters,
            fault_output,
            empty_like(fault_output),
            fault_y,
            normal_prestress,
            dynamic_interface,
            cuda.to_device(np.ascontiguousarray(sigma_x_l, dtype=dtype)),
            cuda.to_device(np.ascontiguousarray(sigma_x_r, dtype=dtype)),
            cuda.to_device(np.ascontiguousarray(sigma_y, dtype=dtype)),
            pml_enabled,
            cuda.to_device(np.ascontiguousarray(source_vector, dtype=dtype)),
            cuda.to_device(np.ascontiguousarray(closure, dtype=dtype)),
            cuda.to_device(np.ascontiguousarray(interior, dtype=dtype)),
            rows,
            width,
            radius,
            device_operator(paired_plus),
            device_operator(paired_minus),
            norm_factor,
            (int(p["gpu_block_x"]), int(p["gpu_block_y"])),
            int(p["gpu_fault_threads"]),
            1 if p.get("station_interpolation") == "bilinear" else 0,
            mapped_geometry,
            mapped_derivatives,
            mapped_source_sigma,
            thermal,
            thermal_enabled,
            cuda.pinned_array(state_l.shape, dtype=dtype),
            cuda.pinned_array(state_r.shape, dtype=dtype),
        )

    def _rate_curvilinear(
            self, state_l, state_r, rate_l, rate_r, time, p,
            aux_l, aux_r, aux_rate_l, aux_rate_r,
            q_l, q_r, q_rate_l, q_rate_r,
            slip, psi, slip_rate, psi_rate):
        from gpu.cuda import prototype as kernels

        blocks_l = kernels.blocks_2d(state_l.shape, self.threads_2d)
        blocks_r = kernels.blocks_2d(state_r.shape, self.threads_2d)
        paired = p["fd_type"] != "central"
        derivative_args = (
            self.closure, self.interior, self.closure_rows,
            self.closure_width, self.radius)
        sides = (
            (
                blocks_l, state_l,
                self.derivative_x_l, self.derivative_x_minus_l,
                self.derivative_y_l, self.derivative_y_minus_l,
                self.mapped_derivatives[0], "l"),
            (
                blocks_r, state_r,
                self.derivative_x_r, self.derivative_x_minus_r,
                self.derivative_y_r, self.derivative_y_minus_r,
                self.mapped_derivatives[1], "r"),
        )
        for blocks, state, dxi_p, dxi_m, deta_p, deta_m, output, suffix in sides:
            dxi = 1.0 / (state.shape[0] - 1)
            deta = 1.0 / (state.shape[1] - 1)
            if paired:
                kernels.derivative_x_paired[blocks, self.threads_2d](
                    dxi_p, state, dxi, *self.paired_plus)
                kernels.derivative_x_paired[blocks, self.threads_2d](
                    dxi_m, state, dxi, *self.paired_minus)
                kernels.derivative_y_paired[blocks, self.threads_2d](
                    deta_p, state, deta, *self.paired_plus)
                kernels.derivative_y_paired[blocks, self.threads_2d](
                    deta_m, state, deta, *self.paired_minus)
                kernels.transform_mapped_paired[
                    blocks, self.threads_2d](
                        output[0], output[1], output[2], output[3],
                        dxi_p, dxi_m, deta_p, deta_m,
                        self.mapped_geometry[f"J_{suffix}"],
                        self.mapped_geometry[f"x_xi_{suffix}"],
                        self.mapped_geometry[f"x_eta_{suffix}"],
                        self.mapped_geometry[f"y_xi_{suffix}"],
                        self.mapped_geometry[f"y_eta_{suffix}"])
            else:
                kernels.derivative_x_central[blocks, self.threads_2d](
                    dxi_p, state, dxi, *derivative_args)
                kernels.derivative_y_central[blocks, self.threads_2d](
                    deta_p, state, deta, *derivative_args)
                kernels.transform_mapped_central[
                    blocks, self.threads_2d](
                        output[0], output[2], dxi_p, deta_p,
                        self.mapped_geometry[f"J_{suffix}"],
                        self.mapped_geometry[f"x_xi_{suffix}"],
                        self.mapped_geometry[f"x_eta_{suffix}"],
                        self.mapped_geometry[f"y_xi_{suffix}"],
                        self.mapped_geometry[f"y_eta_{suffix}"])

        for blocks, output, aux, aux_rate, sx in (
                (
                    blocks_l, self.mapped_derivatives[0],
                    aux_l, aux_rate_l, self.sigma_x_l),
                (
                    blocks_r, self.mapped_derivatives[1],
                    aux_r, aux_rate_r, self.sigma_x_r)):
            if self.pml_enabled:
                if paired:
                    kernels.apply_pml_aux_paired[
                        blocks, self.threads_2d](
                            output[0], output[1], output[2], output[3],
                            aux, aux_rate, sx, self.sigma_y)
                else:
                    kernels.apply_pml_aux[blocks, self.threads_2d](
                        output[0], output[2], aux, aux_rate,
                        sx, self.sigma_y)

        for blocks, rate, output in (
                (blocks_l, rate_l, self.mapped_derivatives[0]),
                (blocks_r, rate_r, self.mapped_derivatives[1])):
            if p["mode"] == "II":
                if paired:
                    kernels.assemble_mode_ii_paired[
                        blocks, self.threads_2d](
                            rate, output[0], output[1], output[2], output[3],
                            p["rho"], p["twomulam"], p["mu"])
                else:
                    kernels.assemble_mode_ii[blocks, self.threads_2d](
                        rate, output[0], output[2],
                        p["rho"], p["twomulam"], p["mu"])
            elif paired:
                kernels.assemble_mode_iii_paired[
                    blocks, self.threads_2d](
                        rate, output[0], output[1], output[2], output[3],
                        p["rho"], p["mu"])
            else:
                kernels.assemble_mode_iii[blocks, self.threads_2d](
                    rate, output[0], output[2], p["rho"], p["mu"])

        if self.q_enabled:
            kernels.apply_q_memory_mode_ii[blocks_l, self.threads_2d](
                rate_l, q_l, q_rate_l, self.q_id_l,
                self.tau_p, self.weight_p, self.tau_s, self.weight_s,
                self.q_n_mech, self.q_storage_code)
            kernels.apply_q_memory_mode_ii[blocks_r, self.threads_2d](
                rate_r, q_r, q_rate_r, self.q_id_r,
                self.tau_p, self.weight_p, self.tau_s, self.weight_s,
                self.q_n_mech, self.q_storage_code)

        kernels.inject_mapped_gaussian_source[
            blocks_l, self.threads_2d](
                rate_l, self.mapped_geometry["X_l"],
                self.mapped_geometry["Y_l"], time,
                p["x0"], p["y0"], p["t0"], p["T"], p["M0"],
                self.source_vector, self.mapped_source_sigma,
                1 if str(p["source_type"]).strip().lower()
                == "cosinedoublecoupled" else 0)
        kernels.inject_mapped_gaussian_source[
            blocks_r, self.threads_2d](
                rate_r, self.mapped_geometry["X_r"],
                self.mapped_geometry["Y_r"], time,
                p["x0"], p["y0"], p["t0"], p["T"], p["M0"],
                self.source_vector, self.mapped_source_sigma,
                1 if str(p["source_type"]).strip().lower()
                == "cosinedoublecoupled" else 0)

        boundary_blocks_y = (
            state_l.shape[1] + self.fault_threads - 1
        ) // self.fault_threads
        mode = 2 if p["mode"] == "II" else 3
        fric_flag = (
            (0 if p["fric_law"] == "SW" else 1)
            if self.dynamic_interface else -1)
        kernels.mapped_interface[
            boundary_blocks_y, self.fault_threads](
                rate_l, rate_r, state_l, state_r,
                slip, psi, slip_rate, psi_rate,
                self.friction_parameters, self.fault_output, self.fault_y,
                self.mapped_geometry["fault_nx"],
                self.mapped_geometry["fault_ny"],
                self.mapped_geometry["fault_tx"],
                self.mapped_geometry["fault_ty"],
                self.mapped_geometry["J_l"],
                self.mapped_geometry["J_r"],
                self.mapped_geometry["x_eta_l"],
                self.mapped_geometry["y_eta_l"],
                self.mapped_geometry["x_eta_r"],
                self.mapped_geometry["y_eta_r"],
                time, p["Y0"], p["rho"], p["twomulam"], p["mu"],
                self.norm_factor / (state_l.shape[0] - 1),
                self.norm_factor / (state_r.shape[0] - 1),
                mode, fric_flag,
                1.0 if str(p.get("simulation_type", "")).upper()
                in ("DYNAMICRUPTURE", "BOTH") else 0.0,
                p["rs_nucleation_radius"],
                p["rs_nucleation_stress"],
                p["rs_nucleation_rise_time"])

        for blocks, rate, state, suffix, outer_left, reflection in (
                (
                    boundary_blocks_y, rate_l, state_l, "l", True,
                    p["r_l_0"]),
                (
                    boundary_blocks_y, rate_r, state_r, "r", False,
                    p["r_r_0"])):
            kernels.mapped_boundary_outer[blocks, self.fault_threads](
                rate, state,
                self.mapped_geometry[f"J_{suffix}"],
                self.mapped_geometry[f"x_eta_{suffix}"],
                self.mapped_geometry[f"y_eta_{suffix}"],
                self.norm_factor / (state.shape[0] - 1),
                reflection, p["rho"], p["twomulam"], p["mu"],
                mode, outer_left)
            x_blocks = (
                state.shape[0] + self.fault_threads - 1
            ) // self.fault_threads
            for surface, y_reflection in (
                    (True, p["r_l_2"]), (False, p["r_l_3"])):
                kernels.mapped_boundary_y[x_blocks, self.fault_threads](
                    rate, state,
                    self.mapped_geometry[f"J_{suffix}"],
                    self.mapped_geometry[f"x_xi_{suffix}"],
                    self.mapped_geometry[f"y_xi_{suffix}"],
                    self.norm_factor / (state.shape[1] - 1),
                    y_reflection, p["rho"], p["twomulam"], p["mu"],
                    mode, surface)

    def _rate(
            self, state_l, state_r, rate_l, rate_r, time, p,
            aux_l=None, aux_r=None, aux_rate_l=None, aux_rate_r=None,
            q_l=None, q_r=None, q_rate_l=None, q_rate_r=None,
            slip=None, psi=None, slip_rate=None, psi_rate=None,
            temperature=None, pressure=None,
            temperature_rate=None, pressure_rate=None):
        from gpu.cuda import prototype as kernels

        if self.pml_enabled and aux_l is None:
            aux_l, aux_r = self.aux_l, self.aux_r
            aux_rate_l, aux_rate_r = self.aux_rate_l, self.aux_rate_r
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
        blocks_l = kernels.blocks_2d(state_l.shape, self.threads_2d)
        blocks_r = kernels.blocks_2d(state_r.shape, self.threads_2d)
        if p["fd_type"] == "central":
            derivative_args = (
                self.closure, self.interior, self.closure_rows,
                self.closure_width, self.radius)
            kernels.derivative_x_central[blocks_l, self.threads_2d](
                self.derivative_x_l, state_l, p["dx_left"], *derivative_args)
            kernels.derivative_y_central[blocks_l, self.threads_2d](
                self.derivative_y_l, state_l, p["dy"], *derivative_args)
            kernels.derivative_x_central[blocks_r, self.threads_2d](
                self.derivative_x_r, state_r, p["dx_right"], *derivative_args)
            kernels.derivative_y_central[blocks_r, self.threads_2d](
                self.derivative_y_r, state_r, p["dy"], *derivative_args)
            if self.pml_enabled:
                kernels.apply_pml_aux[blocks_l, self.threads_2d](
                    self.derivative_x_l, self.derivative_y_l,
                    aux_l, aux_rate_l, self.sigma_x_l, self.sigma_y)
                kernels.apply_pml_aux[blocks_r, self.threads_2d](
                    self.derivative_x_r, self.derivative_y_r,
                    aux_r, aux_rate_r, self.sigma_x_r, self.sigma_y)
            if p["mode"] == "II":
                kernels.assemble_mode_ii[blocks_l, self.threads_2d](
                    rate_l, self.derivative_x_l, self.derivative_y_l,
                    p["rho"], p["twomulam"], p["mu"])
                kernels.assemble_mode_ii[blocks_r, self.threads_2d](
                    rate_r, self.derivative_x_r, self.derivative_y_r,
                    p["rho"], p["twomulam"], p["mu"])
            else:
                kernels.assemble_mode_iii[blocks_l, self.threads_2d](
                    rate_l, self.derivative_x_l, self.derivative_y_l,
                    p["rho"], p["mu"])
                kernels.assemble_mode_iii[blocks_r, self.threads_2d](
                    rate_r, self.derivative_x_r, self.derivative_y_r,
                    p["rho"], p["mu"])
        else:
            for blocks, state, spacing, dpx, dmx, dpy, dmy in (
                    (blocks_l, state_l, p["dx_left"],
                     self.derivative_x_l, self.derivative_x_minus_l,
                     self.derivative_y_l, self.derivative_y_minus_l),
                    (blocks_r, state_r, p["dx_right"],
                     self.derivative_x_r, self.derivative_x_minus_r,
                     self.derivative_y_r, self.derivative_y_minus_r)):
                kernels.derivative_x_paired[blocks, self.threads_2d](
                    dpx, state, spacing, *self.paired_plus)
                kernels.derivative_x_paired[blocks, self.threads_2d](
                    dmx, state, spacing, *self.paired_minus)
                kernels.derivative_y_paired[blocks, self.threads_2d](
                    dpy, state, p["dy"], *self.paired_plus)
                kernels.derivative_y_paired[blocks, self.threads_2d](
                    dmy, state, p["dy"], *self.paired_minus)
            if self.pml_enabled:
                kernels.apply_pml_aux_paired[blocks_l, self.threads_2d](
                    self.derivative_x_l, self.derivative_x_minus_l,
                    self.derivative_y_l, self.derivative_y_minus_l,
                    aux_l, aux_rate_l, self.sigma_x_l, self.sigma_y)
                kernels.apply_pml_aux_paired[blocks_r, self.threads_2d](
                    self.derivative_x_r, self.derivative_x_minus_r,
                    self.derivative_y_r, self.derivative_y_minus_r,
                    aux_r, aux_rate_r, self.sigma_x_r, self.sigma_y)
            if p["mode"] == "II":
                kernels.assemble_mode_ii_paired[blocks_l, self.threads_2d](
                    rate_l, self.derivative_x_l, self.derivative_x_minus_l,
                    self.derivative_y_l, self.derivative_y_minus_l,
                    p["rho"], p["twomulam"], p["mu"])
                kernels.assemble_mode_ii_paired[blocks_r, self.threads_2d](
                    rate_r, self.derivative_x_r, self.derivative_x_minus_r,
                    self.derivative_y_r, self.derivative_y_minus_r,
                    p["rho"], p["twomulam"], p["mu"])
            else:
                kernels.assemble_mode_iii_paired[blocks_l, self.threads_2d](
                    rate_l, self.derivative_x_l, self.derivative_x_minus_l,
                    self.derivative_y_l, self.derivative_y_minus_l,
                    p["rho"], p["mu"])
                kernels.assemble_mode_iii_paired[blocks_r, self.threads_2d](
                    rate_r, self.derivative_x_r, self.derivative_x_minus_r,
                    self.derivative_y_r, self.derivative_y_minus_r,
                    p["rho"], p["mu"])

        if self.q_enabled:
            kernels.apply_q_memory_mode_ii[blocks_l, self.threads_2d](
                rate_l, q_l, q_rate_l, self.q_id_l,
                self.tau_p, self.weight_p, self.tau_s, self.weight_s,
                self.q_n_mech, self.q_storage_code)
            kernels.apply_q_memory_mode_ii[blocks_r, self.threads_2d](
                rate_r, q_r, q_rate_r, self.q_id_r,
                self.tau_p, self.weight_p, self.tau_s, self.weight_s,
                self.q_n_mech, self.q_storage_code)

        boundary_blocks_y = (p["ny"] + self.fault_threads - 1) // self.fault_threads
        boundary_blocks_x_l = (
            state_l.shape[0] + self.fault_threads - 1) // self.fault_threads
        boundary_blocks_x_r = (
            state_r.shape[0] + self.fault_threads - 1) // self.fault_threads
        hx_l = self.norm_factor * p["dx_left"]
        hx_r = self.norm_factor * p["dx_right"]
        hy = self.norm_factor * p["dy"]
        if p["mode"] == "II":
            kernels.boundary_x_left_mode_ii[boundary_blocks_y, self.fault_threads](
                rate_l, state_l, p["rho"], p["twomulam"], p["mu"],
                hx_l, p["r_l_0"])
            kernels.boundary_x_right_mode_ii[boundary_blocks_y, self.fault_threads](
                rate_r, state_r, p["rho"], p["twomulam"], p["mu"],
                hx_r, p["r_r_0"])
            for upper, reflection in ((False, p["r_l_2"]), (True, p["r_l_3"])):
                kernels.boundary_y_mode_ii[boundary_blocks_x_l, self.fault_threads](
                    rate_l, state_l, p["rho"], p["twomulam"], p["mu"],
                    hy, reflection, upper)
                kernels.boundary_y_mode_ii[boundary_blocks_x_r, self.fault_threads](
                    rate_r, state_r, p["rho"], p["twomulam"], p["mu"],
                    hy, reflection, upper)
        else:
            kernels.boundary_x_mode_iii[boundary_blocks_y, self.fault_threads](
                rate_l, state_l, p["rho"], p["mu"], hx_l, p["r_l_0"], False)
            kernels.boundary_x_mode_iii[boundary_blocks_y, self.fault_threads](
                rate_r, state_r, p["rho"], p["mu"], hx_r, p["r_r_0"], True)
            for upper, reflection in ((False, p["r_l_2"]), (True, p["r_l_3"])):
                kernels.boundary_y_mode_iii[
                    boundary_blocks_x_l, self.fault_threads](
                        rate_l, state_l, p["rho"], p["mu"],
                        hy, reflection, upper)
                kernels.boundary_y_mode_iii[
                    boundary_blocks_x_r, self.fault_threads](
                        rate_r, state_r, p["rho"], p["mu"],
                        hy, reflection, upper)
        if self.dynamic_interface:
            if self.thermal_enabled:
                kernels.update_thermal_normal_prestress[
                    boundary_blocks_y, self.fault_threads](
                        self.normal_prestress,
                        self.thermal["total_normal"], pressure)
            fric_flag = 0 if p["fric_law"] == "SW" else 1
            kernels.dynamic_interface[
                boundary_blocks_y, self.fault_threads](
                    rate_l, rate_r, state_l, state_r,
                    slip, psi, slip_rate, psi_rate,
                    self.friction_parameters, self.normal_prestress,
                    self.fault_output, self.fault_y,
                    time, p["Y0"], p["rho"], p["twomulam"], p["mu"],
                    hx_l, hx_r, 2 if p["mode"] == "II" else 3, fric_flag,
                    1.0 if str(p.get("simulation_type", "")).upper()
                    in ("DYNAMICRUPTURE", "BOTH") else 0.0,
                    p["rs_nucleation_radius"],
                    p["rs_nucleation_stress"],
                    p["rs_nucleation_rise_time"])
        elif p["mode"] == "II":
            kernels.locked_interface_mode_ii[
                boundary_blocks_y, self.fault_threads](
                    rate_l, rate_r, state_l, state_r,
                    self.friction_parameters, self.fault_output,
                    p["rho"], p["twomulam"], p["mu"], hx_l, hx_r)
        else:
            kernels.locked_interface_mode_iii[
                boundary_blocks_y, self.fault_threads](
                    rate_l, rate_r, state_l, state_r,
                    self.friction_parameters, self.fault_output,
                    p["rho"], p["mu"], hx_l, hx_r)

        moment = float(p["M0"])
        if moment != 0.0:
            x0 = float(p["x0"])
            if abs(x0) <= 0.5 * min(p["dx_left"], p["dx_right"]):
                targets = (
                    (rate_l, -p["x_left_length"], 0.5 * moment, blocks_l),
                    (rate_r, 0.0, 0.5 * moment, blocks_r),
                )
            elif x0 < 0.0:
                targets = ((rate_l, -p["x_left_length"], moment, blocks_l),)
            else:
                targets = ((rate_r, 0.0, moment, blocks_r),)
            for rate, x_min, source_moment, blocks in targets:
                spacing = p["dx_left"] if rate is rate_l else p["dx_right"]
                kernels.inject_gaussian_source[blocks, self.threads_2d](
                    rate, time, x_min, x0, p["y0"], p["t0"], p["T"],
                    source_moment, self.source_vector, spacing, p["dy"],
                    1 if str(p["source_type"]).strip().lower()
                    == "cosinedoublecoupled" else 0)
        if self.thermal_enabled:
            thermal_blocks = kernels.blocks_2d(
                temperature.shape, self.threads_2d)
            kernels.thermal_rates[thermal_blocks, self.threads_2d](
                temperature_rate, pressure_rate, temperature, pressure,
                self.fault_output, psi, psi_rate,
                self.friction_parameters, self.thermal["vw"],
                self.thermal["gaussian"],
                self.thermal["alpha_th"], self.thermal["alpha_hy"],
                self.thermal["pressurization"], self.thermal["dz"])

    def step(self, time, p):
        from gpu.cuda import prototype as kernels

        blocks_l = kernels.blocks_2d(self.state_l.shape, self.threads_2d)
        blocks_r = kernels.blocks_2d(self.state_r.shape, self.threads_2d)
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
        previous_rate_l = self.rate_l
        previous_rate_r = self.rate_r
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
            fault_blocks = (
                self.slip.shape[0] + self.fault_threads - 1
            ) // self.fault_threads
            if index == 0:
                kernels.copy_fault_output[
                    fault_blocks, self.fault_threads](
                        self.fault_output_k1, self.fault_output)
            if index == 0:
                kernels.set_scaled[blocks_l, self.threads_2d](
                    self.accumulator_l, self.rate_l, weight)
                kernels.set_scaled[blocks_r, self.threads_2d](
                    self.accumulator_r, self.rate_r, weight)
            else:
                kernels.add_scaled[blocks_l, self.threads_2d](
                    self.accumulator_l, self.rate_l, weight)
                kernels.add_scaled[blocks_r, self.threads_2d](
                    self.accumulator_r, self.rate_r, weight)
            if self.pml_enabled:
                update = kernels.set_scaled if index == 0 else kernels.add_scaled
                update[blocks_l, self.threads_2d](
                    self.aux_accumulator_l, self.aux_rate_l, weight)
                update[blocks_r, self.threads_2d](
                    self.aux_accumulator_r, self.aux_rate_r, weight)
            if self.q_enabled:
                q_update = (
                    kernels.set_scaled_q
                    if index == 0 else kernels.add_scaled_q)
                q_update[blocks_l, self.threads_2d](
                    self.q_accumulator_l, self.q_rate_l, weight)
                q_update[blocks_r, self.threads_2d](
                    self.q_accumulator_r, self.q_rate_r, weight)
            if self.dynamic_interface:
                fault_update = (
                    kernels.set_scaled_1d
                    if index == 0 else kernels.add_scaled_1d)
                fault_update[fault_blocks, self.fault_threads](
                    self.slip_accumulator, self.slip_rate, weight)
                fault_update[fault_blocks, self.fault_threads](
                    self.psi_accumulator, self.psi_rate, weight)
            if self.thermal_enabled:
                thermal_blocks = kernels.blocks_2d(
                    self.thermal["temperature"].shape, self.threads_2d)
                update_thermal = (
                    kernels.set_scaled_scalar_2d
                    if index == 0 else kernels.add_scaled_scalar_2d)
                update_thermal[thermal_blocks, self.threads_2d](
                    self.thermal["temperature_accumulator"],
                    self.thermal["temperature_rate"], weight)
                update_thermal[thermal_blocks, self.threads_2d](
                    self.thermal["pressure_accumulator"],
                    self.thermal["pressure_rate"], weight)
            if next_scale:
                kernels.build_stage[blocks_l, self.threads_2d](
                    self.stage_l, self.state_l, previous_rate_l, next_scale * p["dt"])
                kernels.build_stage[blocks_r, self.threads_2d](
                    self.stage_r, self.state_r, previous_rate_r, next_scale * p["dt"])
                if self.pml_enabled:
                    kernels.build_stage[blocks_l, self.threads_2d](
                        self.aux_stage_l, self.aux_l, self.aux_rate_l,
                        next_scale * p["dt"])
                    kernels.build_stage[blocks_r, self.threads_2d](
                        self.aux_stage_r, self.aux_r, self.aux_rate_r,
                        next_scale * p["dt"])
                if self.q_enabled:
                    kernels.build_stage_q[blocks_l, self.threads_2d](
                        self.q_stage_l, self.q_l, self.q_rate_l,
                        next_scale * p["dt"])
                    kernels.build_stage_q[blocks_r, self.threads_2d](
                        self.q_stage_r, self.q_r, self.q_rate_r,
                        next_scale * p["dt"])
                if self.dynamic_interface:
                    kernels.build_stage_1d[
                        fault_blocks, self.fault_threads](
                            self.slip_stage, self.slip, self.slip_rate,
                            next_scale * p["dt"])
                    kernels.build_stage_1d[
                        fault_blocks, self.fault_threads](
                            self.psi_stage, self.psi, self.psi_rate,
                            next_scale * p["dt"])
                if self.thermal_enabled:
                    kernels.build_stage_scalar_2d[
                        thermal_blocks, self.threads_2d](
                            self.thermal["temperature_stage"],
                            self.thermal["temperature"],
                            self.thermal["temperature_rate"],
                            next_scale * p["dt"])
                    kernels.build_stage_scalar_2d[
                        thermal_blocks, self.threads_2d](
                            self.thermal["pressure_stage"],
                            self.thermal["pressure"],
                            self.thermal["pressure_rate"],
                            next_scale * p["dt"])
        kernels.finalize_rk[blocks_l, self.threads_2d](
            self.state_l, self.accumulator_l, p["dt"])
        kernels.finalize_rk[blocks_r, self.threads_2d](
            self.state_r, self.accumulator_r, p["dt"])
        if self.pml_enabled:
            kernels.finalize_rk[blocks_l, self.threads_2d](
                self.aux_l, self.aux_accumulator_l, p["dt"])
            kernels.finalize_rk[blocks_r, self.threads_2d](
                self.aux_r, self.aux_accumulator_r, p["dt"])
        if self.q_enabled:
            kernels.finalize_rk_q[blocks_l, self.threads_2d](
                self.q_l, self.q_accumulator_l, p["dt"])
            kernels.finalize_rk_q[blocks_r, self.threads_2d](
                self.q_r, self.q_accumulator_r, p["dt"])
        if self.dynamic_interface:
            kernels.finalize_rk_1d[fault_blocks, self.fault_threads](
                self.slip, self.slip_accumulator, p["dt"])
            kernels.finalize_rk_1d[fault_blocks, self.fault_threads](
                self.psi, self.psi_accumulator, p["dt"])
        if self.thermal_enabled:
            kernels.finalize_rk_scalar_2d[
                thermal_blocks, self.threads_2d](
                    self.thermal["temperature"],
                    self.thermal["temperature_accumulator"], p["dt"])
            kernels.finalize_rk_scalar_2d[
                thermal_blocks, self.threads_2d](
                    self.thermal["pressure"],
                    self.thermal["pressure_accumulator"], p["dt"])
        else:
            kernels.copy_fault_output[fault_blocks, self.fault_threads](
                self.fault_output, self.fault_output_k1)

    def copy_to_host(self):
        self.state_l.copy_to_host(ary=self.pinned_output_l)
        self.state_r.copy_to_host(ary=self.pinned_output_r)
        return self.pinned_output_l, self.pinned_output_r

    def copy_fault_to_host(self):
        return (
            self.slip.copy_to_host(),
            self.psi.copy_to_host(),
            self.fault_output.copy_to_host(),
        )

    def allocate_station_history(self, station_spec, n_samples):
        from numba import cuda

        shape = (station_spec.n_stations, int(n_samples), self.state_l.shape[2])
        return (
            cuda.device_array(shape, dtype=np.float32),
            cuda.to_device(np.asarray(station_spec.sides, dtype=np.int32)),
            cuda.to_device(np.asarray(station_spec.i, dtype=np.int32)),
            cuda.to_device(np.asarray(station_spec.j, dtype=np.int32)),
            cuda.to_device(np.asarray(station_spec.i0, dtype=np.int32)),
            cuda.to_device(np.asarray(station_spec.j0, dtype=np.int32)),
            cuda.to_device(np.asarray(station_spec.i1, dtype=np.int32)),
            cuda.to_device(np.asarray(station_spec.j1, dtype=np.int32)),
            cuda.to_device(np.asarray(
                station_spec.wx, dtype=self.state_l.dtype)),
            cuda.to_device(np.asarray(
                station_spec.wy, dtype=self.state_l.dtype)),
        )

    def allocate_fault_history(self, n_samples):
        from numba import cuda

        return cuda.device_array(
            (self.slip.shape[0], int(n_samples), 6),
            dtype=np.float32,
        )

    def sample_fault(self, history, sample_index):
        from gpu.cuda import prototype as kernels

        blocks = (
            self.slip.shape[0] + self.fault_threads - 1
        ) // self.fault_threads
        kernels.sample_fault[blocks, self.fault_threads](
            history, sample_index, self.fault_output, self.slip, self.psi)

    def allocate_thermal_history(self, n_samples):
        from numba import cuda

        return cuda.device_array(
            (self.slip.shape[0], int(n_samples), 4),
            dtype=np.float32,
        )

    def sample_thermal(self, history, sample_index):
        from gpu.cuda import prototype as kernels

        blocks = (
            self.slip.shape[0] + self.fault_threads - 1
        ) // self.fault_threads
        kernels.sample_thermal[blocks, self.fault_threads](
            history, sample_index,
            self.thermal["temperature"], self.thermal["pressure"],
            self.fault_output)

    def sample_stations(self, history_data, sample_index):
        from gpu.cuda import prototype as kernels

        (
            history, sides, indices_i, indices_j,
            i0, j0, i1, j1, wx, wy,
        ) = history_data
        blocks = (sides.shape[0] + self.fault_threads - 1) // self.fault_threads
        kernels.sample_stations[blocks, self.fault_threads](
            history, sample_index, self.state_l, self.state_r,
            sides, indices_i, indices_j, i0, j0, i1, j1, wx, wy,
            self.station_interpolation_code)
