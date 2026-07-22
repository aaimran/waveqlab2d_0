"""Simulation orchestration for WaveQLab 2D."""

import importlib.util
import os
import timeit
from datetime import datetime

import numba
import numpy as np

import compute_2d as Compute
import config_2d as C
import domain_2d as D
import fault_2d as Fault
import geometry_2d as Geometry
import gpu_memory_2d as GpuMemory
import kernels as K
import models_2d as M
import output_window_2d as OW
import output_writer_2d as O
import pml_2d as PML
import q_2d as Q
import source_2d as Src
import stations_2d as Stations
import thermal_pressurization_2d as TP


def jit_warmup(p):
    """
    Run one RK4 step on a small grid to trigger JIT compilation.

    A 17x17 grid is safe for all supported SBP orders, including order 6.
    """
    w_nx = 17
    w_ny = 17
    w_nf = p['nf']
    w_dx = p['dx']
    w_dy = p['dy']
    w_dt = p['dt']
    fd_order = int(p['fd_order'])
    fd_type_code = int(p['fd_type_code'])
    sbp_family_code = int(p['sbp_family_code'])

    F_l_w = np.zeros((w_nx, w_ny, w_nf))
    F_r_w = np.zeros((w_nx, w_ny, w_nf))
    slip_w = np.zeros(w_ny)
    psi_w = np.zeros(w_ny)
    fp_w = np.zeros((13, w_ny))
    fp_w[2, :] = float(p['Tau_0_SW']) if p['fric_law'] == 'SW' else float(p['Tau_0_RS'])
    fp_w[3, :] = float(p['L0']) if p['fric_law'] == 'RS' else 1.0
    fp_w[4, :] = float(p['f0']) if p['fric_law'] == 'RS' else 1.0
    fp_w[5, :] = float(p['a']) if p['fric_law'] == 'RS' else 1.0
    fp_w[6, :] = float(p['b']) if p['fric_law'] == 'RS' else 1.0
    fp_w[7, :] = float(p['V0']) if p['fric_law'] == 'RS' else 1.0
    fp_w[8, :] = -float(p['sigma_n'] if p['fric_law'] == 'SW' else p['sigma_n_RS'])
    fp_w[9, :] = float(p['alp_s']) if p['fric_law'] == 'SW' else 1.0
    fp_w[10, :] = float(p['alp_d']) if p['fric_law'] == 'SW' else 1.0
    fp_w[11, :] = float(p['D_c']) if p['fric_law'] == 'SW' else 1.0

    Y_arr_w = np.linspace(0.0, float(p['Ly']), w_ny)
    r_l_w = np.array([0., 0., 1., 0.])
    r_r_w = np.array([0., 0., 1., 0.])
    if p['interface'] == 'none':
        fric_flag = K.FRIC_NONE
    elif p['interface'] == 'locked':
        fric_flag = K.FRIC_LOCKED
    else:
        fric_flag = K.FRIC_SW if p['fric_law'] == 'SW' else K.FRIC_RS
    mode_int = K.MODE_II if p['mode'] == 'II' else K.MODE_III
    fo_w = np.zeros((w_ny, 6))

    source_moment = np.zeros(w_nf)
    if w_nf == 5:
        source_moment[2] = 1.0
        source_moment[3] = 1.0

    q_model = Q.build_q_model(p)
    q_enabled = q_model.enabled
    if q_enabled:
        q_store = 1 if q_model.storage == 'coarse_grained' else q_model.n_mech
        q_l_w = np.zeros((w_nx, w_ny, q_store, 3), dtype=np.float64)
        q_r_w = np.zeros((w_nx, w_ny, q_store, 3), dtype=np.float64)
        q_id_l_w = np.zeros((w_nx, w_ny), dtype=np.int64)
        q_id_r_w = np.zeros((w_nx, w_ny), dtype=np.int64)
        if q_model.storage == 'coarse_grained':
            for i in range(w_nx):
                for j in range(w_ny):
                    q_id_l_w[i, j] = (i + j) % q_model.n_mech
                    q_id_r_w[i, j] = (i + j + 1) % q_model.n_mech

    if p['absorbing_method'] == 'pml':
        aux_l_w = np.zeros((w_nx, w_ny, 2 * w_nf))
        aux_r_w = np.zeros((w_nx, w_ny, 2 * w_nf))
        sigma_x_l_w = np.zeros(w_nx)
        sigma_x_r_w = np.zeros(w_nx)
        sigma_y_w = np.zeros(w_ny)
        if q_enabled:
            K.rk4_step_pml_q_2d(
                F_l_w, F_r_w, aux_l_w, aux_r_w, q_l_w, q_r_w, q_id_l_w, q_id_r_w,
                slip_w, psi_w,
                fp_w, Y_arr_w, float(p['Y0']), 0.0,
                w_nx, w_nx, w_ny, w_nf, w_dx, w_dx, w_dy, w_dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l_w, r_r_w,
                float(p['rho']), float(p['twomulam']), float(p['mu']),
                mode_int, fric_flag, 1.0,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                0,
                0.0, 0.0, 0.0, 1.0, 0.0, source_moment,
                sigma_x_l_w, sigma_x_r_w, sigma_y_w,
                q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                q_model.n_mech, q_model.storage_code,
                fo_w)
        else:
            rk_step = K.rk4_step_pml_2d if p['fd_type'] == 'central' else K.rk4_step_paired_pml_2d
            rk_step(
                F_l_w, F_r_w, aux_l_w, aux_r_w, slip_w, psi_w,
                fp_w, Y_arr_w, float(p['Y0']), 0.0,
                w_nx, w_ny, w_nf, w_dx, w_dy, w_dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l_w, r_r_w,
                float(p['rho']), float(p['twomulam']), float(p['mu']),
                mode_int, fric_flag, 1.0,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                0,
                0.0, 0.0, 0.0, 1.0, 0.0, source_moment,
                sigma_x_l_w, sigma_x_r_w, sigma_y_w,
                fo_w)
    else:
        if q_enabled:
            K.rk4_step_q_2d(
                F_l_w, F_r_w, q_l_w, q_r_w, q_id_l_w, q_id_r_w, slip_w, psi_w,
                fp_w, Y_arr_w, float(p['Y0']), 0.0,
                w_nx, w_nx, w_ny, w_nf, w_dx, w_dx, w_dy, w_dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l_w, r_r_w,
                float(p['rho']), float(p['twomulam']), float(p['mu']),
                mode_int, fric_flag, 1.0,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                0,
                0.0, 0.0, 0.0, 1.0, 0.0, source_moment,
                q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                q_model.n_mech, q_model.storage_code,
                fo_w)
        elif bool(p.get('asymmetric_y', False)):
            # NCF warmup: small 9-node fine / 5-node coarse grid (2:1)
            w_ny_f = 9
            w_ny_c = 5
            h_f_w = float(p.get('dy_left', p['dy']))
            h_c_w = float(p.get('dy_right', p['dy']))
            P_w, R_w = K.build_projection_2to1(fd_order, w_ny_c, h_f_w, h_c_w)
            F_l_ncf = np.zeros((w_nx, w_ny_f, w_nf))
            F_r_ncf = np.zeros((w_nx, w_ny_c, w_nf))
            slip_ncf = np.zeros(w_ny_f)
            psi_ncf = np.zeros(w_ny_f)
            fp_ncf = np.zeros((13, w_ny_f))
            fp_ncf[2, :] = float(p['Tau_0_SW']) if p['fric_law'] == 'SW' else float(p['Tau_0_RS'])
            fp_ncf[3, :] = float(p['L0']) if p['fric_law'] == 'RS' else 1.0
            fp_ncf[4, :] = float(p['f0']) if p['fric_law'] == 'RS' else 1.0
            fp_ncf[5, :] = float(p['a']) if p['fric_law'] == 'RS' else 1.0
            fp_ncf[6, :] = float(p['b']) if p['fric_law'] == 'RS' else 1.0
            fp_ncf[7, :] = float(p['V0']) if p['fric_law'] == 'RS' else 1.0
            fp_ncf[8, :] = -float(p['sigma_n'] if p['fric_law'] == 'SW' else p['sigma_n_RS'])
            fp_ncf[9, :] = float(p['alp_s']) if p['fric_law'] == 'SW' else 1.0
            fp_ncf[10, :] = float(p['alp_d']) if p['fric_law'] == 'SW' else 1.0
            fp_ncf[11, :] = float(p['D_c']) if p['fric_law'] == 'SW' else 1.0
            Y_arr_ncf = np.linspace(0.0, float(p['Ly']), w_ny_f)
            fo_ncf = np.zeros((w_ny_f, 6))
            K.rk4_step_ncf_2d(
                F_l_ncf, F_r_ncf, slip_ncf, psi_ncf, fp_ncf, Y_arr_ncf, float(p['Y0']), 0.0,
                P_w, R_w,
                w_nx, w_nx, w_ny_f, w_ny_c, w_nf,
                w_dx, w_dx, h_f_w, h_c_w, w_dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l_w, r_r_w,
                float(p['rho']), float(p['twomulam']), float(p['mu']),
                mode_int, fric_flag, 1.0,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                0,
                0.0, 0.0, 0.0, 1.0, 0.0, source_moment,
                fo_ncf)
        else:
            rk_step = K.rk4_step_2d if p['fd_type'] == 'central' else K.rk4_step_paired_2d
            rk_step(
                F_l_w, F_r_w, slip_w, psi_w,
                fp_w, Y_arr_w, float(p['Y0']), 0.0,
                w_nx, w_ny, w_nf, w_dx, w_dy, w_dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l_w, r_r_w,
                float(p['rho']), float(p['twomulam']), float(p['mu']),
                mode_int, fric_flag, 1.0,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                0,
                0.0, 0.0, 0.0, 1.0, 0.0, source_moment,
                fo_w)


def _integrate_station_displacement(station_output, station_times, mode):
    velocity_components = 2 if mode == 'II' else 1
    velocity = station_output[:, :, :velocity_components].astype(np.float64)
    displacement = np.zeros_like(velocity)
    if station_times.size:
        displacement[:, 0, :] = 0.5 * velocity[:, 0, :] * station_times[0]
        for index in range(1, station_times.size):
            displacement[:, index, :] = (
                displacement[:, index - 1, :]
                + 0.5 * (velocity[:, index - 1, :] + velocity[:, index, :])
                * (station_times[index] - station_times[index - 1]))
    return displacement.astype(np.float32)


def _signed_fault_history(fault_output):
    shear_sign = np.sign(fault_output[:, :, 3])
    shear_sign[shear_sign == 0.0] = 1.0
    return np.stack(
        (
            shear_sign * fault_output[:, :, 4],
            shear_sign * fault_output[:, :, 1],
            fault_output[:, :, 3],
        ),
        axis=2,
    ).astype(np.float32)


def _run_cuda_first_slice(
        p, run_id, out_file, geometry, output_window, station_spec,
        friction_parameters, source, pml_state, q_model, tp_model,
        slip, psi, fault_output0, fault_y,
        temperature, pressure, rs_vw, total_normal):
    """Run the guarded CUDA backend and save configured output products."""
    from numba import cuda

    from backends.cuda_2d import CudaElasticPrototype, require_supported

    require_supported(p)
    estimate = GpuMemory.estimate_device_memory(p)
    GpuMemory.enforce_memory_limit(
        estimate, p['device_memory_free_at_start'], p['gpu_memory_fraction'])
    p['device_memory_estimate'] = estimate.total_bytes
    print(f"CUDA device   : {p['gpu_name']}")
    print(f"CUDA memory   : {estimate.total_mib:.3f} MiB estimated")

    state_l = np.zeros((p['nx_left'], p['ny'], p['nf']), dtype=np.float64)
    state_r = np.zeros((p['nx_right'], p['ny'], p['nf']), dtype=np.float64)
    backend = CudaElasticPrototype.allocate(
        state_l, state_r, source.moment_tensor, p, pml_state, q_model,
        (slip, psi, friction_parameters, fault_output0, fault_y),
        geometry=geometry, thermal_model=tp_model,
        thermal_state=(temperature, pressure, rs_vw, total_normal))
    station_enabled = station_spec is not None
    domain_enabled = Stations.domain_output_enabled(p)
    fault_enabled = Stations.fault_output_enabled(p)
    streaming = bool(p.get('output_streaming', False))
    n_samples = (
        Stations.station_sample_count(p['nt'], p['station_stride'])
        if station_enabled else 0)
    history_data = (
        backend.allocate_station_history(
            station_spec, 1 if streaming else n_samples)
        if station_enabled else None)
    fault_history = (
        backend.allocate_fault_history(1 if streaming else p['nt'])
        if fault_enabled else None)
    thermal_history = (
        backend.allocate_thermal_history(p['nt'])
        if tp_model.enabled else None)
    station_times = (
        np.empty(n_samples, dtype=np.float64) if station_enabled else None)
    n_snap = (p['nt'] + p['iplot'] - 1) // p['iplot']
    snap_times = np.empty(n_snap, dtype=np.float64)
    domain_l = (
        np.empty(
            (output_window.nx_l, output_window.ny, n_snap, p['nf']),
            dtype=np.float32)
        if domain_enabled and not streaming else None)
    domain_r = (
        np.empty(
            (output_window.nx_r, output_window.ny, n_snap, p['nf']),
            dtype=np.float32)
        if domain_enabled and not streaming else None)
    stream_writer = (
        O.Hdf5StreamWriter(
            out_file, p, run_id, geometry.X_l, geometry.X_r, geometry.Y_r,
            friction_parameters, n_snap, station_spec=station_spec,
            output_window=output_window, geometry=geometry,
            thermal_model=tp_model)
        if streaming else None)
    displacement_components = 2 if p['mode'] == 'II' else 1
    station_displacement_state = (
        np.zeros(
            (station_spec.n_stations, displacement_components),
            dtype=np.float64)
        if streaming and station_enabled else None)
    previous_station_velocity = (
        np.zeros_like(station_displacement_state)
        if streaming and station_enabled else None)
    previous_station_time = 0.0
    step_time_compute = np.empty(p['nt'], dtype=np.float64)
    step_time_total = np.empty(p['nt'], dtype=np.float64)

    cuda.synchronize()
    start = timeit.default_timer()
    station_index = 0
    snap_index = 0
    for it in range(p['nt']):
        backend.step(it * p['dt'], p)
        if fault_enabled:
            fault_slot = 0 if streaming else it
            backend.sample_fault(fault_history, fault_slot)
            if streaming:
                frame = fault_history.copy_to_host()[:, 0, :]
                signed = _signed_fault_history(frame[:, None, :])[:, 0, :]
                stream_writer.write_fault_step(
                    it, frame[:, :4], frame[:, 4], frame[:, 5], signed)
        if tp_model.enabled:
            backend.sample_thermal(thermal_history, it)
        if station_enabled and it % p['station_stride'] == 0:
            station_slot = 0 if streaming else station_index
            backend.sample_stations(history_data, station_slot)
            sample_time = (it + 1) * p['dt']
            station_times[station_index] = sample_time
            if streaming:
                frame = history_data[0].copy_to_host()[:, 0, :]
                velocity = frame[:, :displacement_components].astype(
                    np.float64)
                station_displacement_state += (
                    0.5 * (previous_station_velocity + velocity)
                    * (sample_time - previous_station_time))
                previous_station_velocity[:, :] = velocity
                previous_station_time = sample_time
                stream_writer.write_station_step(
                    station_index, frame, sample_time,
                    station_displacement_state)
            station_index += 1
        if domain_enabled and it % p['iplot'] == 0:
            host_l, host_r = backend.copy_to_host()
            snap_times[snap_index] = (it + 1) * p['dt']
            if streaming:
                stream_writer.write_domain_snapshot(
                    snap_index, host_l, host_r, snap_times[snap_index])
            else:
                domain_l[:, :, snap_index, :] = OW.crop_left(
                    host_l, output_window).astype(np.float32)
                domain_r[:, :, snap_index, :] = OW.crop_right(
                    host_r, output_window).astype(np.float32)
            snap_index += 1
    cuda.synchronize()
    wall = timeit.default_timer() - start
    mean_step = wall / max(p['nt'], 1)
    step_time_compute.fill(mean_step)
    step_time_total.fill(mean_step)

    station_output = None
    displacement = None
    if station_enabled and not streaming:
        station_output = history_data[0].copy_to_host()[:, :station_index, :]
        station_times = station_times[:station_index]
        displacement = _integrate_station_displacement(
            station_output, station_times, p['mode'])

    fault_output = None
    signed_fault_output = None
    if fault_enabled and not streaming:
        fault_output = OW.crop_fault(
            fault_history.copy_to_host(), output_window)
        signed_fault_output = _signed_fault_history(fault_output)
    thermal_fault_output = None
    if tp_model.enabled:
        thermal_fault_output = OW.crop_fault(
            thermal_history.copy_to_host(), output_window)

    snap_times = snap_times[:snap_index]
    if domain_enabled and not streaming:
        domain_l = domain_l[:, :, :snap_index, :]
        domain_r = domain_r[:, :, :snap_index, :]

    if streaming:
        timing_file = stream_writer.finalize(
            wall, step_time_compute, step_time_total)
    else:
        timing_file = O.save_outputs(
            out_file, p, run_id, wall, step_time_compute, step_time_total,
            domain_l, domain_r, snap_times, fault_output, friction_parameters,
            geometry.X_l, geometry.X_r, geometry.Y_r,
            station_output=station_output,
            station_times=station_times,
            station_spec=station_spec,
            output_window=output_window,
            geometry=geometry,
            thermal_fault_output=thermal_fault_output,
            thermal_z=tp_model.z,
            signed_fault_output=signed_fault_output,
            station_displacement=displacement)
    print(f"CUDA simulation time = {wall:.3f} s")
    print(f"Saved: {out_file}")
    if timing_file is not None:
        print(f"Saved: {timing_file}")
    return out_file


def _run_mps_first_slice(
        p, run_id, out_file, geometry, output_window, station_spec,
        friction_parameters, source, pml_state, q_model, tp_model,
        slip, psi, fault_output0, fault_y,
        temperature, pressure, rs_vw, total_normal):
    """Run the guarded PyTorch MPS backend and save configured outputs."""
    from backends.mps_2d import MpsElasticPrototype, require_supported

    require_supported(p)
    estimate = GpuMemory.estimate_device_memory(p)
    p['device_memory_estimate'] = estimate.total_bytes
    print(f"MPS device    : {p['gpu_name']}")
    print(f"MPS memory    : {estimate.total_mib:.3f} MiB estimated")

    state_l = np.zeros((p['nx_left'], p['ny'], p['nf']), dtype=np.float32)
    state_r = np.zeros((p['nx_right'], p['ny'], p['nf']), dtype=np.float32)
    backend = MpsElasticPrototype.allocate(
        state_l, state_r, source.moment_tensor, p, pml_state, q_model,
        (slip, psi, friction_parameters, fault_output0, fault_y),
        geometry=geometry, thermal_model=tp_model,
        thermal_state=(temperature, pressure, rs_vw, total_normal))
    station_enabled = station_spec is not None
    domain_enabled = Stations.domain_output_enabled(p)
    fault_enabled = Stations.fault_output_enabled(p)
    streaming = bool(p.get('output_streaming', False))
    n_samples = (
        Stations.station_sample_count(p['nt'], p['station_stride'])
        if station_enabled else 0)
    history_data = (
        backend.allocate_station_history(
            station_spec, 1 if streaming else n_samples)
        if station_enabled else None)
    fault_history = (
        backend.allocate_fault_history(1 if streaming else p['nt'])
        if fault_enabled else None)
    thermal_history = (
        backend.allocate_thermal_history(p['nt'])
        if tp_model.enabled else None)
    station_times = (
        np.empty(n_samples, dtype=np.float64) if station_enabled else None)
    n_snap = (p['nt'] + p['iplot'] - 1) // p['iplot']
    snap_times = np.empty(n_snap, dtype=np.float64)
    domain_l = (
        np.empty(
            (output_window.nx_l, output_window.ny, n_snap, p['nf']),
            dtype=np.float32)
        if domain_enabled and not streaming else None)
    domain_r = (
        np.empty(
            (output_window.nx_r, output_window.ny, n_snap, p['nf']),
            dtype=np.float32)
        if domain_enabled and not streaming else None)
    stream_writer = (
        O.Hdf5StreamWriter(
            out_file, p, run_id, geometry.X_l, geometry.X_r, geometry.Y_r,
            friction_parameters, n_snap, station_spec=station_spec,
            output_window=output_window, geometry=geometry,
            thermal_model=tp_model)
        if streaming else None)
    displacement_components = 2 if p['mode'] == 'II' else 1
    station_displacement_state = (
        np.zeros(
            (station_spec.n_stations, displacement_components),
            dtype=np.float64)
        if streaming and station_enabled else None)
    previous_station_velocity = (
        np.zeros_like(station_displacement_state)
        if streaming and station_enabled else None)
    previous_station_time = 0.0
    step_time_compute = np.empty(p['nt'], dtype=np.float64)
    step_time_total = np.empty(p['nt'], dtype=np.float64)

    # Compile/initialize MPS operations and station indexing before timing.
    backend._rate(
        backend.state_l, backend.state_r,
        backend.rate_l, backend.rate_r, 0.0, p)
    if station_enabled and n_samples:
        backend.sample_stations(history_data, 0)
    backend.synchronize()
    start = timeit.default_timer()
    station_index = 0
    snap_index = 0
    for it in range(p['nt']):
        backend.step(it * p['dt'], p)
        if fault_enabled:
            fault_slot = 0 if streaming else it
            backend.sample_fault(fault_history, fault_slot)
            if streaming:
                frame = fault_history.cpu().numpy()[:, 0, :]
                signed = _signed_fault_history(frame[:, None, :])[:, 0, :]
                stream_writer.write_fault_step(
                    it, frame[:, :4], frame[:, 4], frame[:, 5], signed)
        if tp_model.enabled:
            backend.sample_thermal(thermal_history, it)
        if station_enabled and it % p['station_stride'] == 0:
            station_slot = 0 if streaming else station_index
            backend.sample_stations(history_data, station_slot)
            sample_time = (it + 1) * p['dt']
            station_times[station_index] = sample_time
            if streaming:
                frame = history_data[0].cpu().numpy()[:, 0, :]
                velocity = frame[:, :displacement_components].astype(
                    np.float64)
                station_displacement_state += (
                    0.5 * (previous_station_velocity + velocity)
                    * (sample_time - previous_station_time))
                previous_station_velocity[:, :] = velocity
                previous_station_time = sample_time
                stream_writer.write_station_step(
                    station_index, frame, sample_time,
                    station_displacement_state)
            station_index += 1
        if domain_enabled and it % p['iplot'] == 0:
            host_l, host_r = backend.copy_to_host()
            snap_times[snap_index] = (it + 1) * p['dt']
            if streaming:
                stream_writer.write_domain_snapshot(
                    snap_index, host_l, host_r, snap_times[snap_index])
            else:
                domain_l[:, :, snap_index, :] = OW.crop_left(
                    host_l, output_window).astype(np.float32)
                domain_r[:, :, snap_index, :] = OW.crop_right(
                    host_r, output_window).astype(np.float32)
            snap_index += 1
    backend.synchronize()
    wall = timeit.default_timer() - start
    mean_step = wall / max(p['nt'], 1)
    step_time_compute.fill(mean_step)
    step_time_total.fill(mean_step)

    station_output = None
    displacement = None
    if station_enabled and not streaming:
        station_output = history_data[0].cpu().numpy()[:, :station_index, :]
        station_times = station_times[:station_index]
        displacement = _integrate_station_displacement(
            station_output, station_times, p['mode'])

    fault_output = None
    signed_fault_output = None
    if fault_enabled and not streaming:
        fault_output = OW.crop_fault(
            fault_history.cpu().numpy(), output_window)
        signed_fault_output = _signed_fault_history(fault_output)
    thermal_fault_output = None
    if tp_model.enabled:
        thermal_fault_output = OW.crop_fault(
            thermal_history.cpu().numpy(), output_window)

    snap_times = snap_times[:snap_index]
    if domain_enabled and not streaming:
        domain_l = domain_l[:, :, :snap_index, :]
        domain_r = domain_r[:, :, :snap_index, :]

    if streaming:
        timing_file = stream_writer.finalize(
            wall, step_time_compute, step_time_total)
    else:
        timing_file = O.save_outputs(
            out_file, p, run_id, wall, step_time_compute, step_time_total,
            domain_l, domain_r, snap_times, fault_output, friction_parameters,
            geometry.X_l, geometry.X_r, geometry.Y_r,
            station_output=station_output,
            station_times=station_times,
            station_spec=station_spec,
            output_window=output_window,
            geometry=geometry,
            thermal_fault_output=thermal_fault_output,
            thermal_z=tp_model.z,
            signed_fault_output=signed_fault_output,
            station_displacement=displacement)
    print(f"MPS simulation time  = {wall:.3f} s")
    print(f"Saved: {out_file}")
    if timing_file is not None:
        print(f"Saved: {timing_file}")
    return out_file


def run_sim(
        infile, num_threads, root_dir, backend=None, precision=None, gpu_device=None):
    """Run a simulation from an input file and return the main output path."""
    user_params = C.parse_infile(infile)
    if backend is not None:
        user_params['compute_backend'] = backend
    if precision is not None:
        user_params['precision'] = precision
    if gpu_device is not None:
        user_params['gpu_device'] = gpu_device
    p = C.build_params(user_params, num_threads)
    C.validate(p)

    # Host-side geometry metrics (and related setup) JIT Numba OpenMP kernels.
    # On macOS, the *first* OpenMP compile after `import torch` / Metal init can
    # SIGSEGV. Resolve the GPU backend only after this host work is finished.
    geometry, Y_fault = D.init_geometry(p)
    Geometry.annotate_params(p, geometry)
    pml_state = PML.build_pml_state(p)
    q_model = Q.build_q_model(p)
    tp_model = TP.build_model(p)
    if tp_model.enabled and p['dt'] > tp_model.dt_limit:
        raise ValueError(
            f"dt={p['dt']:.6g} exceeds thermal diffusion RK4 limit "
            f"{tp_model.dt_limit:.6g}; increase tp_z_max/(tp_nz-1) or reduce cfl")
    p['tp_memory_mib'] = tp_model.memory_mib
    p['tp_dt_limit'] = tp_model.dt_limit
    p['q_memory_mib'] = q_model.memory_mib
    p['coarse_grain_memory_ratio'] = q_model.coarse_grain_memory_ratio

    numba.set_num_threads(p['num_threads'])
    print(f"Numba threads : {numba.get_num_threads()}")

    backend_info = Compute.resolve_backend(p['compute_backend'], p['gpu_device'])
    Compute.annotate_params(p, backend_info)
    if backend_info.resolved == 'cpu' and p['precision'] != 'float64':
        raise NotImplementedError(
            "CPU precision=float32 is not implemented; use precision=float64")
    if backend_info.resolved == 'mps':
        if p['precision'] != 'float32':
            raise NotImplementedError(
                "PyTorch MPS requires precision=float32 in WaveQLab2D")

    run_id = C.make_run_id(p)
    out_dir = os.path.join(root_dir, 'output')
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"{p['output_prefix']}_{run_id}{O.output_extension(p)}")
    if p.get('geometry_report', True):
        Geometry.write_geometry_report(
            os.path.join(
                root_dir, 'knowledge-base', 'reports',
                f"{p['output_prefix']}_{run_id}_geometry_report.md"),
            p, geometry)

    print(f"Run ID        : {run_id}")
    print(f"fric_law      : {p['fric_law']}   mode: {p['mode']}")
    print(f"nx_left={p['nx_left']}  nx_right={p['nx_right']}  ny={p['ny']}  nt={p['nt']}  "
          f"dt={p['dt']:.6f} s  tend={p['tend']} s")
    print(f"dx_left={p['dx_left']:.4f} km  dx_right={p['dx_right']:.4f} km  dy={p['dy']:.4f} km")
    print(
        f"fd_type={p['fd_type']}  sbp_family={p['sbp_family']}  "
        f"fd_order={p['fd_order']}  cfl={p['cfl']}  Lx={p['Lx']} km  Ly={p['Ly']} km"
    )
    print(f"absorbing_method={p['absorbing_method']}  pml_width={p['pml_width']}")
    print(
        f"response={p['response']}  q_storage={p['q_storage']}  "
        f"q_mechanisms={p['q_mechanisms']}  q_memory={q_model.memory_mib:.3f} MiB")
    if tp_model.enabled:
        print(
            f"fault_thermal_model={p['fault_thermal_model']}  tp_nz={p['tp_nz']}  "
            f"tp_memory={tp_model.memory_mib:.3f} MiB")
    print(f"Output        : {out_file}\n")

    grid = M.GridSpec.from_params(p)
    material = M.Material.from_params(p)
    boundaries = M.BoundaryCoefficients.from_params(p)
    source = Src.build_source_spec(p)

    nx = grid.nx
    nx_l = grid.nx_left
    nx_r = grid.nx_right
    ny = grid.ny
    ny_l = grid.ny_left
    ny_r = grid.ny_right
    nf = grid.nf
    nt = grid.nt
    dx = grid.dx
    dx_l = grid.dx_left
    dx_r = grid.dx_right
    dy = grid.dy
    dy_l = grid.dy_left
    dy_r = grid.dy_right
    dt = grid.dt
    fd_order = grid.fd_order
    fd_type_code = grid.fd_type_code
    sbp_family_code = grid.sbp_family_code
    fric_law = p['fric_law']
    Y0 = grid.y0
    iplot = grid.iplot

    rho = material.rho
    mu = material.mu
    twomulam = material.twomulam

    if p['interface'] == 'none':
        fric_flag = K.FRIC_NONE
    elif p['interface'] == 'locked':
        fric_flag = K.FRIC_LOCKED
    else:
        fric_flag = K.FRIC_SW if fric_law == 'SW' else K.FRIC_RS
    mode_int = K.MODE_II if p['mode'] == 'II' else K.MODE_III

    X_l = geometry.X_l
    Y_l = geometry.Y_l
    X_r = geometry.X_r
    Y_r = geometry.Y_r
    Y_arr = geometry.fault_y.copy().astype(np.float64)
    output_window = OW.build_output_window(p, X_l, X_r, Y_r, Y_l)
    OW.annotate_params(p, output_window)
    station_spec = Stations.build_station_spec(p, X_l, X_r, Y_r, Y_l)
    p['_gpu_station_count'] = (
        station_spec.n_stations if station_spec is not None else 0)

    F_l = np.zeros((nx_l, ny_l, nf), dtype=np.float64)
    F_r = np.zeros((nx_r, ny_r, nf), dtype=np.float64)
    aux_l = pml_state.aux_l
    aux_r = pml_state.aux_r
    if q_model.enabled:
        q_l = np.zeros(Q.q_memory_shape(p, 'left'), dtype=np.float64)
        q_r = np.zeros(Q.q_memory_shape(p, 'right'), dtype=np.float64)
        q_id_l, q_id_r = Q.build_coarse_mechanism_ids(p)
    else:
        q_l = np.zeros((1, 1, 1, 1), dtype=np.float64)
        q_r = np.zeros((1, 1, 1, 1), dtype=np.float64)
        q_id_l = np.zeros((1, 1), dtype=np.int64)
        q_id_r = np.zeros((1, 1), dtype=np.int64)

    parameter_coordinate = (
        geometry.fault_s if p['fault_coordinate'] == 'arc_length'
        else geometry.fault_y)
    slip, psi, friction_parameters, fault_output0 = Fault.init_fault_state(
        p, Y_fault, parameter_coordinate,
        fault_nx=geometry.fault_nx, fault_ny=geometry.fault_ny)
    temperature, pressure, rs_vw, total_normal, tp_psi = TP.initialize_state(
        p, tp_model, friction_parameters, parameter_coordinate)
    if tp_psi is not None:
        psi[:] = tp_psi
        fault_output0[:, 5] = psi
    slip_initial = slip.copy()
    psi_initial = psi.copy()

    friction_parameters = np.ascontiguousarray(friction_parameters, dtype=np.float64)
    Y_arr = np.ascontiguousarray(Y_arr, dtype=np.float64)
    r_l = boundaries.left
    r_r = boundaries.right

    if p['resolved_backend'] == 'cuda':
        return _run_cuda_first_slice(
            p, run_id, out_file, geometry, output_window, station_spec,
            friction_parameters, source, pml_state, q_model, tp_model,
            slip, psi, fault_output0, parameter_coordinate,
            temperature, pressure, rs_vw, total_normal)
    if p['resolved_backend'] == 'mps':
        return _run_mps_first_slice(
            p, run_id, out_file, geometry, output_window, station_spec,
            friction_parameters, source, pml_state, q_model, tp_model,
            slip, psi, fault_output0, parameter_coordinate,
            temperature, pressure, rs_vw, total_normal)

    n_snap = (nt + iplot - 1) // iplot
    snap_times = np.empty(n_snap, dtype=np.float64)
    # NCF blocks have different y-dimensions; domain snapshots are not supported
    domain_enabled = Stations.domain_output_enabled(p) and not grid.asymmetric_y
    station_enabled = station_spec is not None
    fault_enabled = Stations.fault_output_enabled(p)
    n_station_samples = (
        Stations.station_sample_count(nt, p['station_stride']) if station_enabled else 0
    )
    station_times = np.empty(n_station_samples, dtype=np.float64) if station_enabled else None

    stream_writer = None
    if p['output_streaming']:
        stream_writer = O.Hdf5StreamWriter(
            out_file, p, run_id, X_l, X_r, Y_r, friction_parameters, n_snap,
            station_spec=station_spec, output_window=output_window, geometry=geometry,
            thermal_model=tp_model)
        FaultOutput = None
        DomainOutput_l = None
        DomainOutput_r = None
        StationOutput = None
        StationDisplacement = None
        SignedFaultOutput = None
        ThermalFaultOutput = None
    else:
        FaultOutput = np.zeros((output_window.ny, nt, 6), dtype=np.float32) if fault_enabled else None
        SignedFaultOutput = (
            np.zeros((output_window.ny, nt, 3), dtype=np.float32)
            if fault_enabled else None)
        ThermalFaultOutput = (
            np.zeros((output_window.ny, nt, 4), dtype=np.float32)
            if fault_enabled and tp_model.enabled else None)
        if domain_enabled:
            DomainOutput_l = np.zeros((output_window.nx_l, output_window.ny, n_snap, nf), dtype=np.float32)
            DomainOutput_r = np.zeros((output_window.nx_r, output_window.ny, n_snap, nf), dtype=np.float32)
        else:
            DomainOutput_l = None
            DomainOutput_r = None
        StationOutput = (
            np.zeros((station_spec.n_stations, n_station_samples, nf), dtype=np.float32)
            if station_enabled else None
        )
        StationDisplacement = (
            np.zeros(
                (station_spec.n_stations, n_station_samples, 2 if p['mode'] == 'II' else 1),
                dtype=np.float32)
            if station_enabled else None)

    previous_station_velocity = (
        np.zeros((station_spec.n_stations, 2 if p['mode'] == 'II' else 1), dtype=np.float64)
        if station_enabled else None)
    station_displacement_state = (
        np.zeros_like(previous_station_velocity) if station_enabled else None)
    previous_station_time = 0.0

    step_time_compute = np.empty(nt, dtype=np.float64)
    step_time_total = np.empty(nt, dtype=np.float64)

    print("JIT warmup ... ", end='', flush=True)
    t_warmup = timeit.default_timer()
    jit_warmup(p)
    print(f"done ({timeit.default_timer() - t_warmup:.1f} s)")

    snap_idx = 0
    t_start_dt = datetime.now()
    start = timeit.default_timer()
    print(f"Start time  : {t_start_dt.strftime('%Y-%m-%d %H:%M:%S')}")

    nuc_flag = Src.nucleation_flag(p)
    use_pml = pml_state.enabled
    q_enabled = q_model.enabled
    use_asym = bool(p.get('asymmetric_x', False))
    use_ncf_y = grid.asymmetric_y
    use_curvilinear = p['geometry'] == 'curvilinear'
    use_tp = tp_model.enabled

    # Build SBP projection operators for nonconforming y grids
    if use_ncf_y:
        if ny_l >= ny_r:
            ny_fine_ncf, ny_coarse_ncf = ny_l, ny_r
            h_f_ncf, h_c_ncf = dy_l, dy_r
            ncf_left_is_fine = True
        else:
            ny_fine_ncf, ny_coarse_ncf = ny_r, ny_l
            h_f_ncf, h_c_ncf = dy_r, dy_l
            ncf_left_is_fine = False
        P_ncf, R_ncf = K.build_projection_2to1(
            grid.fd_order, ny_coarse_ncf, h_f_ncf, h_c_ncf)
    else:
        P_ncf = np.zeros((1, 1), dtype=np.float64)
        R_ncf = np.zeros((1, 1), dtype=np.float64)
        ncf_left_is_fine = True

    if q_enabled and use_pml:
        rk_step = K.rk4_step_pml_q_2d
    elif q_enabled:
        rk_step = K.rk4_step_q_2d
    elif use_ncf_y:
        rk_step = None  # handled inline
    elif use_asym and use_pml:
        rk_step = K.rk4_step_pml_asym_2d if grid.fd_type == 'central' else K.rk4_step_paired_pml_asym_2d
    elif use_asym:
        rk_step = K.rk4_step_asym_2d if grid.fd_type == 'central' else K.rk4_step_paired_asym_2d
    elif use_pml:
        rk_step = K.rk4_step_pml_2d if grid.fd_type == 'central' else K.rk4_step_paired_pml_2d
    else:
        rk_step = K.rk4_step_2d if grid.fd_type == 'central' else K.rk4_step_paired_2d

    for it in range(nt):
        t = it * dt
        t0_compute = timeit.default_timer()

        if use_tp and q_enabled and use_pml and not use_asym:
            K.rk4_step_q_pml_tp_2d(
                F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r,
                slip, psi, temperature, pressure,
                friction_parameters, total_normal, rs_vw, tp_model.gaussian,
                tp_model.alpha_th, tp_model.alpha_hy, tp_model.pressurization,
                tp_model.dz,
                Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, fd_order,
                fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y,
                q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                q_model.n_mech, q_model.storage_code,
                fault_output0)
        elif use_tp and q_enabled and not use_asym:
            K.rk4_step_q_sat_tp_2d(
                F_l, F_r, q_l, q_r, q_id_l, q_id_r,
                slip, psi, temperature, pressure,
                friction_parameters, total_normal, rs_vw, tp_model.gaussian,
                tp_model.alpha_th, tp_model.alpha_hy, tp_model.pressurization,
                tp_model.dz,
                Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, fd_order,
                fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                q_model.n_mech, q_model.storage_code,
                fault_output0)
        elif use_tp and use_asym and use_pml:
            K.rk4_step_pml_asym_tp_2d(
                F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
                friction_parameters, total_normal, rs_vw, tp_model.gaussian,
                tp_model.alpha_th, tp_model.alpha_hy, tp_model.pressurization,
                tp_model.dz,
                Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, fd_order,
                fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y,
                fault_output0)
        elif use_tp and use_asym:
            K.rk4_step_sat_asym_tp_2d(
                F_l, F_r, slip, psi, temperature, pressure,
                friction_parameters, total_normal, rs_vw, tp_model.gaussian,
                tp_model.alpha_th, tp_model.alpha_hy, tp_model.pressurization,
                tp_model.dz,
                Y_arr, Y0, t, nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, fd_order,
                fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                fault_output0)
        elif use_tp and use_pml:
            K.rk4_step_pml_tp_2d(
                F_l, F_r, aux_l, aux_r, slip, psi, temperature, pressure,
                friction_parameters, total_normal, rs_vw, tp_model.gaussian,
                tp_model.alpha_th, tp_model.alpha_hy, tp_model.pressurization,
                tp_model.dz,
                Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, fd_order,
                fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y,
                fault_output0)
        elif use_tp:
            K.rk4_step_sat_tp_2d(
                F_l, F_r, slip, psi, temperature, pressure,
                friction_parameters, total_normal, rs_vw, tp_model.gaussian,
                tp_model.alpha_th, tp_model.alpha_hy, tp_model.pressurization,
                tp_model.dz,
                Y_arr, Y0, t, nx, ny, nf, dx, dy, dt, fd_order,
                fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                fault_output0)
        elif use_curvilinear:
            q_data = None
            if q_enabled:
                q_data = (
                    q_l, q_r, q_id_l, q_id_r,
                    q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                    q_model.n_mech, q_model.storage_code)
            pml_data = None
            if use_pml:
                pml_data = (
                    aux_l, aux_r,
                    pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y)
            fault_coordinate = (
                geometry.fault_s if p['fault_coordinate'] == 'arc_length'
                else geometry.fault_y)
            K.rk4_step_curvilinear(
                F_l, F_r, slip, psi, friction_parameters,
                fault_coordinate, Y0, t, dt, geometry,
                fd_order, fd_type_code, sbp_family_code, r_l, r_r,
                rho, twomulam, mu, mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source, fault_output0, q_data=q_data, pml_data=pml_data)
        elif q_enabled and use_pml:
            rk_step(
                F_l, F_r, aux_l, aux_r, q_l, q_r, q_id_l, q_id_r, slip, psi,
                friction_parameters, Y_arr, Y0, t,
                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y,
                q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                q_model.n_mech, q_model.storage_code,
                fault_output0)
        elif q_enabled:
            rk_step(
                F_l, F_r, q_l, q_r, q_id_l, q_id_r, slip, psi,
                friction_parameters, Y_arr, Y0, t,
                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                q_model.tau_p, q_model.weight_p, q_model.tau_s, q_model.weight_s,
                q_model.n_mech, q_model.storage_code,
                fault_output0)
        elif use_ncf_y:
            if ncf_left_is_fine:
                K.rk4_step_ncf_2d(
                    F_l, F_r, slip, psi, friction_parameters, Y_arr, Y0, t,
                    P_ncf, R_ncf,
                    nx_l, nx_r, ny_l, ny_r, nf,
                    dx_l, dx_r, dy_l, dy_r, dt, grid.fd_order,
                    fd_type_code, sbp_family_code,
                    r_l, r_r,
                    rho, twomulam, mu,
                    mode_int, fric_flag, nuc_flag,
                    float(p['rs_nucleation_radius']),
                    float(p['rs_nucleation_stress']),
                    float(p['rs_nucleation_rise_time']),
                    source.type_flag,
                    source.x0, source.y0, source.t0, source.duration,
                    source.moment, source.moment_tensor,
                    fault_output0)
            else:
                # right is finer: swap blocks so NCF kernel always sees left=fine
                K.rk4_step_ncf_2d(
                    F_r, F_l, slip, psi, friction_parameters, Y_arr, Y0, t,
                    P_ncf, R_ncf,
                    nx_r, nx_l, ny_r, ny_l, nf,
                    dx_r, dx_l, dy_r, dy_l, dt, grid.fd_order,
                    fd_type_code, sbp_family_code,
                    r_r, r_l,
                    rho, twomulam, mu,
                    mode_int, fric_flag, nuc_flag,
                    float(p['rs_nucleation_radius']),
                    float(p['rs_nucleation_stress']),
                    float(p['rs_nucleation_rise_time']),
                    source.type_flag,
                    source.x0, source.y0, source.t0, source.duration,
                    source.moment, source.moment_tensor,
                    fault_output0)
        elif use_asym and use_pml:
            rk_step(
                F_l, F_r, aux_l, aux_r, slip, psi,
                friction_parameters, Y_arr, Y0, t,
                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y,
                fault_output0)
        elif use_asym:
            rk_step(
                F_l, F_r, slip, psi,
                friction_parameters, Y_arr, Y0, t,
                nx_l, nx_r, ny, nf, dx_l, dx_r, dy, dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                fault_output0)
        elif use_pml:
            rk_step(
                F_l, F_r, aux_l, aux_r, slip, psi,
                friction_parameters, Y_arr, Y0, t,
                nx, ny, nf, dx, dy, dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                pml_state.sigma_x_l, pml_state.sigma_x_r, pml_state.sigma_y,
                fault_output0)
        else:
            rk_step(
                F_l, F_r, slip, psi,
                friction_parameters, Y_arr, Y0, t,
                nx, ny, nf, dx, dy, dt, fd_order,
                fd_type_code, sbp_family_code,
                r_l, r_r,
                rho, twomulam, mu,
                mode_int, fric_flag, nuc_flag,
                float(p['rs_nucleation_radius']),
                float(p['rs_nucleation_stress']),
                float(p['rs_nucleation_rise_time']),
                source.type_flag,
                source.x0, source.y0, source.t0, source.duration,
                source.moment, source.moment_tensor,
                fault_output0)

        if p['interface'] != 'dynamic_rupture':
            slip[:] = slip_initial
            psi[:] = psi_initial

        step_time_compute[it] = timeit.default_timer() - t0_compute

        ny_fault = len(slip)
        if stream_writer is None and FaultOutput is not None:
            fault_frame = np.empty((ny_fault, 6), dtype=np.float32)
            fault_frame[:, 0:4] = fault_output0[:, 0:4].astype(np.float32)
            fault_frame[:, 4] = slip.astype(np.float32)
            fault_frame[:, 5] = psi.astype(np.float32)
            FaultOutput[:, it, :] = OW.crop_fault(fault_frame, output_window)
            shear_sign = np.sign(fault_output0[:, 3])
            shear_sign[shear_sign == 0.0] = 1.0
            signed_rate = shear_sign * fault_output0[:, 1]
            signed_fault_frame = np.column_stack(
                (shear_sign * slip, signed_rate, fault_output0[:, 3])).astype(np.float32)
            SignedFaultOutput[:, it, :] = OW.crop_fault(
                signed_fault_frame, output_window)
            if ThermalFaultOutput is not None:
                thermal_frame = np.empty((ny_fault, 4), dtype=np.float32)
                K.thermal_fault_diagnostics(
                    thermal_frame, temperature, pressure, total_normal, fault_output0)
                ThermalFaultOutput[:, it, :] = OW.crop_fault(
                    thermal_frame, output_window)
        elif stream_writer is not None:
            shear_sign = np.sign(fault_output0[:, 3])
            shear_sign[shear_sign == 0.0] = 1.0
            signed_rate = shear_sign * fault_output0[:, 1]
            signed_fault_frame = np.column_stack(
                (shear_sign * slip, signed_rate, fault_output0[:, 3]))
            stream_thermal_frame = None
            if use_tp:
                stream_thermal_frame = np.empty((ny, 4), dtype=np.float32)
                K.thermal_fault_diagnostics(
                    stream_thermal_frame, temperature, pressure,
                    total_normal, fault_output0)
            stream_writer.write_fault_step(
                it, fault_output0, slip, psi, signed_fault_frame,
                thermal_frame=stream_thermal_frame)

        if station_enabled and it % int(p['station_stride']) == 0:
            station_idx = it // int(p['station_stride'])
            station_times[station_idx] = (it + 1) * dt
            station_frame = Stations.sample_stations(
                F_l, F_r, station_spec, p['station_interpolation'])
            velocity = (
                station_frame[:, :2].astype(np.float64)
                if p['mode'] == 'II'
                else station_frame[:, :1].astype(np.float64))
            sample_time = station_times[station_idx]
            station_displacement_state += (
                0.5 * (previous_station_velocity + velocity)
                * (sample_time - previous_station_time))
            previous_station_velocity[:, :] = velocity
            previous_station_time = sample_time
            if stream_writer is None:
                StationOutput[:, station_idx, :] = station_frame
                StationDisplacement[:, station_idx, :] = (
                    station_displacement_state.astype(np.float32))
            else:
                stream_writer.write_station_step(
                    station_idx, station_frame, station_times[station_idx],
                    station_displacement_state)

        if domain_enabled and it % iplot == 0:
            snap_times[snap_idx] = (it + 1) * dt
            if stream_writer is None:
                DomainOutput_l[:, :, snap_idx, :] = OW.crop_left(
                    F_l, output_window).astype(np.float32)
                DomainOutput_r[:, :, snap_idx, :] = OW.crop_right(
                    F_r, output_window).astype(np.float32)
            else:
                stream_writer.write_domain_snapshot(snap_idx, F_l, F_r, snap_times[snap_idx])
            snap_idx += 1

        step_time_total[it] = timeit.default_timer() - t0_compute

        print(f"  step {it+1:>6d}/{nt}  t={t+dt:.4f}s  "
              f"step_ms={step_time_compute[it]*1e3:.2f}", flush=True)

    snap_times = snap_times[:snap_idx]
    if stream_writer is None and domain_enabled:
        DomainOutput_l = DomainOutput_l[:, :, :snap_idx, :]
        DomainOutput_r = DomainOutput_r[:, :, :snap_idx, :]
    if station_enabled:
        station_times = station_times[:station_idx + 1]
        if stream_writer is None:
            StationOutput = StationOutput[:, :station_idx + 1, :]
            StationDisplacement = StationDisplacement[:, :station_idx + 1, :]

    wall = timeit.default_timer() - start
    t_end_dt = datetime.now()
    print(f"\nEnd time    : {t_end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"total simulation time  = {wall:.2f} s")
    print(f"mean step (compute)    = {step_time_compute.mean()*1e3:.3f} ms")
    print(f"mean step (total)      = {step_time_total.mean()*1e3:.3f} ms")
    print(f"fd type                = {grid.fd_type}")
    print(f"SBP family             = {grid.sbp_family}")
    print(f"finite-difference order = {fd_order}")
    print(f"grid                   = {nx_l} x {ny} (left), {nx_r} x {ny} (right)")
    print(f"threads                = {numba.get_num_threads()}")

    if stream_writer is None:
        timing_file = O.save_outputs(
            out_file, p, run_id, wall, step_time_compute, step_time_total,
            DomainOutput_l, DomainOutput_r, snap_times, FaultOutput,
            friction_parameters, X_l, X_r, Y_r,
            station_output=StationOutput,
            station_times=station_times,
            station_spec=station_spec,
            output_window=output_window,
            geometry=geometry,
            thermal_fault_output=ThermalFaultOutput,
            thermal_z=tp_model.z if tp_model.enabled else None,
            signed_fault_output=SignedFaultOutput,
            station_displacement=StationDisplacement)
    else:
        timing_file = stream_writer.finalize(wall, step_time_compute, step_time_total)

    print(f"Saved: {out_file}")
    if timing_file is not None:
        print(f"Saved: {timing_file}")
    if p.get('scec_export', False):
        export_dir = p['scec_output_dir']
        if str(export_dir).strip().lower() == 'auto':
            export_dir = os.path.join(
                root_dir, 'scec_output', f"{p['output_prefix']}_{run_id}")
        module_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'SCEC', 'export_scec.py')
        spec = importlib.util.spec_from_file_location('waveqlab_scec_export', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        manifest = module.export_package(
            p['scec_problem'], out_file, export_dir,
            author=p['scec_author'], overwrite=True,
            validate=p['scec_validate'], make_zip=True,
            time_stride=p['scec_time_stride'])
        print(f"Saved: {manifest}")
    return out_file
