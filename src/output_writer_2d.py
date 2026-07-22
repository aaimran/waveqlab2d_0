"""Output archive writing for WaveQLab 2D simulations."""

import json
import os

import numba
import numpy as np

import output_window_2d as OW


def output_extension(p):
    """Return the main output file extension for the configured output format."""
    if p.get('output_format', 'npz') == 'hdf5':
        return '.h5'
    return '.npz'


def _compression_enabled(p):
    return p.get('output_compression', 'compressed') == 'compressed'


def _metadata(p, run_id, wall, step_time_compute, step_time_total):
    metadata = {k: v for k, v in p.items()}
    metadata['run_id'] = run_id
    metadata['wall_time_s'] = wall
    metadata['mean_step_compute_ms'] = float(step_time_compute.mean() * 1e3)
    metadata['mean_step_total_ms'] = float(step_time_total.mean() * 1e3)
    metadata['numba_threads'] = numba.get_num_threads()
    return metadata


def save_outputs(out_file, p, run_id, wall, step_time_compute, step_time_total,
                 DomainOutput_l, DomainOutput_r, snap_times, FaultOutput,
                 friction_parameters, X_l, X_r, Y_r,
                 station_output=None, station_times=None, station_spec=None,
                 output_window=None, geometry=None,
                 thermal_fault_output=None, thermal_z=None,
                 signed_fault_output=None, station_displacement=None):
    """Save main simulation output and timing output. Returns timing file path."""
    metadata = _metadata(p, run_id, wall, step_time_compute, step_time_total)
    if station_spec is not None:
        metadata['n_stations'] = station_spec.n_stations
        metadata['n_station_samples'] = int(0 if station_times is None else len(station_times))

    nt = p['nt']
    dt = p['dt']
    if output_window is None:
        output_window = OW.build_output_window(
            p, X_l, X_r, Y_r, None if geometry is None else geometry.Y_l)
    y_fault = (
        output_window.y if geometry is None
        else geometry.fault_y[output_window.j])
    x_l = output_window.x_l
    x_r = output_window.x_r

    archive = dict(
        friction_parameters=friction_parameters.astype(np.float32),
        x_l=x_l.astype(np.float32),
        x_r=x_r.astype(np.float32),
        y_fault=y_fault.astype(np.float32),
        time=(np.arange(1, nt + 1) * dt).astype(np.float32),
        metadata=json.dumps(metadata, default=str),
    )
    if DomainOutput_l is not None:
        archive['DomainOutput_l'] = DomainOutput_l
        archive['DomainOutput_r'] = DomainOutput_r
        archive['snap_times'] = snap_times.astype(np.float32)
    if FaultOutput is not None:
        archive['FaultOutput'] = FaultOutput
        archive['fault_fields'] = np.asarray(
            (
                'normal_velocity_jump_abs',
                'slip_rate_abs',
                'normal_traction_signed_MPa',
                'shear_traction_signed_MPa',
                'slip_abs_m',
                'state_variable',
            ),
            dtype='S')
    if signed_fault_output is not None:
        archive['SignedFaultOutput'] = signed_fault_output
        archive['signed_fault_fields'] = np.asarray(
            ('fault_parallel_slip_m', 'fault_parallel_slip_rate_m_s',
             'fault_parallel_shear_traction_MPa'),
            dtype='S')
    if thermal_fault_output is not None:
        archive['ThermalFaultOutput'] = thermal_fault_output
        archive['thermal_z'] = np.asarray(thermal_z, dtype=np.float32)
        archive['thermal_fault_fields'] = np.asarray(
            (
                'temperature_K',
                'pore_pressure_MPa',
                'effective_normal_stress_MPa',
                'heat_rate_MW_m2',
            ),
            dtype='S')
    if station_output is not None:
        archive.update(_station_archive_arrays(
            station_output, station_times, station_spec, station_displacement))
    if geometry is not None and geometry.kind == 'curvilinear':
        archive.update(
            X_l=geometry.X_l[output_window.i_l, output_window.j].astype(np.float32),
            Y_l=geometry.Y_l[output_window.i_l, output_window.j].astype(np.float32),
            X_r=geometry.X_r[output_window.i_r, output_window.j].astype(np.float32),
            Y_r=geometry.Y_r[output_window.i_r, output_window.j].astype(np.float32),
            output_mask_l=output_window.mask_l,
            output_mask_r=output_window.mask_r,
            fault_x=geometry.fault_x[output_window.j].astype(np.float32),
            fault_y=geometry.fault_y[output_window.j].astype(np.float32),
            fault_s=geometry.fault_s[output_window.j].astype(np.float32),
            fault_nx=geometry.fault_nx[output_window.j].astype(np.float32),
            fault_ny=geometry.fault_ny[output_window.j].astype(np.float32),
            fault_tx=geometry.fault_tx[output_window.j].astype(np.float32),
            fault_ty=geometry.fault_ty[output_window.j].astype(np.float32),
        )

    savez = np.savez_compressed if _compression_enabled(p) else np.savez
    savez(out_file, **archive)

    return save_timing(out_file, p, run_id, wall, step_time_compute, step_time_total)


def save_timing(out_file, p, run_id, wall, step_time_compute, step_time_total):
    """Save timing archive and return its path."""
    if not p.get('output_timing', True):
        return None
    out_dir = os.path.dirname(out_file)
    timing_dir = os.path.join(out_dir, 'timing')
    os.makedirs(timing_dir, exist_ok=True)
    timing_file = os.path.join(timing_dir, f"{p['output_prefix']}_{run_id}_timing.npz")
    nt = p['nt']
    dt = p['dt']
    savez = np.savez_compressed if _compression_enabled(p) else np.savez
    savez(
        timing_file,
        step_time_compute=step_time_compute,
        step_time_total=step_time_total,
        step_time_overhead=step_time_total - step_time_compute,
        metadata=json.dumps(dict(
            run_id=run_id,
            output_prefix=p['output_prefix'],
            fric_law=p['fric_law'],
            nx=p['nx'],
            ny=p['ny'],
            nt=nt,
            dt=dt,
            wall_time_s=wall,
            mean_step_compute_ms=float(step_time_compute.mean() * 1e3),
            mean_step_total_ms=float(step_time_total.mean() * 1e3),
            numba_threads=numba.get_num_threads(),
            requested_backend=p.get('requested_backend', p.get('compute_backend', 'cpu')),
            resolved_backend=p.get('resolved_backend', 'cpu'),
            precision=p.get('precision', 'float64'),
            gpu_name=p.get('gpu_name', 'cpu'),
            device_memory_estimate=p.get('device_memory_estimate', 0),
        ), default=str),
    )
    return timing_file


def _station_archive_arrays(
        station_output, station_times, station_spec, station_displacement=None):
    archive = dict(
        StationOutput=station_output,
        station_times=np.asarray(station_times, dtype=np.float32),
        station_names=np.asarray(station_spec.names, dtype='S'),
        station_x=station_spec.x.astype(np.float32),
        station_y=station_spec.y.astype(np.float32),
        station_side=station_spec.sides.astype(np.int32),
        station_i=station_spec.i.astype(np.int32),
        station_j=station_spec.j.astype(np.int32),
        station_i0=station_spec.i0.astype(np.int32),
        station_j0=station_spec.j0.astype(np.int32),
        station_i1=station_spec.i1.astype(np.int32),
        station_j1=station_spec.j1.astype(np.int32),
        station_wx=station_spec.wx.astype(np.float32),
        station_wy=station_spec.wy.astype(np.float32),
        station_component=np.asarray(station_spec.components, dtype='S'),
    )
    archive['station_fields'] = np.asarray(
        ('vx', 'vy', 'sxx', 'syy', 'sxy') if station_output.shape[2] == 5
        else ('vz', 'sxz', 'syz'),
        dtype='S')
    if station_displacement is not None:
        archive['StationDisplacement'] = station_displacement
        archive['station_displacement_fields'] = np.asarray(
            ('ux', 'uy') if station_displacement.shape[2] == 2 else ('uz',),
            dtype='S')
        archive['station_displacement_method'] = np.asarray(
            'trapezoidal_integration_of_station_velocity')
    return archive


class Hdf5StreamWriter:
    """Streaming HDF5 writer for production-scale simulations."""

    def __init__(self, out_file, p, run_id, X_l, X_r, Y_r, friction_parameters, n_snap,
                 station_spec=None, output_window=None, geometry=None, thermal_model=None):
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError(
                "output_streaming=true requires h5py. Install with "
                "`python -m pip install -e '.[hdf5]'`.") from exc

        self.out_file = out_file
        self.p = p
        self.run_id = run_id
        self.station_spec = station_spec
        self.geometry = geometry
        self.output_window = output_window or OW.build_output_window(
            p, X_l, X_r, Y_r, None if geometry is None else geometry.Y_l)
        self.h5 = h5py.File(out_file, 'w')
        self._closed = False

        compression = 'gzip' if _compression_enabled(p) else None
        compression_opts = 4 if compression else None
        nx_l = self.output_window.nx_l
        nx_r = self.output_window.nx_r
        ny = self.output_window.ny
        nf = p['nf']
        nt = p['nt']
        dt = p['dt']

        if p.get('output_mode', 'domain') in (
            'domain',
            'domain_and_stations',
            'subdomain',
            'subdomain_and_stations',
        ):
            self.h5.create_dataset(
                'DomainOutput_l', shape=(nx_l, ny, n_snap, nf), dtype='f4',
                chunks=(nx_l, ny, 1, nf), compression=compression,
                compression_opts=compression_opts)
            self.h5.create_dataset(
                'DomainOutput_r', shape=(nx_r, ny, n_snap, nf), dtype='f4',
                chunks=(nx_r, ny, 1, nf), compression=compression,
                compression_opts=compression_opts)
            self.h5.create_dataset('snap_times', shape=(n_snap,), dtype='f4')
        if p.get('output_mode', 'domain') != 'stations' or p.get('station_include_fault', True):
            self.h5.create_dataset(
                'FaultOutput', shape=(ny, nt, 6), dtype='f4',
                chunks=(ny, 1, 6), compression=compression,
                compression_opts=compression_opts)
            self.h5.create_dataset(
                'SignedFaultOutput', shape=(ny, nt, 3), dtype='f4',
                chunks=(ny, 1, 3), compression=compression,
                compression_opts=compression_opts)
            self.h5.create_dataset(
                'fault_fields',
                data=np.asarray(
                    ('normal_velocity_jump_abs', 'slip_rate_abs',
                     'normal_traction_signed_MPa', 'shear_traction_signed_MPa',
                     'slip_abs_m', 'state_variable'),
                    dtype='S'))
            self.h5.create_dataset(
                'signed_fault_fields',
                data=np.asarray(
                    ('fault_parallel_slip_m', 'fault_parallel_slip_rate_m_s',
                     'fault_parallel_shear_traction_MPa'),
                    dtype='S'))
            if thermal_model is not None and thermal_model.enabled:
                self.h5.create_dataset(
                    'ThermalFaultOutput', shape=(ny, nt, 4), dtype='f4',
                    chunks=(ny, 1, 4), compression=compression,
                    compression_opts=compression_opts)
                self.h5.create_dataset(
                    'thermal_z', data=np.asarray(thermal_model.z, dtype=np.float32))
                from thermal_pressurization_2d import THERMAL_FAULT_FIELDS
                self.h5.create_dataset(
                    'thermal_fault_fields',
                    data=np.asarray(THERMAL_FAULT_FIELDS, dtype='S'))
        self._has_thermal = (
            thermal_model is not None and thermal_model.enabled
            and 'ThermalFaultOutput' in self.h5)
        if station_spec is not None:
            n_station_samples = station_spec.n_samples
            self.h5.create_dataset(
                'StationOutput',
                shape=(station_spec.n_stations, n_station_samples, nf),
                dtype='f4',
                chunks=(station_spec.n_stations, 1, nf),
                compression=compression,
                compression_opts=compression_opts)
            displacement_components = 2 if p['mode'] == 'II' else 1
            self.h5.create_dataset(
                'StationDisplacement',
                shape=(station_spec.n_stations, n_station_samples, displacement_components),
                dtype='f4',
                chunks=(station_spec.n_stations, 1, displacement_components),
                compression=compression,
                compression_opts=compression_opts)
            self.h5.create_dataset(
                'station_fields',
                data=np.asarray(
                    ('vx', 'vy', 'sxx', 'syy', 'sxy') if nf == 5
                    else ('vz', 'sxz', 'syz'),
                    dtype='S'))
            self.h5.create_dataset(
                'station_displacement_fields',
                data=np.asarray(
                    ('ux', 'uy') if displacement_components == 2 else ('uz',),
                    dtype='S'))
            self.h5.create_dataset(
                'station_displacement_method',
                data=np.asarray(
                    'trapezoidal_integration_of_station_velocity', dtype='S'))
            self.h5.create_dataset('station_times', shape=(n_station_samples,), dtype='f4')
            self.h5.create_dataset('station_names', data=np.asarray(station_spec.names, dtype='S'))
            self.h5.create_dataset('station_x', data=station_spec.x.astype(np.float32))
            self.h5.create_dataset('station_y', data=station_spec.y.astype(np.float32))
            self.h5.create_dataset('station_side', data=station_spec.sides.astype(np.int32))
            self.h5.create_dataset('station_i', data=station_spec.i.astype(np.int32))
            self.h5.create_dataset('station_j', data=station_spec.j.astype(np.int32))
            self.h5.create_dataset('station_i0', data=station_spec.i0.astype(np.int32))
            self.h5.create_dataset('station_j0', data=station_spec.j0.astype(np.int32))
            self.h5.create_dataset('station_i1', data=station_spec.i1.astype(np.int32))
            self.h5.create_dataset('station_j1', data=station_spec.j1.astype(np.int32))
            self.h5.create_dataset('station_wx', data=station_spec.wx.astype(np.float32))
            self.h5.create_dataset('station_wy', data=station_spec.wy.astype(np.float32))
            self.h5.create_dataset(
                'station_component', data=np.asarray(station_spec.components, dtype='S'))
        self.h5.create_dataset(
            'friction_parameters', data=friction_parameters.astype(np.float32),
            compression=compression, compression_opts=compression_opts)
        self.h5.create_dataset('x_l', data=self.output_window.x_l.astype(np.float32))
        self.h5.create_dataset('x_r', data=self.output_window.x_r.astype(np.float32))
        y_fault = (
            self.output_window.y
            if geometry is None
            else geometry.fault_y[self.output_window.j])
        self.h5.create_dataset('y_fault', data=y_fault.astype(np.float32))
        if geometry is not None and geometry.kind == 'curvilinear':
            window = self.output_window
            self.h5.create_dataset(
                'X_l', data=geometry.X_l[window.i_l, window.j].astype(np.float32))
            self.h5.create_dataset(
                'Y_l', data=geometry.Y_l[window.i_l, window.j].astype(np.float32))
            self.h5.create_dataset(
                'X_r', data=geometry.X_r[window.i_r, window.j].astype(np.float32))
            self.h5.create_dataset(
                'Y_r', data=geometry.Y_r[window.i_r, window.j].astype(np.float32))
            self.h5.create_dataset('output_mask_l', data=window.mask_l)
            self.h5.create_dataset('output_mask_r', data=window.mask_r)
            for name in ('fault_x', 'fault_y', 'fault_s', 'fault_nx', 'fault_ny',
                         'fault_tx', 'fault_ty'):
                self.h5.create_dataset(
                    name, data=getattr(geometry, name)[window.j].astype(np.float32))
        self.h5.create_dataset('time', data=(np.arange(1, nt + 1) * dt).astype(np.float32))
        self.h5.attrs['metadata'] = json.dumps(dict(p, run_id=run_id), default=str)

    def write_fault_step(self, it, fault_output0, slip, psi, signed_fault=None,
                          thermal_frame=None):
        if 'FaultOutput' not in self.h5:
            return
        full = np.empty((self.p['ny'], 6), dtype=np.float32)
        full[:, 0:4] = fault_output0[:, 0:4].astype(np.float32)
        full[:, 4] = slip.astype(np.float32)
        full[:, 5] = psi.astype(np.float32)
        frame = OW.crop_fault(full, self.output_window)
        self.h5['FaultOutput'][:, it, :] = frame
        if signed_fault is not None and 'SignedFaultOutput' in self.h5:
            self.h5['SignedFaultOutput'][:, it, :] = OW.crop_fault(
                signed_fault.astype(np.float32), self.output_window)
        if thermal_frame is not None and self._has_thermal:
            self.h5['ThermalFaultOutput'][:, it, :] = OW.crop_fault(
                thermal_frame.astype(np.float32), self.output_window)

    def write_domain_snapshot(self, snap_idx, F_l, F_r, snap_time):
        if 'DomainOutput_l' not in self.h5:
            return
        self.h5['DomainOutput_l'][:, :, snap_idx, :] = OW.crop_left(
            F_l, self.output_window).astype(np.float32)
        self.h5['DomainOutput_r'][:, :, snap_idx, :] = OW.crop_right(
            F_r, self.output_window).astype(np.float32)
        self.h5['snap_times'][snap_idx] = np.float32(snap_time)

    def write_station_step(
            self, sample_idx, station_frame, station_time,
            station_displacement=None):
        if 'StationOutput' not in self.h5:
            return
        self.h5['StationOutput'][:, sample_idx, :] = station_frame.astype(np.float32)
        self.h5['station_times'][sample_idx] = np.float32(station_time)
        if station_displacement is not None:
            self.h5['StationDisplacement'][:, sample_idx, :] = (
                station_displacement.astype(np.float32))

    def finalize(self, wall, step_time_compute, step_time_total):
        metadata = _metadata(self.p, self.run_id, wall, step_time_compute, step_time_total)
        if self.station_spec is not None:
            metadata['n_stations'] = self.station_spec.n_stations
            metadata['n_station_samples'] = self.station_spec.n_samples
        self.h5.attrs['metadata'] = json.dumps(metadata, default=str)
        self.h5.flush()
        self.h5.close()
        self._closed = True
        return save_timing(
            self.out_file, self.p, self.run_id, wall, step_time_compute, step_time_total)

    def close(self):
        if not self._closed:
            self.h5.close()
            self._closed = True
