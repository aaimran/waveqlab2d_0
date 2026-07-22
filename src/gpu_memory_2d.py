"""Feature-aware device-memory estimates for the CUDA backend."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MemoryEstimate:
    components: dict[str, int]
    total_bytes: int

    @property
    def total_mib(self):
        return self.total_bytes / 1024.0**2

    def report(self):
        lines = [
            f"{name}: {value / 1024.0**2:.3f} MiB"
            for name, value in self.components.items()
            if value
        ]
        lines.append(f"total: {self.total_mib:.3f} MiB")
        return "\n".join(lines)


def _bytes(count, dtype):
    return int(count) * np.dtype(dtype).itemsize


def estimate_device_memory(p):
    dtype = np.float64 if p["precision"] == "float64" else np.float32
    scalar_bytes = np.dtype(dtype).itemsize
    nx_total = int(p["nx_left"]) + int(p["nx_right"])
    ny = int(p["ny"])
    nf = int(p["nf"])
    points = nx_total * ny
    state = points * nf * scalar_bytes

    derivative_buffers = 2 if p["fd_type"] == "central" else 4
    if p["geometry"] == "curvilinear":
        derivative_buffers += 4
    components = {
        "physical_rk": 4 * state,
        "derivatives": derivative_buffers * state,
        # Slip/psi state and RK work (8), parameters (13), diagnostics and
        # stage-1 diagnostics (12), plus fault coordinates (1).
        "fault_state": _bytes(ny * 35, dtype),
        "boundary_and_source": _bytes(64 + nx_total + ny, dtype),
        "station_index": 0,
        "station_history": 0,
        "fault_history": 0,
        "geometry": 0,
        "pml": 0,
        "q_memory": 0,
        "thermal": 0,
        "thermal_history": 0,
        "output_staging": 0,
    }

    if p["geometry"] == "curvilinear":
        # X, Y, J, and four metric terms for each block.
        components["geometry"] = 7 * points * scalar_bytes

    if p["absorbing_method"] == "pml":
        # Current full-grid unsplit PML has 2*nf variables plus low-memory RK.
        pml_state = points * (2 * nf) * scalar_bytes
        components["pml"] = 4 * pml_state

    if p["response"] != "elastic":
        mechanisms = 1 if p["q_storage"] == "coarse_grained" else int(p["q_mechanisms"])
        q_components = 3 if p["mode"] == "II" else 2
        q_state = points * mechanisms * q_components * scalar_bytes
        components["q_memory"] = 4 * q_state
        if p["q_storage"] == "coarse_grained":
            components["q_memory"] += points * np.dtype(np.int32).itemsize

    if p["fault_thermal_model"] == "thermal_pressurization":
        tp_state = 2 * ny * int(p["tp_nz"]) * scalar_bytes
        components["thermal"] = 4 * tp_state
        components["thermal_history"] = _bytes(
            ny * int(p["nt"]) * 4, np.float32)

    output_mode = p["output_mode"]
    station_enabled = output_mode in (
        "stations", "domain_and_stations", "subdomain_and_stations")
    if station_enabled:
        n_stations = int(p.get("_gpu_station_count", 0))
        n_samples = 1 if p.get("output_streaming", False) else (
            (int(p["nt"]) + int(p["station_stride"]) - 1)
            // int(p["station_stride"]))
        components["station_history"] = _bytes(
            n_stations * n_samples * nf, np.float32)
        components["station_index"] = _bytes(10 * n_stations, np.int64)

    fault_enabled = (
        output_mode != "stations"
        or bool(p.get("station_include_fault", True)))
    if fault_enabled:
        components["fault_history"] = _bytes(
            ny * (1 if p.get("output_streaming", False) else int(p["nt"])) * 6,
            np.float32)

    output_points = points
    if output_mode in ("subdomain", "subdomain_and_stations"):
        output_points = int(p.get("output_nx_l", p["nx_left"])) * int(
            p.get("output_ny", ny))
        output_points += int(p.get("output_nx_r", p["nx_right"])) * int(
            p.get("output_ny", ny))
    if output_mode != "stations":
        components["output_staging"] = (
            int(p["gpu_output_buffers"]) * output_points * nf
            * np.dtype(np.float32).itemsize)

    total = sum(components.values())
    return MemoryEstimate(components, total)


def enforce_memory_limit(estimate, free_bytes, fraction):
    limit = int(float(fraction) * int(free_bytes))
    if estimate.total_bytes > limit:
        raise MemoryError(
            "CUDA memory admission failed: "
            f"estimated {estimate.total_mib:.3f} MiB exceeds "
            f"{limit / 1024.0**2:.3f} MiB allowed\n{estimate.report()}")
    return limit
