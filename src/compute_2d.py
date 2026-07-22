"""Compute-backend discovery and selection."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata


@dataclass(frozen=True)
class BackendInfo:
    requested: str
    resolved: str
    available: bool
    device_index: int | None = None
    device_name: str = "cpu"
    device_uuid: str = "none"
    compute_capability: str = "none"
    driver_version: str = "none"
    package_version: str = "none"
    total_memory: int = 0
    free_memory: int = 0


def _package_version():
    for name in ("numba-cuda", "numba_cuda"):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "builtin-numba-cuda"


def _cuda_module():
    try:
        from numba import cuda
    except (ImportError, OSError):
        return None
    return cuda


def cuda_available():
    cuda = _cuda_module()
    if cuda is None:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def _torch_module():
    try:
        import torch
    except (ImportError, OSError):
        return None
    return torch


def mps_available():
    """Return True if PyTorch reports a usable MPS device.

    Note: importing torch before the first Numba OpenMP JIT can SIGSEGV on
    macOS. Callers that still need Numba (e.g. geometry metrics) must finish
    that work before resolve_backend() imports torch.
    """
    torch = _torch_module()
    if torch is None:
        return False
    try:
        return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
    except Exception:
        return False


def _text(value, fallback="unknown"):
    if value is None:
        return fallback
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def resolve_backend(requested="cpu", device="auto"):
    requested = str(requested).strip().lower()
    if requested == "cpu":
        return BackendInfo(requested, "cpu", True)

    cuda_is_available = cuda_available()
    mps_is_available = mps_available()
    if requested == "auto" and not cuda_is_available and mps_is_available:
        requested = "mps"
    elif requested == "auto" and not cuda_is_available:
        return BackendInfo(requested, "cpu", True)
    if requested == "mps":
        if not mps_is_available:
            raise RuntimeError(
                "compute_backend=mps requires Apple silicon, a Metal-capable "
                "macOS environment, and PyTorch with MPS support")
        torch = _torch_module()
        return BackendInfo(
            requested="mps",
            resolved="mps",
            available=True,
            device_index=0,
            device_name="Apple Metal MPS",
            package_version=str(torch.__version__),
        )
    if not cuda_is_available:
        raise RuntimeError(
            "compute_backend=cuda requires an available NVIDIA CUDA device "
            "and a working numba-cuda installation")

    cuda = _cuda_module()
    device_index = 0 if str(device).lower() == "auto" else int(device)
    if getattr(cuda.config, "ENABLE_CUDASIM", False):
        return BackendInfo(
            requested=requested,
            resolved="cuda",
            available=True,
            device_index=device_index,
            device_name="CUDA simulator",
            package_version=_package_version(),
            total_memory=1 << 50,
            free_memory=1 << 50,
        )
    try:
        cuda.select_device(device_index)
        current = cuda.get_current_device()
        context = cuda.current_context()
        free_memory, total_memory = context.get_memory_info()
    except Exception as exc:
        raise RuntimeError(f"cannot select CUDA device {device_index}: {exc}") from exc

    capability = getattr(current, "compute_capability", None)
    capability_text = (
        ".".join(str(part) for part in capability)
        if isinstance(capability, tuple) else _text(capability, "unknown"))
    uuid = getattr(current, "uuid", None)
    return BackendInfo(
        requested=requested,
        resolved="cuda",
        available=True,
        device_index=device_index,
        device_name=_text(getattr(current, "name", None)),
        device_uuid=_text(uuid, "unknown"),
        compute_capability=capability_text,
        driver_version=_text(getattr(cuda.runtime, "get_version", lambda: "unknown")()),
        package_version=_package_version(),
        total_memory=int(total_memory),
        free_memory=int(free_memory),
    )


def annotate_params(p, info):
    p["requested_backend"] = info.requested
    p["resolved_backend"] = info.resolved
    p["gpu_available"] = bool(info.resolved in ("cuda", "mps"))
    p["gpu_name"] = info.device_name
    p["gpu_uuid"] = info.device_uuid
    p["gpu_compute_capability"] = info.compute_capability
    p["gpu_driver_version"] = info.driver_version
    p["numba_cuda_version"] = info.package_version
    p["device_memory_total"] = info.total_memory
    p["device_memory_free_at_start"] = info.free_memory
    return p
