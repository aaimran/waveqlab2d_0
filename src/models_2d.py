"""Typed Python-side models for WaveQLab 2D.

These dataclasses make orchestration code easier to read. They are not passed
directly into Numba kernels; convert them to primitive scalars/arrays first.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    nx: int
    nx_left: int
    nx_right: int
    ny: int
    ny_left: int
    ny_right: int
    nf: int
    dx: float
    dx_left: float
    dx_right: float
    dy: float
    dy_left: float
    dy_right: float
    dt: float
    nt: int
    order: int
    fd_order: int
    fd_type: str
    sbp_family: str
    fd_type_code: int
    sbp_family_code: int
    iplot: int
    y0: float
    asymmetric_y: bool

    @classmethod
    def from_params(cls, p):
        return cls(
            nx=int(p['nx']),
            nx_left=int(p['nx_left']),
            nx_right=int(p['nx_right']),
            ny=int(p['ny']),
            ny_left=int(p.get('ny_left', p['ny'])),
            ny_right=int(p.get('ny_right', p['ny'])),
            nf=int(p['nf']),
            dx=float(p['dx']),
            dx_left=float(p['dx_left']),
            dx_right=float(p['dx_right']),
            dy=float(p['dy']),
            dy_left=float(p.get('dy_left', p['dy'])),
            dy_right=float(p.get('dy_right', p['dy'])),
            dt=float(p['dt']),
            nt=int(p['nt']),
            order=int(p['order']),
            fd_order=int(p['fd_order']),
            fd_type=str(p['fd_type']),
            sbp_family=str(p['sbp_family']),
            fd_type_code=int(p['fd_type_code']),
            sbp_family_code=int(p['sbp_family_code']),
            iplot=int(p['iplot']),
            y0=float(p['Y0']),
            asymmetric_y=bool(p.get('asymmetric_y', False)),
        )


@dataclass(frozen=True)
class Material:
    rho: float
    mu: float
    twomulam: float

    @classmethod
    def from_params(cls, p):
        return cls(
            rho=float(p['rho']),
            mu=float(p['mu']),
            twomulam=float(p['twomulam']),
        )


@dataclass(frozen=True)
class BoundaryCoefficients:
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def from_params(cls, p):
        left = np.array([p['r_l_0'], p['r_l_1'], p['r_l_2'], p['r_l_3']], dtype=np.float64)
        right = np.array([p['r_r_0'], p['r_r_1'], p['r_r_2'], p['r_r_3']], dtype=np.float64)
        return cls(
            left=np.ascontiguousarray(left, dtype=np.float64),
            right=np.ascontiguousarray(right, dtype=np.float64),
        )


@dataclass(frozen=True)
class SourceSpec:
    x0: float
    y0: float
    t0: float
    duration: float
    moment: float
    moment_tensor: np.ndarray
    type_flag: int

    @classmethod
    def from_params(cls, p):
        nf = int(p['nf'])
        moment_tensor = np.zeros(nf, dtype=np.float64)
        src_type = p.get('source_type', 'Gaussian').strip().upper()

        if src_type == 'COSINEDOUBLECOUPLED':
            if nf == 5:
                moment_tensor[4] = 1.0
            else:
                moment_tensor[2] = 1.0
        else:
            if nf == 5:
                moment_tensor[2] = 1.0
                moment_tensor[3] = 1.0
            else:
                moment_tensor[1] = 1.0

        return cls(
            x0=float(p['x0']),
            y0=float(p['y0']),
            t0=float(p['t0']),
            duration=float(p['T']),
            moment=float(p['M0']),
            moment_tensor=np.ascontiguousarray(moment_tensor, dtype=np.float64),
            type_flag=1 if src_type == 'COSINEDOUBLECOUPLED' else 0,
        )
