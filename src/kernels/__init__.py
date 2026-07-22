"""Modular kernel import surface for WaveQLab 2D.

The implementation is being split out of the historical `kernels_2d.py`
monolith in stages. This package provides the stable public kernel API used by
the simulation runner during that transition.
"""

from .boundary import _bc_x_left, _bc_x_right, _bc_y_bottom, _bc_y_top
from .constants import (
    FD_CENTRAL_CODE,
    FD_UPWIND_CODE,
    FD_UPWIND_DRP_CODE,
    FRIC_LOCKED,
    FRIC_NONE,
    FRIC_RS,
    FRIC_SW,
    MODE_II,
    MODE_III,
    SBP_DIAGONAL_CODE,
)
from .curvilinear import (
    apply_curvilinear_boundaries_2d,
    apply_curvilinear_interface_2d,
    curvilinear_rate,
    rk4_step_curvilinear,
    transform_derivatives_2d,
    transform_paired_derivatives_2d,
)
from .fd_dispatch import (
    boundary_weight_2d,
    derivative_x_2d,
    derivative_x_minus_2d,
    derivative_x_plus_2d,
    derivative_y_2d,
    derivative_y_minus_2d,
    derivative_y_plus_2d,
)
from .friction import _regula_falsi, _tau_strength_sw
from .interface import (
    _interface_kernel_2d,
    _interface_kernel_asym_2d,
    _interface_kernel_ncf_2d,
)
from .rates import (
    _assemble_rates_2d,
    elastic_rate_2d,
    elastic_rate_asym_2d,
    elastic_rate_ncf_2d,
    elastic_rate_paired_2d,
    elastic_rate_paired_asym_2d,
    elastic_rate_paired_pml_2d,
    elastic_rate_paired_pml_asym_2d,
    elastic_rate_paired_pml_q_2d,
    elastic_rate_paired_pml_q_asym_2d,
    elastic_rate_paired_q_2d,
    elastic_rate_paired_q_asym_2d,
    elastic_rate_pml_2d,
    elastic_rate_pml_asym_2d,
    elastic_rate_pml_q_2d,
    elastic_rate_pml_q_asym_2d,
    elastic_rate_q_2d,
    elastic_rate_q_asym_2d,
)
from .rk import (
    rk4_step_2d,
    rk4_step_asym_2d,
    rk4_step_ncf_2d,
    rk4_step_paired_2d,
    rk4_step_paired_asym_2d,
    rk4_step_paired_pml_2d,
    rk4_step_paired_pml_asym_2d,
    rk4_step_pml_2d,
    rk4_step_pml_asym_2d,
    rk4_step_pml_q_2d,
    rk4_step_q_2d,
)
from .sbp_central import _h11, sbp_dx_2d, sbp_dy_2d
from .sbp_projection import build_projection_2to1, validate_ncf_params
from .sbp_upwind import (
    h11 as upwind_h11,
)
from .sbp_upwind import (
    norm_weights as upwind_norm_weights,
)
from .sbp_upwind import (
    sbp_dx_minus_2d,
    sbp_dx_plus_2d,
    sbp_dy_minus_2d,
    sbp_dy_plus_2d,
)
from .sbp_upwind_drp import (
    h11 as upwind_drp_h11,
)
from .sbp_upwind_drp import (
    norm_weights as upwind_drp_norm_weights,
)
from .sbp_upwind_drp import (
    sbp_dx_minus_2d as sbp_drp_dx_minus_2d,
)
from .sbp_upwind_drp import (
    sbp_dx_plus_2d as sbp_drp_dx_plus_2d,
)
from .sbp_upwind_drp import (
    sbp_dy_minus_2d as sbp_drp_dy_minus_2d,
)
from .sbp_upwind_drp import (
    sbp_dy_plus_2d as sbp_drp_dy_plus_2d,
)
from .source import _inject_source_2d, _inject_source_interface_2d
from .thermal_pressurization import (
    rk4_step_pml_tp_2d,
    rk4_step_pml_asym_tp_2d,
    rk4_step_sat_tp_2d,
    rk4_step_sat_asym_tp_2d,
    rk4_step_q_pml_tp_2d,
    rk4_step_q_sat_tp_2d,
    thermal_fault_diagnostics,
    thermal_rates,
)

__all__ = [
    "FRIC_LOCKED",
    "FRIC_NONE",
    "FRIC_RS",
    "FRIC_SW",
    "FD_CENTRAL_CODE",
    "FD_UPWIND_CODE",
    "FD_UPWIND_DRP_CODE",
    "MODE_II",
    "MODE_III",
    "SBP_DIAGONAL_CODE",
    "_assemble_rates_2d",
    "_bc_x_left",
    "_bc_x_right",
    "_bc_y_bottom",
    "_bc_y_top",
    "_h11",
    "_inject_source_2d",
    "_inject_source_interface_2d",
    "_interface_kernel_2d",
    "_interface_kernel_asym_2d",
    "_interface_kernel_ncf_2d",
    "_regula_falsi",
    "_tau_strength_sw",
    "boundary_weight_2d",
    "derivative_x_2d",
    "derivative_x_minus_2d",
    "derivative_x_plus_2d",
    "derivative_y_2d",
    "derivative_y_minus_2d",
    "derivative_y_plus_2d",
    "elastic_rate_2d",
    "elastic_rate_asym_2d",
    "elastic_rate_ncf_2d",
    "elastic_rate_paired_2d",
    "elastic_rate_paired_asym_2d",
    "elastic_rate_paired_pml_q_2d",
    "elastic_rate_paired_pml_q_asym_2d",
    "elastic_rate_paired_pml_2d",
    "elastic_rate_paired_pml_asym_2d",
    "elastic_rate_paired_q_2d",
    "elastic_rate_paired_q_asym_2d",
    "elastic_rate_pml_2d",
    "elastic_rate_pml_asym_2d",
    "elastic_rate_pml_q_2d",
    "elastic_rate_pml_q_asym_2d",
    "elastic_rate_q_2d",
    "elastic_rate_q_asym_2d",
    "apply_curvilinear_boundaries_2d",
    "apply_curvilinear_interface_2d",
    "curvilinear_rate",
    "rk4_step_curvilinear",
    "transform_derivatives_2d",
    "transform_paired_derivatives_2d",
    "rk4_step_2d",
    "rk4_step_asym_2d",
    "rk4_step_ncf_2d",
    "rk4_step_paired_2d",
    "rk4_step_paired_asym_2d",
    "rk4_step_paired_pml_2d",
    "rk4_step_paired_pml_asym_2d",
    "rk4_step_pml_2d",
    "rk4_step_pml_asym_2d",
    "rk4_step_pml_q_2d",
    "rk4_step_q_2d",
    "rk4_step_pml_tp_2d",
    "rk4_step_pml_asym_tp_2d",
    "rk4_step_sat_tp_2d",
    "rk4_step_sat_asym_tp_2d",
    "rk4_step_q_pml_tp_2d",
    "rk4_step_q_sat_tp_2d",
    "thermal_fault_diagnostics",
    "thermal_rates",
    "build_projection_2to1",
    "validate_ncf_params",
    "sbp_dx_2d",
    "sbp_drp_dx_minus_2d",
    "sbp_drp_dx_plus_2d",
    "sbp_drp_dy_minus_2d",
    "sbp_drp_dy_plus_2d",
    "sbp_dx_minus_2d",
    "sbp_dx_plus_2d",
    "sbp_dy_2d",
    "sbp_dy_minus_2d",
    "sbp_dy_plus_2d",
    "upwind_h11",
    "upwind_drp_h11",
    "upwind_drp_norm_weights",
    "upwind_norm_weights",
]
