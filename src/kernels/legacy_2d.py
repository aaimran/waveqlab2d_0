"""Compatibility facade for legacy kernel implementation imports."""

from .constants import FRIC_RS, FRIC_SW, MODE_II, MODE_III
from .rk import rk4_step_2d

__all__ = [
    "FRIC_RS",
    "FRIC_SW",
    "MODE_II",
    "MODE_III",
    "rk4_step_2d",
]
