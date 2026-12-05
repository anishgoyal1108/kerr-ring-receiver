"""Photon budgets for reading the sign of a weak pulse after a pumped Kerr ring.

Photon budget of a known-phase BPSK pulse read through a uniformly pumped Kerr ring, with homodyne
on the signal line alone or on the signal and mirror lines, for user-stated temporal filters.
Conventions: a = q + i p, vacuum quadrature variance 1/4, tau = kappa t / 2.
"""

from .channel import Channel, cw_channel, propagate
from .pump import flat_state, line_detuning, pump_trajectory
from .receiver import Budget, phase_sensitivity, receiver

__version__ = "1.0.0"

__all__ = [
    "flat_state",
    "line_detuning",
    "pump_trajectory",
    "propagate",
    "cw_channel",
    "receiver",
    "phase_sensitivity",
    "Channel",
    "Budget",
    "__version__",
]
