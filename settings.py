"""The two operating points, the square seed, and where results go.

normal : normal dispersion, pump switched on at tau = 0 and left on (the reference pulse of the report)
gated  : anomalous dispersion, pump on for tau in [0, 12), below the sideband threshold
"""

import os
from pathlib import Path

import numpy as np

import ringbudget as rb

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("RESULTS", ROOT / "results"))
FIGURES = Path(os.environ.get("FIGURES", ROOT / "report" / "img"))

POINTS = {
    "normal": dict(Delta=1.0, d2_code=-0.0125, F0=np.sqrt(10.0), m=4, dtau=0.005),
    "gated": dict(Delta=0.0, d2_code=0.0625, F0=np.sqrt(0.625), m=4, dtau=0.01),
}


def midpoints(T, dtau):
    return (np.arange(int(round(T / dtau))) + 0.5) * dtau


def box(tau, start, length):
    return ((tau >= start) & (tau < start + length)).astype(complex)


def drive(point, tau, gate_off=12.0):
    """The pump drive on each step. gate_off only matters at the gated point; None leaves the pump on."""
    F0 = POINTS[point]["F0"]
    if point == "gated" and gate_off is not None:
        return np.where(tau < gate_off, F0, 0.0).astype(complex)
    return np.full(len(tau), F0, dtype=complex)


def pulse_channel(
    point,
    eta,
    *,
    seed=(1.0, 0.0),
    dtau=None,
    Tp=2.0,
    start=2.0,
    T=30.0,
    filters="mean",
    gate_off=12.0,
    drop_cross=False,
):
    """The channel of one square seed. Returns the channel and the pump drive it was made with."""
    P = POINTS[point]
    dtau = P["dtau"] if dtau is None else dtau
    tau = midpoints(T, dtau)
    F = drive(point, tau, gate_off)
    u = box(tau, start, Tp)
    if seed[1] == 0:
        u = np.vstack([u, np.zeros_like(u)])
    ch = rb.propagate(
        rb.pump_trajectory(F, P["Delta"], dtau),
        rb.line_detuning(P["m"], P["Delta"], d2_code=P["d2_code"]),
        eta,
        dtau,
        u,
        filters if isinstance(filters, str) and filters == "mean" else box(tau, start, Tp),
        seed=seed,
        _drop_cross=drop_cross,
    )
    return ch, F
