"""The main input: the sign on both lines, with the reference pulse of the report."""

import numpy as np
from scipy.optimize import brentq

import ringbudget as rb
from settings import pulse_channel

PHASES = np.arange(0, 360, 7.5)  # degrees


def channel(eta, phase, dtau=0.005):
    """Channel, pump drive and seed for amplitudes (1, e^{i phase}) / sqrt 2 on lines +4 and -4; phase in degrees."""
    seed = np.array([1, np.exp(1j * np.deg2rad(phase))]) / np.sqrt(2)
    ch, F0 = pulse_channel("normal", eta, seed=seed, dtau=dtau)
    return ch, F0, seed


def scan(eta, phases=PHASES):
    return [channel(eta, p)[0] for p in phases]


def best(channels, eta_d):
    """The smallest 1 % photon budget over the scanned phases."""
    return min(rb.receiver(c, eta_d=eta_d).N_two for c in channels)


def crossover(channels):
    """The after-ring efficiency below which the ring beats the same-loss bypass."""
    N0 = rb.receiver(channels[0]).N0
    return brentq(lambda e: best(channels, e) - N0 / e, 0.1, 0.9999)
