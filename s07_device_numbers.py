"""The main result at published coupling rates, how far the input phase may drift, the state itself, and the pump cost.

The coupling rates are amplitude decay rates in GHz from two arXiv papers: Flower et al., arXiv:2401.15547v2, p. 13, and
Xu et al., arXiv:2606.23960v3, pp. 24 and 28. They are used as single-ring scenarios, not as a model of either device.
Writes results/device_numbers.json.
"""

import json

import numpy as np

import ringbudget as rb
from settings import RESULTS, pulse_channel
from two_line import best, crossover, scan

RINGS = {
    "Flower, two buses": 30 / (2 * 30 + 2),
    "Xu, two buses": 3 / (2 * 3 + 0.35),
    "report": 0.62,
    "Xu, one bus": 3 / (3 + 0.35),
    "Flower, one bus": 30 / (30 + 2),
}
EDGE = {"2 dB": 10**-0.2, "3 dB": 10**-0.3}  # transmission of one chip edge


def main():
    out = dict(rings=[], phase=[], state={}, pump={})
    print("one chip edge as the only loss after the ring:")
    for name, eta in RINGS.items():
        c = scan(eta)
        N0 = rb.receiver(c[0]).N0
        saved = {k: float(1 - best(c, e) * e / N0) for k, e in EDGE.items()}
        out["rings"].append(dict(name=name, eta=eta, crossover=crossover(c), saved=saved))
        print(
            f"  {name:18s} eta {eta:.3f}: crossover {out['rings'][-1]['crossover']:.3f}, saved {100 * saved['2 dB']:.1f} % "
            f"at 2 dB, {100 * saved['3 dB']:.1f} % at 3 dB",
            flush=True,
        )
        if name == "Flower, two buses":
            through = best(c, EDGE["2 dB"]) / EDGE["2 dB"]
            print(f"    photons in the fibre at 2 dB per edge: {through:.2f} through the chip, {N0:.2f} skipping it")

    print("input phase, eta 0.62, 2 degree steps:")
    degrees = np.arange(0, 360, 2)
    c = scan(0.62, degrees)
    for ed in (1.0, 0.7, 0.5):
        N = np.array([rb.receiver(x, eta_d=ed).N_two for x in c])
        wins = int(2 * np.sum(N < rb.receiver(c[0], eta_d=ed).N_bypass))
        out["phase"].append(dict(eta_d=ed, best_deg=int(degrees[N.argmin()]), worst=float(N.max()), wins_over_deg=wins))
        print(f"  after the ring {ed:.1f}: best near {degrees[N.argmin()]} deg, worst {N.max():.3f} photons, beats no ring over {wins} deg")

    V = pulse_channel("normal", 0.62)[0].V
    flip, omega = np.diag([1, 1, 1, -1.0]), np.kron(np.eye(2), [[0, 1], [-1, 0]])
    nu = lambda e: float(np.abs(np.linalg.eigvals(1j * omega @ flip @ (e * V + (1 - e) * np.eye(4) / 4) @ flip)).min())
    quiet = float(np.linalg.eigvalsh(V)[0])
    out["state"] = dict(smallest_variance=quiet, squeezing_dB=float(10 * np.log10(quiet / 0.25)), pt={e: nu(e) for e in (1.0, 0.8, 0.5)})
    print(
        f"collected state, sign on one line: smallest variance {quiet:.3f} ({10 * np.log10(quiet / 0.25):.2f} dB), smallest "
        f"partial-transpose eigenvalue {nu(1.0):.3f}, {nu(0.5):.3f} at 50 % (entangled below 0.25)"
    )
    rho, m = np.linspace(0, 20, 20001)[:, None], np.arange(1, 65)[None]
    print(f"threshold: largest rho^2 - delta_m^2 at normal dispersion is {(rho**2 - (1 - 0.0125 * m**2 - 2 * rho) ** 2).max():.3f} (gain above 1)")

    hw = 1.054571817e-34 * 2 * np.pi * 299792458 / 1550e-9
    N = 10 * 30 / (2 * 0.62 * 1e-6)
    out["pump"] = dict(photons=N, picojoule=N * hw * 1e12)
    print(f"pump for one decision at 2g/kappa = 1e-6: {N:.3g} photons, {N * hw * 1e12:.1f} pJ at 1550 nm")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "device_numbers.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
