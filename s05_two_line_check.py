"""The sign on both lines: four nonlinear checks of the gaussian prediction, 20,000 trajectory pairs each.

    python s05_two_line_check.py [--workers 16]

For every case the filters and the 1 % photon budget come from ringbudget on the simulator's own grid, dtau = 0.02. Loss
after the ring is applied to the weighted reading with fresh vacuum. A case passes if the mean and the standard deviation
of both signs are within three standard errors. Batches on disk are kept. Writes results/two_line/ and
results/two_line.json, and exits with an error if a case fails.
"""

import argparse
import json
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import kurtosis, skew

import ringbudget as rb
from ensemble.runs import run
from settings import RESULTS
from two_line import channel

CASES = [(0.62, 1.0, 108), (0.62, 0.7, 76), (0.62, 0.5, 66), (0.48, 0.5, 64)]  # escape, after-ring efficiency, phase
ENTROPY = 2026121508
BATCHES, BATCH = 40, 500
OUT = RESULTS / "two_line"


def prepare():
    tasks = []
    for i, (eta, ed, phase) in enumerate(CASES, 1):
        out = OUT / f"case_{i}"
        out.mkdir(parents=True, exist_ok=True)
        ch, F0, seed = channel(eta, phase, 0.02)
        b = rb.receiver(ch, eta_d=ed)
        np.savez(
            out / "inputs.npz", F0=F0, dtau=0.02, Delta=1.0, d2_code=-0.0125, m=4, eta=eta, eps=1e-6, N=b.N_two,
            chat=seed, u=ch.u, f=ch.f, n_lines=128, weyl=True, kick="mid_kerr",
        )  # fmt: skip
        pred = dict(
            eta=eta,
            eta_d=ed,
            phase_deg=phase,
            N=b.N_two,
            N_fine=rb.receiver(channel(eta, phase)[0], eta_d=ed).N_two,
            mean=float(np.sqrt(b.N_two) * (b.w_two @ b.d1)),
            sd=float(np.sqrt(b.w_two @ b.V_det @ b.w_two)),
            w=b.w_two.tolist(),
            entropy=ENTROPY,
            pairs=BATCHES * BATCH,
        )
        (out / "pred.json").write_text(json.dumps(pred, indent=1) + "\n")
        tasks += [(out, j, BATCH, i, ENTROPY) for j in range(BATCHES)]
    return tasks


def analyze():
    result = []
    for i in range(len(CASES)):
        out = OUT / f"case_{i + 1}"
        p = json.loads((out / "pred.json").read_text())
        r = np.concatenate([np.load(out / f"batch_{j:04d}.npz")["r"] for j in range(BATCHES)], axis=1)
        # the two signs share the simulator's noise but not the vacuum added after the ring
        rng = np.random.default_rng(np.random.SeedSequence(ENTROPY, spawn_key=(100 + i,)))
        y = np.sqrt(p["eta_d"]) * (r @ np.array(p["w"]))
        y += np.sqrt((1 - p["eta_d"]) / 4) * rng.standard_normal(y.shape)
        np.savez(out / "readings.npz", y=y)
        signs = []
        for s, x in zip((1, -1), y):
            n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=1))
            zm = (mean - s * p["mean"]) / (p["sd"] / np.sqrt(n))
            zs = (sd - p["sd"]) / (p["sd"] / np.sqrt(2 * (n - 1)))
            signs.append(
                dict(
                    sign=s, mean=mean, sd=sd, z_mean=float(zm), z_sd=float(zs), skew=float(skew(x)),
                    excess_kurtosis=float(kurtosis(x)), error=float(np.mean(s * x < 0)),
                    passed=bool(abs(zm) <= 3 and abs(zs) <= 3),
                )
            )  # fmt: skip
        result.append(dict(**p, signs=signs, passed=all(q["passed"] for q in signs)))
        z = [max(abs(q[k]) for q in signs) for k in ("z_mean", "z_sd", "skew", "excess_kurtosis")]
        print(
            f"eta {p['eta']:.2f}, after the ring {p['eta_d']:.1f}, phase {p['phase_deg']:3d} deg, {p['N']:.3f} photons: "
            f"mean z {z[0]:.2f}, sd z {z[1]:.2f}, skew {z[2]:.3f}, excess kurtosis {z[3]:.3f}, errors "
            f"{100 * signs[0]['error']:.2f} / {100 * signs[1]['error']:.2f} %, budget at dtau 0.005 differs by "
            f"{100 * abs(p['N_fine'] / p['N'] - 1):.4f} %, passed {result[-1]['passed']}"
        )
    (RESULTS / "two_line.json").write_text(json.dumps(result, indent=1) + "\n")
    return all(r["passed"] for r in result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    a = ap.parse_args()
    run(prepare(), a.workers)
    raise SystemExit(0 if analyze() else "a case is outside three standard errors")
