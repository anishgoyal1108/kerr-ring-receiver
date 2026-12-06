"""The single-line ensembles: what each one is, its inputs and predictions, and the batch runner.

A run is <results>/ensembles/<name>/: inputs.npz is all the nonlinear simulator reads, pred.json holds ringbudget's
predictions on the same time grid, and batch_XXXX.npz holds 500 trajectory pairs each. The two signs of a pair share
every random number. Seeds are fixed: SeedSequence(ENTROPY, spawn_key=(key, batch)). Batches on disk are kept, so a
stopped run resumes.
"""

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from scipy.special import ndtr

import ringbudget as rb
from ensemble.lle import simulate
from settings import POINTS, RESULTS, pulse_channel

ENTROPY = 20261205
BATCH = 500
EPS = 1e-6  # 2 g / kappa
N_LINES = 128

# photons None: the 5 % budget of the two-line receiver at dtau = 0.02
RUNS = {
    # vacuum added after the whole kerr step: the covariance comes out too small
    "normal_after_kerr": dict(point="normal", dtau=0.02, kick="after_kerr", pairs=40000, key=2, photons=None),
    "gated_after_kerr": dict(point="gated", dtau=0.02, kick="after_kerr", pairs=40000, key=1, photons=None),
    # vacuum added between two kerr half steps: the runs the report quotes
    "normal": dict(point="normal", dtau=0.02, kick="mid_kerr", pairs=160000, key=1002, photons=None),
    "gated": dict(point="gated", dtau=0.02, kick="mid_kerr", pairs=160000, key=3001, photons=None),
    # two time steps against each other, then the same comparison with four times the pairs and new seeds
    "gated_half_step": dict(point="gated", dtau=0.01, kick="after_kerr", pairs=40000, key=4, photons=None),
    "gated_after_kerr_large": dict(point="gated", dtau=0.02, kick="after_kerr", pairs=160000, key=1001, photons=None),
    "gated_half_step_large": dict(point="gated", dtau=0.01, kick="after_kerr", pairs=160000, key=1004, photons=None),
    # how strong a seed can get before the linear model fails
    "seed_1e4": dict(point="gated", dtau=0.02, kick="after_kerr", pairs=10000, key=54, photons=1e4),
    "seed_1e5": dict(point="gated", dtau=0.02, kick="after_kerr", pairs=10000, key=55, photons=1e5),
}  # fmt: skip


def folder(name):
    return RESULTS / "ensembles" / name


def prepare(name):
    r, P = RUNS[name], POINTS[RUNS[name]["point"]]
    out = folder(name)
    out.mkdir(parents=True, exist_ok=True)
    ch, F0 = pulse_channel(r["point"], 0.62, dtau=r["dtau"])
    b = rb.receiver(ch, pe=0.05)
    N = r["photons"] or rb.receiver(pulse_channel(r["point"], 0.62, dtau=0.02)[0], pe=0.05).N_two
    np.savez(
        out / "inputs.npz",
        F0=F0,
        u=ch.u,
        f=ch.f,
        chat=np.array([1.0 + 0j, 0j]),
        dtau=r["dtau"],
        Delta=P["Delta"],
        d2_code=P["d2_code"],
        m=P["m"],
        eta=0.62,
        eps=EPS,
        N=N,
        n_lines=N_LINES,
        weyl=True,
        kick=r["kick"],
    )
    pred = dict(
        name=name,
        **r,
        N=float(N),
        eta=0.62,
        eps=EPS,
        entropy=ENTROPY,
        X=ch.X.tolist(),
        V=ch.V.tolist(),
        w_one=b.w_one.tolist(),
        w_two=b.w_two.tolist(),
        F_one=b.F_one,
        F_two=b.F_two,
        gain_dB=b.mirror_gain_dB,
        error_one=float(ndtr(-np.sqrt(4 * N / b.F_one))),
        error_two=float(ndtr(-np.sqrt(4 * N / b.F_two))),
    )
    (out / "pred.json").write_text(json.dumps(pred, indent=1) + "\n")
    return pred


def run_batch(task):
    """One batch. task = (folder, batch, pairs, key, entropy)."""
    out, b, pairs, key, entropy = task
    path = out / f"batch_{b:04d}.npz"
    if path.exists():
        return path, 0.0
    z = np.load(out / "inputs.npz")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy, spawn_key=(key, b))))
    t0 = time.time()
    r, _ = simulate(
        n_traj=pairs,
        rng=rng,
        F0=z["F0"],
        dtau=float(z["dtau"]),
        Delta=float(z["Delta"]),
        d2_code=float(z["d2_code"]),
        m=int(z["m"]),
        eta=float(z["eta"]),
        eps=float(z["eps"]),
        N_photons=float(z["N"]),
        chat=z["chat"],
        u=z["u"],
        f=z["f"],
        n_lines=int(z["n_lines"]),
        weyl=bool(z["weyl"]),
        kick=str(z["kick"]),
    )
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, r=r)
    os.replace(tmp, path)
    return path, time.time() - t0


def run(tasks, workers):
    tasks = [t for t in tasks if not (t[0] / f"batch_{t[1]:04d}.npz").exists()]
    if not tasks:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, (path, _) in enumerate(pool.imap_unordered(run_batch, tasks), 1):
            if k % 40 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} batches, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)


def tasks(name, batches=None):
    r = RUNS[name]
    n = r["pairs"] // BATCH if batches is None else batches
    return [(folder(name), b, BATCH, r["key"], ENTROPY) for b in range(n)]


def load(name):
    """Predictions and the readings r of shape (2 signs, pairs, 4 quadratures), with the batch of every pair."""
    files = sorted(folder(name).glob("batch_*.npz"))
    parts = [np.load(f)["r"] for f in files]
    batch = np.concatenate([np.full(p.shape[1], k) for k, p in enumerate(parts)])
    return json.loads((folder(name) / "pred.json").read_text()), np.concatenate(parts, axis=1), batch
