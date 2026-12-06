"""The nonlinear 128-line truncated-Wigner ensembles with the sign on one line.

    python s03_ensembles.py [names ...] [--workers 16] [--analyze]

Runs the ensembles of ensemble/runs.py that are not on disk yet (--analyze skips this), then compares each with
ringbudget: the mean of each sign, the covariance, the variance along both receivers, the error counts, and the mirror's
benefit and weight with batch-jackknife errors. Writes results/ensembles.json.
"""

import argparse
import json
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import beta, chi2

from ensemble.runs import RUNS, folder, load, prepare, run, tasks
from settings import RESULTS

LEVEL = 1e-3  # significance of each test
PAIRED = (("gated_after_kerr", "gated_half_step"), ("gated_after_kerr_large", "gated_half_step_large"))


def jackknife(fun, r, batch):
    ids = np.unique(batch)
    vals = np.array([fun(r[:, batch != b]) for b in ids])
    g = len(ids)
    return fun(r), np.sqrt((g - 1) / g * np.sum((vals - vals.mean(0)) ** 2, axis=0))


def estimates(r, N, w1, w2):
    """Mirror benefit in dB at the predicted weights, then the residual mirror mean and the fitted mirror weight along q-."""
    m = ((r[0] - r[1]) / 2).mean(0) / np.sqrt(N)
    F = [4 * np.var(r[0] @ w, ddof=1) / (w @ m) ** 2 for w in (w1, w2)]
    V = np.cov(r[0].T, ddof=1)
    residual = m[2:] - V[2:, :2] @ np.linalg.solve(V[:2, :2], m[:2])
    w = np.linalg.solve(V, m)
    return np.array([10 * np.log10(F[0] / F[1]), residual[0], (w / np.linalg.norm(w))[2]])


def count_interval(k, n, level=0.9995):
    a = (1 - level) / 2
    return (beta.ppf(a, k, n - k + 1) if k else 0.0), (beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0)


def analyze(name):
    p, r, batch = load(name)
    n, N = r.shape[1], p["N"]
    V, w1, w2 = np.array(p["V"]), np.array(p["w_one"]), np.array(p["w_two"])
    d = np.array(p["X"])[:, 0]
    Vi = np.linalg.inv(V)
    mean, cov, ratio, errors = [], [], [], []
    for s, x in zip((1, -1), r):
        e = x.mean(0) - s * np.sqrt(N) * d
        mean.append(float(n * e @ Vi @ e))
        M = Vi @ np.cov(x.T, ddof=1)
        cov.append(float(n * (np.trace(M) - np.log(np.linalg.det(M)) - 4)))
        ratio.append([float(np.var(x @ w, ddof=1) / (w @ V @ w)) for w in (w1, w2)])
        errors.append([int((s * (x @ w) < 0).sum()) for w in (w1, w2)])
    inside = [
        bool(lo <= q <= hi)
        for counts in errors
        for k, q in zip(counts, (p["error_one"], p["error_two"]))
        for lo, hi in [count_interval(k, n)]
    ]
    anti = ((r[0] - r[1]) / 2).mean(0) / np.sqrt(N)
    val, se = jackknife(lambda x: estimates(x, N, w1, w2), r, batch)
    Vpp = V[:2, :2]
    residual = d[2:] - V[2:, :2] @ np.linalg.solve(Vpp, d[:2])
    tests = dict(
        mean=max(mean) < chi2.ppf(1 - LEVEL, 4),
        covariance=max(cov) < chi2.ppf(1 - LEVEL, 10),
        variance=bool(np.abs(np.array(ratio) - 1).max() <= 3.3 * np.sqrt(2 / (n - 1))),
        errors=all(inside),
    )
    return dict(
        name=name,
        pairs=n,
        photons=N,
        kick=p["kick"],
        dtau=p["dtau"],
        tests={k: bool(v) for k, v in tests.items()},
        mean_chi2=mean,
        covariance_stat=cov,
        variance_ratio=ratio,
        errors_two_lines=[e[1] for e in errors],
        errors_expected=p["error_two"] * n,
        mean_deviation=float(np.linalg.norm(anti - d) / np.linalg.norm(d)),
        benefit_dB=dict(predicted=p["gain_dB"], ensemble=val[0], se=se[0]),
        mirror_residual=dict(predicted=float(residual[0]), ensemble=val[1], se=se[1]),
        mirror_weight=dict(predicted=p["w_two"][2], ensemble=val[2], se=se[2]),
    )


def compare_steps(coarse, fine):
    """The same estimates at two time steps. Returns the largest difference in combined standard errors."""
    (p, a, _), (_, b, _) = load(coarse), load(fine)
    N, w = p["N"], [np.array(p["w_one"]), np.array(p["w_two"])]

    def stats(r):
        n, out = r.shape[1], []
        for s, x in zip((1, -1), r):
            out += list(zip(x.mean(0), x.std(0, ddof=1) / np.sqrt(n)))
            for v in w:
                var, q = np.var(x @ v, ddof=1), np.mean(s * (x @ v) < 0)
                out += [(var, var * np.sqrt(2 / (n - 1))), (q, np.sqrt(q * (1 - q) / n))]
        return np.array(out)

    sa, sb = stats(a), stats(b)
    return float(np.abs((sb[:, 0] - sa[:, 0]) / np.hypot(sa[:, 1], sb[:, 1])).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=", ".join(RUNS))
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    names = a.names or list(RUNS)
    if not a.analyze:
        for name in names:
            prepare(name)
        run([t for name in names for t in tasks(name)], a.workers)
    out = dict(runs=[], steps=[])
    for name in names:
        if not list(folder(name).glob("batch_*.npz")):
            continue
        q = analyze(name)
        out["runs"].append(q)
        g, e, w = q["benefit_dB"], q["mirror_residual"], q["mirror_weight"]
        failed = [k for k, ok in q["tests"].items() if not ok]
        print(
            f"{name}: {q['pairs']} pairs, {q['photons']:.4g} photons, kick {q['kick']}, dtau {q['dtau']}\n"
            f"  tests failed: {', '.join(failed) or 'none'}; variance over prediction, two lines: "
            f"{q['variance_ratio'][0][1]:.4f} / {q['variance_ratio'][1][1]:.4f}; mean response off by {100 * q['mean_deviation']:.3g} %\n"
            f"  errors +/-: {q['errors_two_lines'][0]} / {q['errors_two_lines'][1]} (expected {q['errors_expected']:.0f})\n"
            f"  mirror benefit {g['ensemble']:.3f} +- {g['se']:.3f} dB (predicted {g['predicted']:.3f}); residual along q- "
            f"{e['ensemble']:+.4f} +- {e['se']:.4f} ({e['predicted']:+.4f}); weight {w['ensemble']:+.4f} +- {w['se']:.4f} ({w['predicted']:+.4f})",
            flush=True,
        )
    for coarse, fine in PAIRED:
        if coarse in names and fine in names:
            z = compare_steps(coarse, fine)
            out["steps"].append(dict(coarse=coarse, fine=fine, largest_z=z))
            print(f"{coarse} against {fine}: largest difference {z:.2f} standard errors (cutoff 3.3)")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ensembles.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
