"""The five results figures of the report, from results/. Refuses to draw if a nonlinear check failed."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import norm

import ringbudget as rb
from settings import FIGURES, RESULTS, pulse_channel
from two_line import channel


def main():
    cases = json.loads((RESULTS / "two_line.json").read_text())
    if not all(c["passed"] for c in cases):
        raise SystemExit("a nonlinear check failed, no figures drawn")
    hel = json.loads((RESULTS / "helstrom.json").read_text())
    sweep = json.loads((RESULTS / "crossover.json").read_text())
    FIGURES.mkdir(parents=True, exist_ok=True)
    blue, orange, ink = "#006c83", "#b14d21", "#23364a"
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "text.color": ink,
            "axes.labelcolor": ink,
        }
    )

    def save(fig, name):
        for kind in ("pdf", "png"):
            meta = {"CreationDate": None} if kind == "pdf" else {"Software": None}
            fig.savefig(FIGURES / f"{name}.{kind}", dpi=160, bbox_inches="tight", metadata=meta)
        print(f"drew {name}")
        plt.close(fig)

    phase = hel[1]["phase_deg"]
    ch, _, seed = channel(0.62, phase, 0.005)
    c = np.array([seed[0].real, seed[0].imag, seed[1].real, seed[1].imag])
    # Canonical input bright mode, and the detected bright mode selected by
    # the optimal weights. Keep the output projection fixed through loss.
    Om = np.kron(np.eye(2), [[0, 1], [-1, 0]])
    w = rb.receiver(ch, eta_d=0.8).w_two
    projections = [
        np.stack([c, -Om @ c]),
        np.stack([w, -Om @ w]),
        np.stack([w, -Om @ w]),
    ]
    means = [c, ch.X @ c, np.sqrt(0.8) * ch.X @ c]
    covs = [np.eye(4) / 4, ch.V, 0.8 * ch.V + 0.2 * np.eye(4) / 4]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), layout="constrained")
    for ax, P, mean, cov, title in zip(
        axes,
        projections,
        means,
        covs,
        ["Prepared coherent pair", "After the ring", "After 80% detection"],
    ):
        m, V = P @ mean, P @ cov @ P.T
        vals, vec = np.linalg.eigh(V)
        angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
        for sign, color in [(1, blue), (-1, orange)]:
            ax.add_patch(
                Ellipse(
                    sign * m,
                    2 * np.sqrt(vals[1]),
                    2 * np.sqrt(vals[0]),
                    angle=angle,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.25,
                )
            )
            ax.plot(*(sign * m), "+", color=color)
        ax.add_patch(Ellipse((0, 0), 1, 1, fill=False, ls="--", edgecolor=ink))
        ax.set(
            title=title,
            xlabel=r"$q_C$",
            ylabel=r"$p_C$",
            xlim=(-1.9, 1.9),
            ylim=(-1.5, 1.5),
        )
        ax.set_aspect("equal")
    save(fig, "states")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), layout="constrained")
    for i, (ax, pred) in enumerate(zip(axes.flat, cases)):
        y = np.load(RESULTS / "two_line" / f"case_{i + 1}" / "readings.npz")["y"]
        xx = np.linspace(-3.6, 3.6, 600)
        for sign, yy, color in zip((1, -1), y, (blue, orange)):
            ax.hist(
                yy,
                bins=np.linspace(-3.6, 3.6, 85),
                density=True,
                histtype="step",
                color=color,
                alpha=0.6,
            )
            ax.plot(
                xx, norm.pdf(xx, sign * pred["mean"], pred["sd"]), color=color, lw=1.5
            )
        ax.axvline(0, color=ink, ls=":", lw=0.8)
        ax.set(
            title=rf"$\eta={pred['eta']:.2f},\ \eta_d={pred['eta_d']:g},\ \phi={pred['phase_deg']}^\circ$",
            xlabel="Weighted homodyne reading",
            ylabel="Density",
        )
    save(fig, "shots")

    one, _ = pulse_channel("normal", 0.62)
    Om = np.kron(np.eye(2), [[0, 1], [-1, 0]])
    PT = np.diag([1, 1, 1, -1])
    ee = np.linspace(0, 1, 101)
    nu = lambda V: np.min(np.abs(np.linalg.eigvals(1j * Om @ V)))
    fig, ax = plt.subplots(figsize=(6, 2.5), layout="constrained")
    ax.plot(
        ee,
        [nu(PT @ (e * one.V + (1 - e) * np.eye(4) / 4) @ PT) for e in ee],
        color=blue,
    )
    ax.axhline(0.25, color=ink, ls="--", label="Separability boundary")
    ax.set(
        xlabel=r"Post-ring efficiency $\eta_d$",
        ylabel=r"Smallest PT eigenvalue $\tilde\nu_-$",
    )
    ax.legend()
    save(fig, "entanglement")

    row = next(r for r in sweep if r["eta"] == 0.62)
    ee = np.array(row["eta_d"])
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.1, 2.8),
        gridspec_kw={"width_ratios": [1.5, 1]},
        layout="constrained",
    )
    ax = axes[0]
    ax.axvspan(
        10 ** (-0.3), 10 ** (-0.2), color="#efe8d9", label="Chip edge alone, 2–3 dB"
    )
    ax.plot(
        ee,
        [rb.receiver(one, eta_d=e).N_two for e in ee],
        color=orange,
        label="Sign on one line",
    )
    ax.plot(ee, row["photons"], color=blue, label="Sign on both lines")
    ax.plot(
        ee, rb.receiver(one).N0 / ee, color=ink, ls="--", label="No ring, same loss"
    )
    ax.axvline(row["crossover"], color=ink, ls=":", lw=1)
    ax.annotate(
        f"Crossover {row['crossover']:.3f}",
        (row["crossover"], rb.receiver(one).N0 / row["crossover"]),
        xytext=(0.74, 2.9),
        arrowprops={"arrowstyle": "-", "color": ink},
        fontsize=8,
    )
    ax.set(
        xlabel=r"Post-ring efficiency $\eta_d$",
        ylabel="Total signal photons for 1% error",
    )
    ax.legend(fontsize=7, loc="upper right")
    axes[1].plot([r["eta"] for r in sweep], [r["crossover"] for r in sweep], color=blue)
    for eta, label in [(0.48, "Two buses"), (0.94, "One bus (hypothetical)")]:
        r = next(r for r in sweep if r["eta"] == eta)
        axes[1].plot(eta, r["crossover"], "o", color=ink)
        axes[1].annotate(
            label,
            (eta, r["crossover"]),
            xytext=(0, -17) if eta < 0.5 else (-4, -28),
            textcoords="offset points",
            ha="center" if eta < 0.5 else "right",
            fontsize=7,
        )
    axes[1].set(
        xlabel=r"Collected escape fraction $\eta$", ylabel=r"Crossover $\eta_d$"
    )
    save(fig, "budget")

    fig, ax = plt.subplots(figsize=(6, 2.5), layout="constrained")
    x = np.arange(3)
    ax.bar(
        x - 0.18,
        [r["homodyne"] for r in hel],
        0.36,
        color=blue,
        label="Weighted homodyne",
    )
    ax.bar(
        x + 0.18,
        [r["helstrom_by_cutoff"]["24"] for r in hel],
        0.36,
        color=orange,
        label="Helstrom",
    )
    ax.set(
        xticks=x,
        xticklabels=[str(r["eta_d"]) for r in hel],
        xlabel=r"Post-ring efficiency $\eta_d$",
        ylabel="Total signal photons for 1% error",
    )
    ax.legend()
    save(fig, "helstrom")


if __name__ == "__main__":
    main()
