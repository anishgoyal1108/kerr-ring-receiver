"""Sign on one line: photon budgets for square pulses at both operating points and for the steady references, 75 rows.

Writes results/single_line.csv, and prints the three statements the report takes from it: the ring never beats the
same-loss bypass here, 22 of the 24 mean-filter rows put a negative weight on the mirror, and a filter that ends with the
pulse throws most of it away.
"""

import csv

import numpy as np

import ringbudget as rb
from settings import POINTS, RESULTS, midpoints, pulse_channel

COLS = "case point eta Tp filter eta_d F_one F_two bypass_F N_one N_two N_bypass N_helstrom mirror_gain_dB capture w_q_mirror w_p_mirror beats_bypass".split()


def row(case, point, eta, Tp, filt, ch, eta_d):
    b = rb.receiver(ch, None if ch.seed is not None else (1.0, 0.0), eta_d=eta_d)
    # the mirror weight in the frame where the mirror's mean is real and positive
    d, w = b.d1[2:], b.w_two[2:]
    n = np.hypot(*d)
    q, p = ((w @ d) / n, (d[0] * w[1] - d[1] * w[0]) / n) if n > 1e-12 else (0.0, 0.0)
    return dict(
        zip(
            COLS,
            [case, point, eta, Tp, filt, eta_d, b.F_one, b.F_two, 1 / eta_d, b.N_one, b.N_two, b.N_bypass,
             b.N_helstrom, b.mirror_gain_dB, b.capture_plus, q, p, b.beats_bypass],
        )
    )  # fmt: skip


def main():
    rows = []

    def add(case, point, eta, Tp, filt, ch, efficiencies=(1.0, 0.8)):
        rows.extend(row(case, point, eta, Tp, filt, ch, e) for e in efficiencies)

    add("no ring", "-", 0.0, "-", "matched", rb.cw_channel(0.0, 0.0, 0.0))
    add("gain two", "-", 1.0, "cw", "cw", rb.cw_channel(np.sqrt(2) - 1, 0.0, 1.0), (1.0,))
    tau = midpoints(30.0, 0.01)
    gate = ((tau >= 2) & (tau < 4)).astype(complex)
    off = rb.propagate(np.zeros(len(tau)), 1.0, 0.62, 0.01, gate, gate, seed=(1, 0))
    add("pump off", "gated", 0.62, 2.0, "copy", off)
    rho = rb.flat_state(POINTS["gated"]["F0"], 0.0)[0]
    for eta in (0.62, 0.95, 1.0):
        add("steady", "gated", eta, "cw", "cw", rb.cw_channel(rho, 0.0, eta))
        one = np.ones(3200)
        long = rb.propagate(
            np.full(3200, np.sqrt(rho)), 2 * rho, eta, 0.25, one, one, seed=(1, 0), initial="stationary"
        )
        add("steady, long window", "gated", eta, 800.0, "copy", long)
    add("near threshold", "gated", 0.95, "cw", "cw", rb.cw_channel(0.9, 0.0, 0.95))
    for point in ("gated", "normal"):
        for eta in (0.62, 0.95):
            for Tp in (0.5, 2.0, 8.0):
                for filt in ("mean", "copy"):
                    add("pulse", point, eta, Tp, filt, pulse_channel(point, eta, Tp=Tp, filters=filt)[0])
    for eta in (0.62, 0.95):
        for Tp in (2.0, 32.0):
            ch, _ = pulse_channel("gated", eta, Tp=Tp, start=20.0, T=30.0 + Tp, filters="copy", gate_off=None)
            add("settled pump", "gated", eta, Tp, "copy", ch)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "single_line.csv", "w", newline="") as fh:
        out = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        out.writeheader()
        out.writerows({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

    print(f"{'case':20s} {'point':7s} {'eta':>4s} {'Tp':>5s} {'filter':7s} {'eta_d':>5s} {'one line':>9s} {'two lines':>9s} {'no ring':>8s} {'gain dB':>8s}")
    for r in rows:
        print(
            f"{r['case']:20s} {r['point']:7s} {r['eta']:4.2f} {r['Tp']!s:>5s} {r['filter']:7s} {r['eta_d']:5.1f} "
            f"{r['N_one']:9.4f} {r['N_two']:9.4f} {r['N_bypass']:8.4f} {r['mirror_gain_dB']:8.4f}"
        )
    mean = [r for r in rows if r["case"] == "pulse" and r["filter"] == "mean"]
    print(f"rows: {len(rows)}; rows where the ring beats the same-loss bypass: {sum(r['beats_bypass'] for r in rows)}")
    print(f"mean-filter pulses with a negative mirror weight: {sum(r['w_q_mirror'] < 0 for r in mean)} of {len(mean)}")
    r = next(r for r in rows if r["case"] == "settled pump" and r["eta"] == 0.62 and r["Tp"] == 2.0 and r["eta_d"] == 1.0)
    print(f"settled pump, filter ending with the pulse: capture {r['capture']:.3f}, one line {r['N_one']:.2f}, two lines {r['N_two']:.2f} photons")
    print("escape efficiency, normal pulse at ideal detection:")
    for eta in (0.5, 0.62, 0.8, 0.9, 1.0):
        b = rb.receiver(pulse_channel("normal", eta)[0])
        print(f"  eta {eta:.2f}: one line {b.N_one:.3f}, two lines {b.N_two:.3f}, no ring {b.N_bypass:.3f}, benefit {b.mirror_gain_dB:.3f} dB")


if __name__ == "__main__":
    main()
