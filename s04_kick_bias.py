"""Why the vacuum goes in the middle of the Kerr step.

The exact covariance of the discrete scheme, linearized about the pump, with the vacuum added after the whole Kerr step
and between two half steps, against ringbudget at four time steps. Writes results/kick_bias.json.
"""

import json

import numpy as np

import ringbudget as rb
from ensemble.scheme import scheme_channel
from settings import POINTS, RESULTS, pulse_channel


def main():
    rows = []
    for point in ("gated", "normal"):
        for h in (0.02, 0.01, 0.005, 0.0025):
            ch, F0 = pulse_channel(point, 0.62, dtau=h)
            w = rb.receiver(ch).w_two
            P = POINTS[point]
            inputs = dict(
                F0=F0, dtau=h, Delta=P["Delta"], d2_code=P["d2_code"], m=P["m"],
                eta=0.62, eps=1e-6, weyl=True, u=ch.u, f=ch.f,
            )  # fmt: skip
            r = dict(point=point, dtau=h)
            for name, placement in (("after the kerr step", "after"), ("mid kerr step", "midkerr")):
                _, V = scheme_channel(inputs, placement)
                r[name] = float(w @ V @ w / (w @ ch.V @ w) - 1)
            rows.append(r)
            print(
                f"{point:6s} dtau {h:<6g}: variance error along the two-line weights, after the kerr step "
                f"{100 * r['after the kerr step']:+.3f} %, mid kerr step {100 * r['mid kerr step']:+.5f} %",
                flush=True,
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "kick_bias.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
