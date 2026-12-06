"""Two independent solvers against ringbudget, on the finite pulses.

moments : complex second moments integrated forward by DOP853, with the pump in the same ODE
adjoint : the output filters carried backward to the two baths by RK4
Neither imports ringbudget. Writes results/solvers.json.
"""

import json

import numpy as np

import ringbudget as rb
from settings import POINTS, RESULTS, box, drive, midpoints, pulse_channel
from solvers.adjoint import adjoint_channel, figures
from solvers.moments import gated_case


def adjoint(point, eta, *, start=2.0, T=30.0, filters="mean", gate_off=12.0, sub=4):
    P = POINTS[point]
    tau = midpoints(T, P["dtau"])
    u = box(tau, start, 2.0).real
    return adjoint_channel(
        gam=1.0,
        gK=1.0,
        Dp=P["Delta"],
        zrate=P["Delta"] + P["d2_code"] * P["m"] ** 2,
        eta=eta,
        drive=drive(point, tau, gate_off),
        dt=P["dtau"],
        n=len(tau),
        sub=sub,
        u=u,
        filt="mean" if filters == "mean" else np.vstack([u, u]),
    )


def main():
    out = dict(moments=[], adjoint=[])
    for point in ("gated", "normal"):
        for eta in (0.62, 0.95):
            ch, _ = pulse_channel(point, eta)
            half, _ = pulse_channel(point, eta, dtau=POINTS[point]["dtau"] / 2)
            X, V, _ = gated_case(point, eta, 2.0, POINTS[point]["dtau"])
            r = dict(
                point=point,
                eta=eta,
                dX=float(np.abs(ch.X - X).max()),
                dV=float(np.abs(ch.V - V).max()),
                tol_X=float(2 * np.abs(ch.X - half.X).max() + 1e-6),
                tol_V=float(2 * np.abs(ch.V - half.V).max() + 1e-6),
            )
            r["passed"] = r["dX"] < r["tol_X"] and r["dV"] < r["tol_V"]
            out["moments"].append(r)
            print(
                f"moments {point:6s} eta {eta:.2f}: max|dX| {r['dX']:.1e} (tolerance {r['tol_X']:.1e}), "
                f"max|dV| {r['dV']:.1e} ({r['tol_V']:.1e}), passed {r['passed']}",
                flush=True,
            )
    settled = dict(start=20.0, T=32.0, filters="copy", gate_off=None)
    for name, point, kw in (("normal pulse", "normal", {}), ("gated pulse", "gated", {}), ("settled pump", "gated", settled)):
        b = rb.receiver(pulse_channel(point, 0.62, **kw)[0])
        a = adjoint(point, 0.62, **kw)
        f = figures(a["X"], a["V"])
        r = dict(
            case=name,
            F_one=f["F_one"],
            F_two=f["F_two"],
            rel_F_one=float(f["F_one"] / b.F_one - 1),
            rel_F_two=float(f["F_two"] / b.F_two - 1),
            symplectic_residual=a["sympl_resid"],
        )
        r["passed"] = max(abs(r["rel_F_one"]), abs(r["rel_F_two"])) < 1e-6
        out["adjoint"].append(r)
        print(
            f"adjoint {name:12s}: F_one {f['F_one']:.6f} ({r['rel_F_one']:+.1e}), F_two {f['F_two']:.6f} "
            f"({r['rel_F_two']:+.1e}), symplectic residual {a['sympl_resid']:.0e}, passed {r['passed']}",
            flush=True,
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "solvers.json").write_text(json.dumps(out, indent=1) + "\n")
    if not all(r["passed"] for rows in out.values() for r in rows):
        raise SystemExit("a solver disagrees with ringbudget")


if __name__ == "__main__":
    main()
