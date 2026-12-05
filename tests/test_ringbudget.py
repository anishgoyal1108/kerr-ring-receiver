"""Seventeen deterministic checks of the channel and receiver: closed forms, course numbers, limits, regression and API.

Run without pytest:   python tests/test_ringbudget.py         (prints residual vs tolerance, timing)
or with pytest:       python -m pytest tests/                  (if pytest is installed)
All random draws use fixed seeds. CPU only; about 30 s on one core.
"""

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import ringbudget as rb  # noqa: E402

# ------------------------------------------------------------------ check bookkeeping
_LOG = []


class _Checks:
    def __init__(self, test):
        self.test, self.failed = test, []

    def le(self, name, value, tol):
        ok = bool(value <= tol)
        _LOG.append((self.test, name, f"{value:.3e}", f"<= {tol:.1e}", ok))
        if not ok:
            self.failed.append(name)

    def ge(self, name, value, tol):
        ok = bool(value >= tol)
        _LOG.append((self.test, name, f"{value:.3e}", f">= {tol:.3g}", ok))
        if not ok:
            self.failed.append(name)

    def true(self, name, cond, shown=""):
        _LOG.append((self.test, name, str(shown), "true", bool(cond)))
        if not cond:
            self.failed.append(name)

    def done(self):
        assert not self.failed, f"{self.test} failed: {self.failed}"


def rel(a, b):
    return abs(a - b) / abs(b)


def box(n, a, b, dtau, t0=0.0):
    t = t0 + (np.arange(n) + 0.5) * dtau
    return ((t >= a) & (t < b)).astype(complex)


# ------------------------------------------------------------------ fixed points
B = dict(Delta=0.0, d2_code=0.0625, F0=np.sqrt(0.625), m=4)
NRM = dict(Delta=1.0, d2_code=-0.0125, F0=np.sqrt(10.0), m=4)


def flat_psi(F0, Delta):
    rho = rb.flat_state(F0, Delta)[0]
    return F0 / (1.0 + 1j * (Delta - rho)), rho


def gated_case(point, eta, Tp, dtau, filt="mean", seed=(1.0, 0.0)):
    """Gated point (pump on [0, 12)) or normal point (pump step at 0): cold cavity, seed box [2, 2+Tp), window [0, 30)."""
    P = B if point == "B" else NRM
    n = int(round(30.0 / dtau))
    t = (np.arange(n) + 0.5) * dtau
    F = np.where(t < 12.0, P["F0"], 0.0) if point == "B" else np.full(n, P["F0"])
    psi = rb.pump_trajectory(F, P["Delta"], dtau)
    zeta = rb.line_detuning(P["m"], P["Delta"], d2_code=P["d2_code"])
    us = box(n, 2.0, 2.0 + Tp, dtau)
    f = us if filt == "copy" else filt
    return rb.propagate(psi, zeta, eta, dtau, us, f, seed=seed)


def long_window(rho, delta, eta, T, dtau=0.25, phase=0.0):
    n = int(round(T / dtau))
    psi = np.full(n, np.sqrt(rho) * np.exp(1j * phase))
    one = np.ones(n, complex)
    return rb.propagate(psi, delta + 2 * rho, eta, dtau, one, one, initial="stationary")


# ------------------------------------------------------------------
def test_pump_off():
    c = _Checks("pump off")
    rng = np.random.default_rng(101)
    worst_V = worst_g = 0.0
    for eta in (0.0, 0.3, 0.62, 1.0):
        for zeta in (-3.0, 0.0, 1.0, 5.0):
            n, dt = 400, 0.05
            u = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
            f = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
            for init in ("vacuum", "stationary"):
                ch = rb.propagate(np.zeros(n), zeta, eta, dt, u, f, initial=init)
                worst_V = max(worst_V, np.abs(ch.V - np.eye(4) / 4).max())
                seed = (rng.normal() + 1j * rng.normal(), 0.0)
                b = rb.receiver(ch, seed)
                worst_g = max(worst_g, abs(b.mirror_gain_dB))
    c.le("max|V - I/4|", worst_V, 1e-12)
    c.le("|mirror gain| dB", worst_g, 1e-10)
    c.done()


# ------------------------------------------------------------------
def test_cw_closed_forms():
    c = _Checks("closed forms")
    rng = np.random.default_rng(202)
    e_mu = e_id = e_cp = e_pia = e_psa = e_hm = 0.0
    for _ in range(2000):
        rho = rng.uniform(0.01, 0.97)
        eta = rng.uniform(0.51, 1.0)
        delta = rng.uniform(-2, 2)
        phi = rng.uniform(0, 2 * np.pi)
        ch = rb.cw_channel(rho, delta, eta, phi)
        psi2 = rho * np.exp(2j * phi)
        Minv = np.linalg.inv(
            np.array(
                [[1 + 1j * delta, -1j * psi2], [1j * np.conj(psi2), 1 - 1j * delta]]
            )
        )
        mu_ref, nu_ref = 1 - 2 * eta * Minv[0, 0], -2 * eta * Minv[0, 1]
        X = ch.X
        mu, nu = X[0, 0] + 1j * X[1, 0], X[0, 2] + 1j * X[1, 2]
        e_mu = max(e_mu, abs(mu - mu_ref) / abs(mu_ref), abs(nu - nu_ref) / abs(nu_ref))
        i = ch.info
        e_id = max(
            e_id,
            abs(
                abs(i["mu"]) ** 2
                - abs(i["nu"]) ** 2
                + abs(i["lam1"]) ** 2
                - abs(i["lam2"]) ** 2
                - 1
            ),
        )
        e_cp = max(e_cp, abs(ch.cp_min))
        # delta = 0 closed forms
        ch0 = rb.cw_channel(rho, 0.0, eta, phi)
        if abs(1 - rho**2 - 2 * eta) >= 0.05:
            F_pia = ((1 - rho**2) ** 2 + 8 * eta * rho**2) / (1 - rho**2 - 2 * eta) ** 2
            e_pia = max(e_pia, rel(rb.receiver(ch0, (1.0, 0.0)).F_one, F_pia))
        a = np.exp(
            1j * (phi + np.pi / 4)
        )  # amplified supermode quadrature (gain (2 eta - 1 + rho)/(1 - rho))
        F_psa = 1 + 4 * eta * (1 - eta) / (2 * eta - 1 + rho) ** 2
        e_psa = max(e_psa, rel(rb.receiver(ch0, (a, a)).F_two, F_psa))
        inv_p = (2 * eta - 1 + rho) ** 2 / ((1 - rho) ** 2 + 4 * eta * rho)
        inv_m = (2 * eta - 1 - rho) ** 2 / ((1 + rho) ** 2 - 4 * eta * rho)
        e_hm = max(e_hm, rel(rb.receiver(ch0, (1.0, 0.0)).F_two, 2.0 / (inv_p + inv_m)))
    c.le("(mu, nu) vs Langevin 2x2 inverse, rel", e_mu, 1e-10)
    c.le("|mu|^2-|nu|^2+|l1|^2-|l2|^2 - 1", e_id, 1e-12)
    c.le("CP saturation |cp_min|", e_cp, 1e-12)
    c.le("F_one vs F_PIA (delta=0), rel", e_pia, 1e-10)
    c.le("F_two vs F_PSA (mirror seed, amplified supermode), rel", e_psa, 1e-10)
    c.le("F_two vs supermode harmonic mean, rel", e_hm, 1e-10)
    c.done()


# ------------------------------------------------------------------
def test_homework_amplifier():
    c = _Checks("homework")
    ch = rb.cw_channel(np.sqrt(2) - 1, 0.0, 1.0)
    b = rb.receiver(ch, (1.0, 0.0))
    N = 5.0
    c.le("|mu|^2 - 2", abs(abs(ch.info["mu"]) ** 2 - 2), 1e-12)
    c.le("F_one - 3/2", abs(b.F_one - 1.5), 1e-12)
    c.le("SNR_q - 40/3", abs(4 * N / b.F_one - 40 / 3), 1e-12)
    c.le("SNR_het - 5", abs(N * b.snr_het_per_photon - 5), 1e-12)
    c.le("F_two - 1", abs(b.F_two - 1), 1e-12)
    c.done()


# ------------------------------------------------------------------
def _extrap_errors(rho, delta, eta, phase):
    ref = rb.receiver(rb.cw_channel(rho, delta, eta, phase), (1.0, 0.0))
    F = {}
    for T in (200.0, 800.0):
        b = rb.receiver(long_window(rho, delta, eta, T, phase=phase), (1.0, 0.0))
        F[T] = (b.F_one, b.F_two)
    out = []
    for i, Fc in enumerate((ref.F_one, ref.F_two)):
        ext = (800 * F[800.0][i] - 200 * F[200.0][i]) / 600
        out.append((ext, rel(ext, Fc), rel(F[800.0][i], Fc)))
    return out


def test_long_window_limit():
    c = _Checks("long window")
    psiB, rhoB = flat_psi(B["F0"], B["Delta"])
    cases = [
        ("gated eta=.62", rhoB, 0.0, 0.62, np.angle(psiB)),
        ("gated eta=.95", rhoB, 0.0, 0.95, np.angle(psiB)),
        ("gated eta=1", rhoB, 0.0, 1.0, np.angle(psiB)),
        ("gain two", np.sqrt(2) - 1, 0.0, 1.0, 0.0),
    ]
    for name, rho, delta, eta, ph in cases:
        (e1, x1, r1), (e2, x2, r2) = _extrap_errors(rho, delta, eta, ph)
        c.le(f"{name} F_one extrapolated rel", x1, 1e-3)
        c.le(f"{name} F_two extrapolated rel", x2, 1e-3)
        c.le(f"{name} F_one raw rel at T=800", r1, 0.015)
        c.le(f"{name} F_two raw rel at T=800", r2, 0.015)
    c.done()


def test_lossless_limit():
    c = _Checks("lossless")
    psiB, rhoB = flat_psi(B["F0"], B["Delta"])
    for name, rho, ph in (("gated", rhoB, np.angle(psiB)), ("gain two", np.sqrt(2) - 1, 0.0)):
        (_, _, _), (ext, _, _) = _extrap_errors(rho, 0.0, 1.0, ph)
        c.le(f"{name}: |F_two(extrapolated) - 1|", abs(ext - 1), 1e-3)
    c.done()


# ------------------------------------------------------------------
def test_steady_state():
    c = _Checks("steady state")
    rho = rb.flat_state(NRM["F0"], NRM["Delta"])
    c.true("normal point monostable", len(rho) == 1, rho)
    rho = rho[0]
    zeta1 = rb.line_detuning(1, NRM["Delta"], d2_code=NRM["d2_code"])
    ch = rb.cw_channel(rho, zeta1 - 2 * rho, 0.62)
    G = (1 - ch.info["mu"]) / (2 * 0.62)
    K = -ch.info["nu"] / (2 * 0.62)
    c.le("|rho - 2.66080|", abs(rho - 2.66080), 5e-6)
    c.le("||G1| - 0.3501|", abs(abs(G) - 0.3501), 5e-5)
    c.le("||K1| - 0.2094|", abs(abs(K) - 0.2094), 5e-5)
    c.done()


# ------------------------------------------------------------------
def test_timestep_convergence():
    c = _Checks("timestep")
    for point, dt0 in (("B", 0.01), ("N", 0.005)):
        for eta in (0.62, 0.95):
            Fs = []
            for k in range(3):
                b = rb.receiver(gated_case(point, eta, 2.0, dt0 / 2**k))
                Fs.append((b.F_one, b.F_two))
            Fs = np.array(Fs)
            for i, nm in enumerate(("F_one", "F_two")):
                d1, d2 = abs(Fs[0, i] - Fs[1, i]), abs(Fs[1, i] - Fs[2, i])
                c.le(
                    f"{'gated' if point == 'B' else 'normal'} eta={eta} {nm}: rel change at production dtau",
                    d1 / abs(Fs[1, i]),
                    1e-3,
                )
                c.ge(
                    f"{'gated' if point == 'B' else 'normal'} eta={eta} {nm}: observed order",
                    np.log2(d1 / d2),
                    1.8,
                )
    c.done()


# ------------------------------------------------------------------
def test_physical_for_random_controls():
    c = _Checks("random controls")
    rng = np.random.default_rng(707)
    cpm, f2min, order, zero_w, bb = np.inf, np.inf, 0.0, 0.0, False
    for trial in range(200):
        n, dt = 200, 0.05
        nseg = rng.integers(1, 6)
        edges = np.sort(rng.integers(0, n, size=nseg - 1))
        F = np.zeros(n, complex)
        for seg in np.split(np.arange(n), edges):
            F[seg] = rng.uniform(0, 0.9) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        Delta = rng.uniform(-1.0, 1.5)
        psi = rb.pump_trajectory(
            F, Delta, dt, psi_init=0.3 * rng.normal() * np.exp(1j * rng.uniform(0, 6.3))
        )
        zeta = rng.uniform(-2.0, 3.0)
        eta = rng.uniform(0.3, 1.0)
        k = np.arange(n)
        u = np.exp(-(((k - rng.uniform(0, n)) / rng.uniform(5, 60)) ** 2)) * np.exp(
            1j * rng.uniform(-0.3, 0.3) * k
        )
        u = np.vstack([u, rng.normal(size=n) + 1j * rng.normal(size=n)])
        f = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
        if trial % 2:
            f = f + 3 * np.vstack([u[0], u[0]])
        seed = rng.normal(size=2) + 1j * rng.normal(size=2)
        if trial % 4 == 0:  # matched filters, nearly lossless: probes F_two near 1
            f, eta = "mean", rng.uniform(0.9, 1.0)
        ch = rb.propagate(psi, zeta, eta, dt, u, f, seed=seed)
        eta_d = 1.0 if trial % 3 else (rng.uniform(0.5, 1), rng.uniform(0.5, 1))
        b = rb.receiver(ch, eta_d=eta_d)
        cpm = min(cpm, ch.cp_min)
        f2min = min(f2min, b.F_two)
        order = max(order, (b.F_two - b.F_one) / b.F_one)
        w = np.concatenate([b.w_one[:2], [0.0, 0.0]])
        Fw = 4 * (w @ b.V_det @ w) / (w @ b.d1) ** 2
        zero_w = max(zero_w, rel(Fw, b.F_one))
        if np.ndim(eta_d) == 0 and b.beats_bypass:
            bb = True
    c.ge("min cp_min", cpm, -1e-10)
    c.ge("min F_two", f2min, 1 - 1e-9)
    c.le("max (F_two - F_one)/F_one", order, 1e-12)
    c.le("zero mirror weights reproduce F_one, rel", zero_w, 1e-12)
    c.true("beats_bypass never true at eta_d = 1", not bb)
    c.done()


# ------------------------------------------------------------------
def test_reference_numbers():
    c = _Checks("reference numbers")
    b = rb.receiver(rb.cw_channel(0.0, 0.0, 0.0), (1.0, 0.0))
    c.true("N0 = 1.352974", f"{b.N0:.6f}" == "1.352974", f"{b.N0:.6f}")
    c.true(
        "N_Helstrom = 0.807232",
        f"{b.N_helstrom:.6f}" == "0.807232",
        f"{b.N_helstrom:.6f}",
    )
    rho = rb.flat_state(NRM["F0"], NRM["Delta"])[0]
    c.true("normal rho = 2.6608024", f"{rho:.7f}" == "2.6608024", f"{rho:.7f}")
    z4 = rb.line_detuning(4, 1.0, d2_code=-0.0125)
    c.true("normal zeta_4 = 0.8", abs(z4 - 0.8) < 1e-12, z4)
    c.true(
        "normal delta_4 = -4.5216",
        f"{z4 - 2 * rho:.4f}" == "-4.5216",
        f"{z4 - 2 * rho:.4f}",
    )
    c.true("d2_lle = 2 d2_code", rb.line_detuning(4, 1.0, d2_lle=-0.025) == z4)
    ms = np.arange(1, 64)
    dm = np.array([rb.line_detuning(m, 1.0, d2_code=-0.0125) for m in ms]) - 2 * rho
    marg = 1 + dm**2 - rho**2
    c.true(
        "normal min_m (1+delta^2-rho^2) = 12.70 at m=1",
        f"{marg.min():.2f}" == "12.70" and ms[marg.argmin()] == 1,
        f"{marg.min():.2f} at m={ms[marg.argmin()]}",
    )
    rB = rb.flat_state(B["F0"], B["Delta"])
    zB = rb.line_detuning(4, 0.0, d2_code=0.0625)
    c.true(
        "gated rho = 0.5, zeta_4 = 1, delta_4 = 0",
        len(rB) == 1
        and abs(rB[0] - 0.5) < 1e-12
        and abs(zB - 1) < 1e-12
        and abs(zB - 2 * rB[0]) < 1e-12,
        rB,
    )
    psiB, _ = flat_psi(B["F0"], 0.0)
    from ringbudget._core import drift

    ev = np.sort(np.linalg.eigvals(drift(psiB, zB)).real)
    c.true(
        "gated rates -1 -+ 0.5", np.allclose(ev, [-1.5, -1.5, -0.5, -0.5], atol=1e-12), ev
    )
    for eta, ref in (
        (0.62, ("7.50729", "4.60355")),
        (0.95, ("1.86200", "1.46117")),
        (1.0, ("1.64000", "1.00000")),
    ):
        bb = rb.receiver(rb.cw_channel(0.5, 0.0, eta), (1.0, 0.0))
        c.true(
            f"gated CW eta={eta}",
            (f"{bb.F_one:.5f}", f"{bb.F_two:.5f}") == ref,
            (f"{bb.F_one:.5f}", f"{bb.F_two:.5f}"),
        )
    for eta, ref in (
        (0.62, ("1.1854", "1.1304", "0.21")),
        (0.95, ("1.1352", "1.0263", "0.44")),
    ):
        bb = rb.receiver(rb.cw_channel(rho, z4 - 2 * rho, eta), (1.0, 0.0))
        got = (f"{bb.F_one:.4f}", f"{bb.F_two:.4f}", f"{bb.mirror_gain_dB:.2f}")
        c.true(f"normal CW m=4 eta={eta}", got == ref, got)
    c.done()


# ------------------------------------------------------------------
def test_bypass():
    c = _Checks("bypass")
    b = rb.receiver(rb.cw_channel(0.0, 0.0, 0.0), (1.0, 0.0))
    c.le("cw eta=0: |F - 1|", abs(b.F_one - 1) + abs(b.F_two - 1), 1e-14)
    n, dt = 300, 0.1
    u = np.exp(-(((np.arange(n) - 150) / 30) ** 2)) * np.exp(0.3j * np.arange(n))
    b = rb.receiver(
        rb.propagate(np.zeros(n), 0.0, 0.0, dt, u, u, seed=(1j, 0)), eta_d=0.8
    )
    c.le(
        "propagate eta=0, matched filter, eta_d=0.8: |F_one - 1.25|",
        abs(b.F_one - 1.25),
        1e-12,
    )
    c.done()


def test_zero_gain():
    c = _Checks("zero gain")
    dt = 0.01
    n = 3000
    us = box(n, 2.0, 4.0, dt)
    zeta = rb.line_detuning(B["m"], B["Delta"], d2_code=B["d2_code"])
    ch = rb.propagate(np.zeros(n), zeta, 0.62, dt, us, us, seed=(1, 0))
    b = rb.receiver(ch)
    c.le("max|V - I/4|", np.abs(ch.V - np.eye(4) / 4).max(), 1e-12)
    c.le("|mirror gain| dB", abs(b.mirror_gain_dB), 1e-10)
    c.le(
        "F_one = F_two = 1/c+, rel",
        max(rel(b.F_one, 1 / b.capture_plus), rel(b.F_two, 1 / b.capture_plus)),
        1e-12,
    )
    try:
        rb.propagate(np.zeros(n), zeta, 0.62, dt, us, "mean", seed=(1, 0))
        c.true("f='mean' with pump off raises", False)
    except ValueError:
        c.true("f='mean' with pump off raises", True)
    c.done()


def test_near_zero_gain():
    c = _Checks("near-zero gain")
    b = rb.receiver(rb.cw_channel(0.9, 0.0, 0.95), (1.0, 0.0))
    F_psa = 1 + 4 * 0.95 * 0.05 / (2 * 0.95 - 1 + 0.9) ** 2
    c.le(
        "F_two = 2 F_PSA (de-amplified quadrature carries no mean), rel",
        rel(b.F_two, 2 * F_psa),
        1e-12,
    )
    c.le(
        "mirror gain 6.6635e-4 dB (near zero, not exactly 0)",
        abs(b.mirror_gain_dB - 6.6635e-4),
        1e-8,
    )
    c.true("mirror_helps is False", not b.mirror_helps)
    c.done()


def test_rejected_pulse_regression():
    """Values from an earlier, separately written prototype of the channel."""
    c = _Checks("rejected pulse")
    ref = {
        (0.62, 2.0): (25.2287, 6.5259),
        (0.95, 2.0): (121.6112, 23.6674),
        (0.62, 32.0): (9.4958, 5.1334),
        (0.95, 32.0): (2.1127, 1.7519),
    }
    zeta = rb.line_detuning(B["m"], B["Delta"], d2_code=B["d2_code"])
    for (eta, Tp), (F1, F2) in ref.items():
        dt = 0.01
        n = int(round((30 + Tp) / dt))
        psi = rb.pump_trajectory(np.full(n, B["F0"]), B["Delta"], dt)
        us = box(n, 20.0, 20.0 + Tp, dt)
        ch = rb.propagate(psi, zeta, eta, dt, us, us, seed=(1, 0))
        b = rb.receiver(ch)
        c.le(
            f"eta={eta} Tp={Tp}: |F_one - {F1}|",
            abs(b.F_one - F1),
            6e-5 * max(1, F1 / 10),
        )
        c.le(
            f"eta={eta} Tp={Tp}: |F_two - {F2}|",
            abs(b.F_two - F2),
            6e-5 * max(1, F2 / 10),
        )
        c.true(
            f"eta={eta} Tp={Tp}: rejection flag",
            b.rejection == (b.capture_plus < 0.25),
            b.capture_plus,
        )
        if (eta, Tp) == (0.62, 2.0):
            chw = rb.propagate(
                psi, zeta, eta, dt, us, us, seed=(1, 0), _drop_cross=True
            )
            w = b.w_two
            ratio = (w @ chw.V @ w) / (w @ ch.V @ w)
            c.le(
                "wrong model (no reflection-cavity term) variance ratio vs 2.80161",
                abs(ratio - 2.80161),
                1e-5,
            )
    c.done()


def test_pump_trajectory():
    c = _Checks("pump")
    from scipy.integrate import solve_ivp

    for P in (B, NRM):
        rho = rb.flat_state(P["F0"], P["Delta"])[0]
        psi = rb.pump_trajectory(np.full(4000, P["F0"]), P["Delta"], 0.01)
        c.le(
            f"settles to flat state (F0={P['F0']:.3f})",
            abs(abs(psi[-1]) ** 2 - rho),
            1e-8,
        )
    dt, n = 0.01, 3000
    t = (np.arange(n) + 0.5) * dt
    F = np.where(t < 12.0, B["F0"], 0.0) * np.exp(0.2j)
    psi = rb.pump_trajectory(F, 0.3, dt)

    def rhs(tt, y, F0):
        p = y[0] + 1j * y[1]
        d = -(1 + 0.3j) * p + 1j * abs(p) ** 2 * p + F0
        return [d.real, d.imag]

    ref = []
    y0 = [0.0, 0.0]
    for seg, (a, b_, F0) in enumerate(((0.0, 12.0, F[0]), (12.0, 30.0, 0.0))):
        te = t[(t > a) & (t < b_)]
        s = solve_ivp(
            rhs,
            (a, b_),
            y0,
            args=(F0,),
            method="DOP853",
            rtol=1e-13,
            atol=1e-14,
            t_eval=te,
        )
        ref.append(s.y[0] + 1j * s.y[1])
        y0 = (
            s.y[:, -1]
            if s.t[-1] == b_
            else solve_ivp(
                rhs, (a, b_), y0, args=(F0,), method="DOP853", rtol=1e-13, atol=1e-14
            ).y[:, -1]
        )
    ref = np.concatenate(ref)
    c.le("max|psi0 - DOP853| on a gated schedule", np.abs(psi - ref).max(), 1e-9)
    c.done()


def test_api_errors():
    c = _Checks("api")

    def raises(fn):
        try:
            fn()
        except (ValueError, TypeError):
            return True
        return False

    n = 10
    one = np.ones(n, complex)
    c.true(
        "line_detuning needs exactly one d2 keyword",
        raises(lambda: rb.line_detuning(1, 0.0))
        and raises(lambda: rb.line_detuning(1, 0.0, d2_code=1, d2_lle=2)),
    )
    c.true(
        "bare d2 keyword is rejected", raises(lambda: rb.line_detuning(1, 0.0, d2=1))
    )
    c.true(
        "zero filter raises",
        raises(
            lambda: rb.propagate(
                np.zeros(n), 0, 0.5, 0.1, one, np.vstack([one, 0 * one])
            )
        ),
    )
    c.true(
        "stationary start above threshold raises",
        raises(
            lambda: rb.propagate(
                np.full(n, 1.2), 2.88, 0.5, 0.1, one, one, initial="stationary"
            )
        ),
    )
    c.true(
        "cw_channel above threshold raises",
        raises(lambda: rb.cw_channel(1.2, 0.0, 0.5)),
    )
    c.true(
        "seed on a line with zero u raises",
        raises(
            lambda: rb.propagate(
                np.zeros(n), 0, 0.5, 0.1, np.vstack([one, 0 * one]), one, seed=(1, 1)
            )
        ),
    )
    ch = rb.propagate(np.zeros(n), 0, 0.5, 0.1, one, one, seed=(1, 0))
    c.true(
        "linear_ok flag",
        rb.receiver(ch, eps=1e-6, N=10).linear_ok is True
        and rb.receiver(ch, eps=1e-2, N=1e3).linear_ok is False,
    )
    c.true(
        "u and f norms returned",
        np.allclose(ch.u_norm, 1.0) and np.allclose(ch.f_norm, 1.0),
        ch.u_norm,
    )
    c.done()


def test_phase_sensitivity():
    c = _Checks("phase")
    ch = gated_case("B", 0.62, 2.0, 0.01)
    b = rb.receiver(ch)
    Fa, eb = rb.phase_sensitivity(ch, None, [0.0])
    c.le("F(0) = F_two, rel", rel(Fa[0], b.F_two), 1e-12)
    c.true("eps_break positive and finite", 0 < eb < np.pi, eb)
    Fb, _ = rb.phase_sensitivity(ch, None, [eb, -eb])
    c.le(
        "F(eps_break) = F_one (closest side), rel",
        min(rel(Fb[0], b.F_one), rel(Fb[1], b.F_one)),
        1e-9,
    )
    ch0 = rb.cw_channel(0.0, 0.0, 0.8)
    c.true(
        "no gain -> eps_break = 0", rb.phase_sensitivity(ch0, (1, 0), [0.1])[1] == 0.0
    )
    c.done()


def test_mirror_symmetry():
    c = _Checks("symmetry")
    ch = gated_case("N", 0.62, 2.0, 0.005, filt="copy")
    b_p = rb.receiver(ch, (1.0, 0.0))
    b_m = rb.receiver(ch, (0.0, 1.0))
    # swapping lines: F_two of a seed on -m equals F_two of a seed on +m (copy filters equal on both lines)
    c.le("F_two(seed +m) = F_two(seed -m), rel", rel(b_p.F_two, b_m.F_two), 1e-10)
    c.done()


TESTS = [
    test_pump_off,
    test_cw_closed_forms,
    test_homework_amplifier,
    test_long_window_limit,
    test_steady_state,
    test_timestep_convergence,
    test_physical_for_random_controls,
    test_lossless_limit,
    test_reference_numbers,
    test_bypass,
    test_zero_gain,
    test_near_zero_gain,
    test_rejected_pulse_regression,
    test_pump_trajectory,
    test_api_errors,
    test_phase_sensitivity,
    test_mirror_symmetry,
]


if __name__ == "__main__":
    t_all = time.time()
    status = {}
    for fn in TESTS:
        t0 = time.time()
        try:
            fn()
            status[fn.__name__] = ("PASS", time.time() - t0)
        except AssertionError as e:
            status[fn.__name__] = ("FAIL", time.time() - t0)
        except Exception as e:  # noqa: BLE001
            status[fn.__name__] = (f"ERROR {type(e).__name__}: {e}", time.time() - t0)
    w = max(len(r[1]) for r in _LOG)
    for test, name, val, tol, ok in _LOG:
        print(f"{'ok  ' if ok else 'FAIL'} {test:22s} {name:{w}s} {val:>12s} {tol}")
    print()
    for k, (s, dt) in status.items():
        print(f"{s:6s} {k:34s} {dt:7.2f} s")
    nfail = sum(s != "PASS" for s, _ in status.values())
    print(
        f"\n{len(TESTS) - nfail}/{len(TESTS)} tests passed, {sum(not r[4] for r in _LOG)} failed checks, "
        f"wall {time.time() - t_all:.1f} s"
    )
    sys.exit(1 if nfail else 0)
