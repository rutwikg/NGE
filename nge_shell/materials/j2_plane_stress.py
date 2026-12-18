"""Plane-stress J2 plasticity, isotropic Johnson-Cook hardening, vectorised over points.

Return mapping after Simo & Taylor (1986): in the basis that diagonalises both the
plane-stress elastic matrix and the deviatoric projector, the trial stress scales as
    p = (s11 + s22)   -> p_tr / (1 + a dg),   a = E / (3 (1 - nu))
    q = (s22 - s11)   -> q_tr / (1 + 2 G dg)
    s = s12           -> s_tr / (1 + 2 G dg)
and the scalar dg solves  sig_eq(dg) - sig_y(ebar_n + 2/3 dg sig_eq(dg)) = 0.
The consistent tangent follows from implicit differentiation of that equation.

Strain is Voigt [e11, e22, g12] (engineering shear); stress [s11, s22, s12].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class JohnsonCookJ2:
    """Johnson-Cook J2: sig_y = (A + B ebar^n) * R,  R = 1 + C ln(ebar_dot / eps0_dot) for
    ebar_dot > eps0_dot, else 1 (the Abaqus *RATE DEPENDENT, TYPE=JOHNSON COOK form).
    C = 0 gives rate-independent plasticity. Thermal softening is not included."""
    E: float
    nu: float
    A: float
    B: float
    n: float
    C_rate: float = 0.0
    eps0_dot: float = 1.0
    eps_floor: float = 1e-10   # keeps the hardening slope finite at first yield (n < 1)

    @property
    def G(self):
        return self.E / (2 * (1 + self.nu))

    @property
    def rate_dependent(self):
        return self.C_rate > 0.0

    def C(self):
        E, nu = self.E, self.nu
        return E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])

    def yield_stress(self, ebar, ebar_n=None, dt=None):
        """Flow stress and its derivative with respect to ebar (at fixed ebar_n, dt)."""
        e = np.maximum(ebar, self.eps_floor)
        h, dh = self.A + self.B * e**self.n, self.n * self.B * e ** (self.n - 1)
        if not self.rate_dependent or dt is None or dt <= 0.0:
            return h, dh
        rate = np.maximum(ebar - ebar_n, 0.0) / dt
        active = rate > self.eps0_dot
        ratio = np.where(active, rate / self.eps0_dot, 1.0)
        R = 1.0 + self.C_rate * np.log(ratio)
        dR = np.where(active, self.C_rate / np.maximum(ebar - ebar_n, 1e-300), 0.0)
        return h * R, dh * R + h * dR

    def potential(self, eps, eps_p, ebar, ebar_n, dt=None):
        """Incremental potential at the updated state:
        psi = 1/2 (eps - eps_p) C (eps - eps_p) + int_{ebar_n}^{ebar} sig_y de,
        with sig_y the flow stress of the step, including the Johnson-Cook rate factor when the
        material is rate dependent and dt is given. Its derivative with respect to eps is the
        return-mapped stress."""
        ee = eps - eps_p
        we = 0.5 * np.einsum("...i,ij,...j->...", ee, self.C(), ee)
        P = lambda e: self.A * e + self.B * e ** (self.n + 1) / (self.n + 1)
        psi = we + P(ebar) - P(ebar_n)
        if self.rate_dependent and dt is not None and dt > 0.0:
            psi = psi + self.rate_dissipation(ebar, ebar_n, dt)
        return psi

    def rate_dissipation(self, ebar, ebar_n, dt, n_gauss=32):
        """int_{ebar_n}^{ebar} h(e) (R(e) - 1) de, the rate part of the step dissipation, with
        h = A + B e^n and R - 1 = C ln((e - ebar_n) / (dt eps0_dot)) above the reference rate
        (zero below it). Substituting s = e - ebar_n = s0 exp(u), s0 = dt eps0_dot, gives
        int_0^U h(ebar_n + s0 e^u) C u s0 e^u du with U = ln((ebar - ebar_n) / s0), a smooth
        integrand integrated by Gauss-Legendre. It is convex in ebar, since h (R - 1) >= 0 is
        non-decreasing."""
        ebar, ebar_n = np.broadcast_arrays(np.asarray(ebar, float), np.asarray(ebar_n, float))
        s0 = dt * self.eps0_dot
        ds = np.maximum(ebar - ebar_n, 0.0)
        U = np.log(np.maximum(ds, s0) / s0)            # 0 below the reference rate
        x, w = np.polynomial.legendre.leggauss(n_gauss)
        u = 0.5 * U[..., None] * (x + 1.0)
        e = ebar_n[..., None] + s0 * np.exp(u)
        h = self.A + self.B * np.maximum(e, 0.0) ** self.n
        return 0.5 * U * np.sum(w * h * self.C_rate * u * s0 * np.exp(u), -1)

    # ------------------------------------------------------------------------------
    def update(self, eps, eps_p_n, ebar_n, dt=None, iters=80):
        """eps, eps_p_n: (..., 3); ebar_n: (...). Returns sigma, C_alg (...,3,3), eps_p, ebar.
        dt is the time increment (used only when rate dependent)."""
        E, nu, G = self.E, self.nu, self.G
        C = self.C()
        sig_tr = (eps - eps_p_n) @ C.T
        M = np.array([[E / (1 - nu), E / (1 - nu), 0], [-2 * G, 2 * G, 0], [0, 0, G]])
        Nmat = np.array([[0.5, -0.5, 0], [0.5, 0.5, 0], [0, 0, 1.0]])  # x -> sigma
        x_tr = np.stack([sig_tr[..., 0] + sig_tr[..., 1], sig_tr[..., 1] - sig_tr[..., 0], sig_tr[..., 2]], -1)
        a = E / (3 * (1 - nu))

        def seq(x):
            return np.sqrt(np.maximum(x[..., 0] ** 2 / 4 + 3 * x[..., 1] ** 2 / 4 + 3 * x[..., 2] ** 2, 1e-300))

        sy_n, _ = self.yield_stress(ebar_n)
        plastic = seq(x_tr) > sy_n * (1 + 1e-12)

        sigma = sig_tr.copy()
        Calg = np.broadcast_to(C, sig_tr.shape + (3,)).copy()
        eps_p = eps_p_n.copy()
        ebar = ebar_n.copy()
        if not plastic.any():
            return sigma, Calg, eps_p, ebar

        xt = x_tr[plastic]
        en = ebar_n[plastic]
        S = lambda dg: np.stack([1 / (1 + a * dg), 1 / (1 + 2 * G * dg), 1 / (1 + 2 * G * dg)], -1)
        dS = lambda dg: np.stack([-a / (1 + a * dg) ** 2, -2 * G / (1 + 2 * G * dg) ** 2,
                                  -2 * G / (1 + 2 * G * dg) ** 2], -1)

        def g_and_dg(dg, k=slice(None)):
            xk, ek = xt[k], en[k]
            x = S(dg) * xk
            se = seq(x)
            sy, H = self.yield_stress(ek + 2.0 / 3.0 * dg * se, ek, dt)
            dse_dx = np.stack([x[:, 0] / 4, 3 * x[:, 1] / 4, 3 * x[:, 2]], -1) / se[:, None]
            dse = (dse_dx * dS(dg) * xk).sum(-1)
            g = se - sy
            gp = dse - H * 2.0 / 3.0 * (se + dg * dse)
            return g, gp, x, se, H, dse_dx

        # safeguarded Newton on dg in [0, hi]; g(0) > 0 and g decreases
        lo = np.zeros(len(xt))
        hi = np.full(len(xt), 1.0 / G)
        while True:
            g_hi = g_and_dg(hi)[0]
            if np.all(g_hi < 0):
                break
            hi = np.where(g_hi >= 0, hi * 10, hi)
        # each point iterates until its own correction is at round-off; converged points drop out
        dg = np.zeros(len(xt))
        act = np.arange(len(xt))
        for _ in range(iters):
            d = dg[act]
            g, gp, *_ = g_and_dg(d, act)
            lo_a = np.where(g > 0, d, lo[act])
            hi_a = np.where(g <= 0, d, hi[act])
            lo[act], hi[act] = lo_a, hi_a
            step = d - g / np.where(gp < 0, gp, -1.0)
            bad = (step <= lo_a) | (step >= hi_a) | ~np.isfinite(step)
            d_new = np.where(bad, 0.5 * (lo_a + hi_a), step)
            dg[act] = d_new
            act = act[np.abs(d_new - d) > 1e-15 * np.maximum(d_new, 1e-30) + 1e-300]
            if not len(act):
                break
        g, gp, x, se, H, dse_dx = g_and_dg(dg)

        # consistent tangent: dx/dx_tr = S + (S' x_tr) (x) d(dg)/d(x_tr)
        c = 1 - H * 2.0 / 3.0 * dg
        dg_dxt = -(c[:, None] * dse_dx * S(dg)) / gp[:, None]
        dx_dxt = np.einsum("pi,ij->pij", S(dg), np.eye(3)) + (dS(dg) * xt)[:, :, None] * dg_dxt[:, None, :]
        Cp = Nmat @ dx_dxt @ M

        sig_p = x @ Nmat.T
        sigma[plastic] = sig_p
        Calg[plastic] = 0.5 * (Cp + np.swapaxes(Cp, -1, -2))  # symmetric for associative J2
        eps_p[plastic] = eps[plastic] - np.linalg.solve(C, sig_p.T).T
        ebar[plastic] = en + 2.0 / 3.0 * dg * se
        return sigma, Calg, eps_p, ebar
