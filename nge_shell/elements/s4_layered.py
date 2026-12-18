"""Layered S4-like shell for inelastic materials, vectorised over all elements of a mesh.

Same kinematics as ShellS4 (QM6 membrane, Mindlin bending, MITC4 shear, drilling penalty,
warping correction). Membrane and bending are integrated through the thickness with
Simpson's rule (as Abaqus *SHELL SECTION) and a plane-stress material at every
Gauss point x layer; transverse shear and drilling stay elastic, as in Abaqus.

The incompatible-mode parameters alpha are internal: for each evaluation they are solved
from the element's own equilibrium f_alpha = 0 (local Newton), and the tangent is condensed.

Works on flat local DOFs d (nel, 24), node-major [u, v, w, tx, ty, tz].
"""
from __future__ import annotations

import numpy as np

from .s4 import GAUSS_2x2, ShellS4, element_frame, shape_q4

_MEM = np.ravel(np.column_stack([np.arange(4) * 6, np.arange(4) * 6 + 1]))
_BEND = np.ravel(np.column_stack([np.arange(4) * 6 + 2, np.arange(4) * 6 + 3, np.arange(4) * 6 + 4]))


class LayeredS4Mesh:
    def __init__(self, nodes, quads, material, thickness, n_layers=5, **elastic_kw):
        self.mat = material
        self.t = float(thickness)
        if n_layers % 2 == 0:
            raise ValueError("Simpson's rule needs an odd number of section points")
        self.z = np.linspace(-self.t / 2, self.t / 2, n_layers)
        hz = self.t / (n_layers - 1)
        w = np.ones(n_layers)
        w[1:-1:2], w[2:-1:2] = 4, 2
        self.wz = w * hz / 3
        nel = len(quads)
        self.nel = nel
        Bm = np.zeros((nel, 4, 3, 8))
        Ba = np.zeros((nel, 4, 3, 4))
        Bb = np.zeros((nel, 4, 3, 12))
        dJ = np.zeros((nel, 4))
        Ksd = np.zeros((nel, 24, 24))   # elastic transverse shear + drilling
        W = np.zeros((nel, 24, 24))     # warping correction, local actual -> projected
        el = ShellS4(E=material.E, nu=material.nu, thickness=self.t, **elastic_kw)
        el_mb = ShellS4(E=material.E, nu=material.nu, thickness=self.t, kappa=0.0, drill_factor=0.0,
                        **{k: v for k, v in elastic_kw.items() if k not in ("kappa", "drill_factor")})
        for e, q in enumerate(quads):
            Xe = np.asarray(nodes)[q]
            _, _, xy, h = element_frame(Xe)
            Ksd[e] = el.local_stiffness(xy) - el_mb.local_stiffness(xy)
            W[e] = np.eye(24)
            if el.warping_correction:
                for a in range(4):
                    W[e, 6 * a + 0, 6 * a + 4] = -h[a]
                    W[e, 6 * a + 1, 6 * a + 3] = h[a]
            _, dN0 = shape_q4(0.0, 0.0)
            J0 = dN0 @ xy
            d0 = np.linalg.det(J0)
            for g, (xi, eta) in enumerate(GAUSS_2x2):
                N, dN = shape_q4(xi, eta)
                J = dN @ xy
                dJ[e, g] = np.linalg.det(J)
                dNx = np.linalg.solve(J, dN)
                Bm[e, g, 0, 0::2] = dNx[0]
                Bm[e, g, 1, 1::2] = dNx[1]
                Bm[e, g, 2, 0::2] = dNx[1]
                Bm[e, g, 2, 1::2] = dNx[0]
                dPx = (d0 / dJ[e, g]) * np.linalg.solve(J0, np.array([[-2 * xi, 0.0], [0.0, -2 * eta]]))
                Ba[e, g, 0, 0:2] = dPx[0]
                Ba[e, g, 1, 2:4] = dPx[1]
                Ba[e, g, 2, 0:2] = dPx[1]
                Ba[e, g, 2, 2:4] = dPx[0]
                # bending on (w, tx, ty): kx = d(ty)/dx, ky = -d(tx)/dy, kxy = d(ty)/dy - d(tx)/dx
                Bb[e, g, 0, 2::3] = dNx[0]
                Bb[e, g, 1, 1::3] = -dNx[1]
                Bb[e, g, 2, 2::3] = dNx[1]
                Bb[e, g, 2, 1::3] = -dNx[0]
        self.Bm, self.Ba, self.Bb, self.dJ, self.Ksd, self.W = Bm, Ba, Bb, dJ, Ksd, W

        # finite strain: displacement gradient G = [H11, H12, H21, H22] = Lg @ [um, alpha]
        Lg = np.zeros((nel, 4, 4, 12))
        Lg[:, :, 0, 0:8:2] = Bm[:, :, 0, 0::2]   # du/dx
        Lg[:, :, 1, 0:8:2] = Bm[:, :, 1, 1::2]   # du/dy
        Lg[:, :, 2, 1:8:2] = Bm[:, :, 0, 0::2]   # dv/dx
        Lg[:, :, 3, 1:8:2] = Bm[:, :, 1, 1::2]   # dv/dy
        Lg[:, :, 0, 8:10] = Ba[:, :, 0, 0:2]
        Lg[:, :, 1, 8:10] = Ba[:, :, 2, 0:2]
        Lg[:, :, 2, 10:12] = Ba[:, :, 2, 2:4]
        Lg[:, :, 3, 10:12] = Ba[:, :, 1, 2:4]
        self.Lg = Lg
        self.Bma = np.concatenate([Bm, Ba], -1)  # small strain membrane on [um, alpha]
        self.finite_strain = False

    def subset(self, idx):
        """The same mesh section restricted to elements idx (per-element arrays sliced, shared
        material and layers), for a response on part of the mesh."""
        import copy
        sub = copy.copy(self)
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == self.nel:
                setattr(sub, k, v[idx])
        sub.nel = len(idx)
        return sub

    def initial_state(self):
        nl = len(self.z)
        return {"eps_p": np.zeros((self.nel, 4, nl, 3)), "ebar": np.zeros((self.nel, 4, nl)),
                "alpha": np.zeros((self.nel, 4))}

    # ----------------------------------------------------------------------------------
    def _membrane(self, y):
        """Membrane strain at the Gauss points from y = [um, alpha] (nel, 12): strain (nel,4,3),
        its gradient (nel,4,3,12) and, for finite strain, its Hessian (nel,4,3,12,12)."""
        if not self.finite_strain:
            return np.einsum("egij,ej->egi", self.Bma, y), self.Bma, None
        from ..core.strain import hencky_with_derivatives
        G = np.einsum("egij,ej->egi", self.Lg, y)
        e, dE, d2E = hencky_with_derivatives(G.reshape(-1, 4))
        n = self.nel
        e, dE, d2E = e.reshape(n, 4, 3), dE.reshape(n, 4, 3, 4), d2E.reshape(n, 4, 3, 4, 4)
        Ee = np.einsum("egik,egkj->egij", dE, self.Lg)
        He = np.einsum("egkp,egikl,eglq->egipq", self.Lg, d2E, self.Lg)
        return e, Ee, He

    def _section(self, y, wb, state, extra=None):
        em, Ee, He = self._membrane(y)
        kap = np.einsum("egij,ej->egi", self.Bb, wb)
        eps = em[:, :, None, :] + self.z[None, None, :, None] * kap[:, :, None, :]
        sig, Ct, eps_p, ebar = self.mat.update(eps, state["eps_p"], state["ebar"], **(extra or {}))
        wz, z = self.wz, self.z
        N = np.einsum("l,egli->egi", wz, sig)
        Mo = np.einsum("l,egli->egi", wz * z, sig)
        A = np.einsum("l,eglij->egij", wz, Ct)
        Bc = np.einsum("l,eglij->egij", wz * z, Ct)
        D = np.einsum("l,eglij->egij", wz * z * z, Ct)
        dJ = self.dJ
        fy = np.einsum("eg,egij,egi->ej", dJ, Ee, N)
        Kyy = np.einsum("eg,egki,egkl,eglj->eij", dJ, Ee, A, Ee, optimize=True)
        if He is not None:
            Kyy += np.einsum("eg,egi,egipq->epq", dJ, N, He)
        self._last_psi = None
        if hasattr(self.mat, "potential"):
            pot = self.mat.potential(eps, eps_p, ebar, state["ebar"], **(extra or {}))
            self._last_psi = np.einsum("eg,l,egl->e", dJ, wz, pot)
        return fy, Kyy, Ee, N, Mo, A, Bc, D, sig, eps_p, ebar

    def recover(self, d_local, state, extra=None, alpha_iters=50, max_halvings=30):
        """Material state alone at given displacements: the neural element's post-step state
        recovery. Same equations as response(), but no element force or tangent: the
        incompatible-mode Newton needs only the mode rows of the section force and stiffness,
        and each element leaves the loop as soon as its own correction is at round-off. The
        classical solver does not use this; it needs force and tangent in every iteration.

        Safeguarded: at fixed nodal displacements, alpha minimises the element's incremental
        energy Pi(alpha) = sum_g dJ sum_l w_l psi(eps(alpha)) (psi the material's incremental
        potential, grad Pi = f_alpha, Hess Pi = K_aa). Under small strain Pi is convex in alpha,
        so Newton with Armijo backtracking on Pi converges from any start; a full step that
        lowers Pi is taken unchanged, so well-behaved elements give the plain Newton result.
        Without it, a step that takes an element from elastic far past yield can overshoot
        across the yield kink and run away. (Rate-dependent material, no potential: the merit
        is |f_alpha|^2.) The returned state is that of the final alpha; "converged" flags
        the elements whose full Newton correction reached round-off within alpha_iters."""
        d = np.einsum("eij,ej->ei", self.W, d_local)
        um, wb = d[:, _MEM], d[:, _BEND]
        dJ, wz, z = self.dJ, self.wz, self.z
        nl = len(z)
        bend = z[None, None, :, None] * np.einsum("egij,ej->egi", self.Bb, wb)[:, :, None, :]
        base = None if self.finite_strain else np.einsum("egij,ej->egi", self.Bm, um)[:, :, None, :] + bend
        use_pot = hasattr(self.mat, "potential") and not getattr(self.mat, "rate_dependent", False)
        if self.finite_strain:
            from ..core.strain import hencky_with_derivatives

        def evaluate(act, al):
            """state, merit, f_alpha, K_aa of elements act at alpha = al"""
            if self.finite_strain:
                Lk = self.Lg[act]
                G = np.einsum("egij,ej->egi", Lk, np.concatenate([um[act], al], 1))
                n = len(act)
                em, dE, d2E = hencky_with_derivatives(G.reshape(-1, 4))
                em, dE, d2E = em.reshape(n, 4, 3), dE.reshape(n, 4, 3, 4), d2E.reshape(n, 4, 3, 4, 4)
                eps = em[:, :, None, :] + bend[act]
                La = Lk[..., 8:]
                Ea = np.einsum("egik,egkj->egij", dE, La)
            else:
                Ea = self.Ba[act]
                eps = base[act] + np.einsum("egij,ej->egi", Ea, al)[:, :, None, :]
            s, Ct, ep, eb = self.mat.update(eps, state["eps_p"][act], state["ebar"][act], **(extra or {}))
            N = np.einsum("l,egli->egi", wz, s)
            A = np.einsum("l,eglij->egij", wz, Ct)
            fa = np.einsum("eg,egji,egj->ei", dJ[act], Ea, N)
            Kaa = np.einsum("eg,egki,egkl,eglj->eij", dJ[act], Ea, A, Ea, optimize=True)
            if self.finite_strain:
                Kaa += np.einsum("eg,egi,egkp,egikl,eglq->epq", dJ[act], N, La, d2E, La, optimize=True)
            if use_pot:
                merit = np.einsum("eg,l,egl->e", dJ[act], wz, self.mat.potential(eps, ep, eb, state["ebar"][act], **(extra or {})))
            else:
                merit = 0.5 * (fa * fa).sum(1)
            return s, ep, eb, merit, fa, Kaa

        def store(act, al, ev):
            alpha[act], sig[act], eps_p[act], ebar[act] = al, ev[0], ev[1], ev[2]
            merit[act], fa[act], Kaa[act] = ev[3], ev[4], ev[5]

        alpha = state["alpha"].copy()
        sig = np.zeros((self.nel, 4, nl, 3))
        eps_p, ebar = state["eps_p"].copy(), state["ebar"].copy()
        merit, fa, Kaa = np.zeros(self.nel), np.zeros((self.nel, 4)), np.zeros((self.nel, 4, 4))
        converged = np.zeros(self.nel, bool)
        act = np.arange(self.nel)
        store(act, alpha, evaluate(act, alpha))
        self.recover_halvings = 0
        for _ in range(alpha_iters):
            dal = -np.linalg.solve(Kaa[act], fa[act][..., None])[..., 0]
            if use_pot:
                slope = (fa[act] * dal).sum(1)
                # not a descent direction (finite strain, indefinite K_aa): scaled steepest descent
                bad = ~(slope < 0)
                if bad.any():
                    g = fa[act][bad]
                    dal[bad] = -g * (np.linalg.norm(dal[bad], axis=1) / np.maximum(np.linalg.norm(g, axis=1), 1e-300))[:, None]
                    slope[bad] = (fa[act][bad] * dal[bad]).sum(1)
            else:
                slope = -2.0 * merit[act]   # Newton direction: d|f|^2/2 along dal = -|f|^2
            # round-off: the full correction is negligible, the element is done
            done = np.abs(dal).max(1) <= 1e-12 * np.maximum(1.0, np.abs(alpha[act]).max(1))
            converged[act[done]] = True
            keep = ~done
            act, dal, slope = act[keep], dal[keep], slope[keep]
            if not len(act):
                break
            # backtracking: full step first; halve where Pi does not fall by the Armijo amount
            step = np.ones(len(act))
            todo = np.arange(len(act))
            for _h in range(max_halvings + 1):
                e = act[todo]
                al = alpha[e] + step[todo, None] * dal[todo]
                ev = evaluate(e, al)
                m0 = merit[e]
                tol = 1e-12 * np.maximum(np.abs(m0), 1e-300)
                ok = ev[3] <= m0 + 1e-4 * step[todo] * slope[todo] + tol
                if _h == max_halvings:
                    ok[:] = True
                if ok.any():
                    store(e[ok], al[ok], tuple(v[ok] for v in ev))
                todo = todo[~ok]
                if not len(todo):
                    break
                step[todo] *= 0.5
                self.recover_halvings += 1
        return {"eps_p": eps_p, "ebar": ebar, "alpha": alpha, "sigma": sig, "psi": None,
                "converged": converged}

    def response(self, d_local, state, extra=None, alpha_iters=10):
        """d_local (nel, 24) in the element frame at the actual nodes. Returns force (nel,24),
        tangent (nel,24,24), trial state."""
        d = np.einsum("eij,ej->ei", self.W, d_local)
        um, wb = d[:, _MEM], d[:, _BEND]
        alpha = state["alpha"].copy()
        for _ in range(alpha_iters):
            fy, Kyy, *_ = self._section(np.concatenate([um, alpha], 1), wb, state, extra)
            dal = -np.linalg.solve(Kyy[:, 8:, 8:], fy[:, 8:, None])[..., 0]
            alpha += dal
            if np.abs(dal).max() <= 1e-12 * max(1.0, np.abs(alpha).max()):
                break
        fy, Kyy, Ee, N, Mo, A, Bc, D, sig, eps_p, ebar = self._section(
            np.concatenate([um, alpha], 1), wb, state, extra)
        Bb, dJ = self.Bb, self.dJ
        f = np.zeros((self.nel, 24))
        f[:, _MEM] = fy[:, :8]
        f[:, _BEND] = np.einsum("eg,egij,egi->ej", dJ, Bb, Mo)
        k = lambda P, C, Q: np.einsum("eg,egki,egkl,eglj->eij", dJ, P, C, Q, optimize=True)
        Kyb = k(Ee, Bc, Bb)  # (nel, 12, 12)
        K = np.zeros((self.nel, 24, 24))
        K[:, _MEM[:, None], _MEM[None, :]] = Kyy[:, :8, :8]
        K[:, _MEM[:, None], _BEND[None, :]] = Kyb[:, :8]
        K[:, _BEND[:, None], _MEM[None, :]] = np.swapaxes(Kyb[:, :8], 1, 2)
        K[:, _BEND[:, None], _BEND[None, :]] = k(Bb, D, Bb)
        Kga = np.zeros((self.nel, 24, 4))
        Kga[:, _MEM] = Kyy[:, :8, 8:]
        Kga[:, _BEND] = np.swapaxes(Kyb[:, 8:], 1, 2)
        Kaa = Kyy[:, 8:, 8:]
        K -= Kga @ np.linalg.solve(Kaa, np.swapaxes(Kga, 1, 2))
        f += np.einsum("eij,ej->ei", self.Ksd, d)
        K += self.Ksd
        psi = None
        if self._last_psi is not None:  # element incremental pseudo-potential, grad = f
            psi = self._last_psi + 0.5 * np.einsum("ei,eij,ej->e", d, self.Ksd, d)
        # back to actual-node local DOFs
        f = np.einsum("eji,ej->ei", self.W, f)
        K = np.swapaxes(self.W, 1, 2) @ K @ self.W
        trial = {"eps_p": eps_p, "ebar": ebar, "alpha": alpha, "sigma": sig, "psi": psi}
        return f, K, trial
