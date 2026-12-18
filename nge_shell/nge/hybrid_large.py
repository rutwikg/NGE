"""Hybrid Newton solver with large-deformation neural shell elements (corotational).

As core/inelastic.py with kinematics "corot": d_bar(q) from the corotational map, f = J^T f_bar,
K = J^T K_bar J + Hess_q(f_bar . d_bar). f_bar, K_bar come from the neural energy W(d_bar, alpha)
(model_large.py): per element a few Newton iterations solve dW/dalpha = 0, then f_bar = dW/dd and
K_bar = W_dd - W_da W_aa^-1 W_ad.
State frozen during the step; after convergence the material
state is recovered classically (return mapping at the converged d_bar, Hencky strain).

fast (default, infconv models): the closed-form gradient and Hessian of the element energy
(NeuralShellElementLarge.grad_hessian_da, equal to autodiff to round-off) replace vmap(hessian);
the alpha Newton runs only on elements not yet converged; the corotational map, its Jacobian
and geometric Hessian, and the scatter into the CSR data run on the device; and the classical
recovery runs only in elements with a plastic point at the converged state (as hybrid.py's
fast_recovery: an element whose every point is elastic has the exact classical elastic energy,
so its alpha solves the classical equations and the classical step is elastic), using the
state update without force and tangent (LayeredS4Mesh.recover). Elastic elements keep their
plastic state and take the neural alpha as the next start value.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch.func import grad, hessian, vmap

from ..core.inelastic import InelasticShellModel, _dbar, _geo_hess, _jac
from .data import node_state
from .hybrid import condition_subset
from .model import _d0
from .model_large import ARCHS_RATE_LARGE, ARCHS_LARGE, NeuralShellElementLarge


def load_large(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    corr, rate = ck.get("correction", "overstress"), ck.get("rate", False)
    want = ARCHS_RATE_LARGE.get(corr) if rate else ARCHS_LARGE.get(corr)
    if ck.get("arch") != want:
        raise ValueError(f"{path}: checkpoint energy form {ck.get('arch')!r}, this code is {want!r}")
    net = NeuralShellElementLarge(n_state=ck["n_state"], encoder=ck.get("encoder", "gatv2"), correction=corr,
                                  rate=rate)
    net.load_state_dict(ck["state_dict"])
    return net.to(device, torch.float64).eval()


class NeuralLargeShellModel(InelasticShellModel):
    def __init__(self, nodes, quads, material, thickness, net, device="cuda", alpha_iters=8, fast=True):
        super().__init__(nodes, quads, material, thickness, kinematics="corot")
        # warping offsets at round-off (e.g. a latitude-longitude grid on a sphere) are not warping
        if np.abs(self.sec.W - np.eye(24)).max() > 1e-9 * np.abs(np.asarray(nodes)).max():
            raise ValueError("neural large-deformation element: flat elements only (no warping)")
        self.net, self.device, self.alpha_iters = net, device, alpha_iters
        self.fast = fast and net.correction_kind == "infconv"
        self.n_recovered = []
        self.xl_t = torch.tensor(self.xl0.numpy()[:, :, :2], device=device)
        self.t_t = torch.full((len(self.quads),), float(thickness), device=device)
        self._condition()

        def w(z, Q, t):
            return net.energy_da(z[None, :24], z[None, 24:], {k: v[None] for k, v in Q.items()}, t[None])[0]
        g, h = vmap(grad(w)), vmap(hessian(w))
        if net.correction_kind == "infconv":     # solve the return outside the transforms
            def with_root(f):
                def call(z, P, t):
                    dg, on = net.infconv_root(z[:, :24], z[:, 24:], P)
                    return f(z, P | {"dg": dg, "on": on}, t)
                return call
            g, h = with_root(g), with_root(h)
        self._grad, self._hess = g, h
        if self.fast:
            self.Xe_t, self.xl0_t, self.R0_t = (v.to(device) for v in (self.Xe, self.xl0, self.R0))
            self.edofs_t = torch.tensor(self.edofs.ravel(), device=device)
            self.slot_t = torch.tensor(self.pattern()[2], device=device)

    @torch.no_grad()
    def _condition(self, idx=None):
        """As NeuralShellModel._condition: idx re-conditions only the elements whose plastic
        state changed; alpha (cheap, changes everywhere) is always refreshed."""
        dt = torch.tensor(self.dt, device=self.device) if self.net.rate else None
        if idx is None or not getattr(self, "incremental_condition", True) or (self.net.rate and self.dt != self._P_dt):
            st = torch.tensor(node_state(self.state), device=self.device)
            self._P_dt = self.dt
            self.P = self.net.prepare(self.xl_t, self.t_t, st, dt)
        else:
            self.P = condition_subset(self.net, self.P, self.xl_t, self.t_t, self.state, idx, dt)
        self.a = torch.tensor(self.state["alpha"], device=self.device) / self.P["L"][:, None]

    def snapshot(self):
        # the incompatible modes a are iterated with the displacements and must be restored with
        # them when an attempt is rejected; otherwise the cut-back attempt starts from the modes
        # of the failed iterate
        return self.u.copy(), self.psi.copy(), self.a.clone()

    def restore(self, snap):
        self.u, self.psi, self.a = snap[0].copy(), snap[1].copy(), snap[2].clone()

    def neural_response(self, dbar):
        d = torch.tensor(dbar, device=self.device)
        a = self.a.clone()
        with torch.no_grad():
            g = self._grad(torch.cat([d, a], 1), self.P, self.t_t)[:, 24:]
            for _ in range(self.alpha_iters):
                H = self._hess(torch.cat([d, a], 1), self.P, self.t_t)
                da = -torch.linalg.solve(H[:, 24:, 24:], g[..., None])[..., 0]
                # backstop: per element, halve the step until the residual does not grow
                s = torch.ones_like(a[:, :1])
                for _ in range(6):
                    g_new = self._grad(torch.cat([d, a + s * da], 1), self.P, self.t_t)[:, 24:]
                    worse = (g_new.norm(dim=1) > g.norm(dim=1) * (1 + 1e-9) + 1e-30)[:, None]
                    if not worse.any():
                        break
                    s = torch.where(worse, 0.5 * s, s)
                a, g = a + s * da, g_new
                if (s * da).abs().max() <= 1e-12 * max(1.0, a.abs().max().item()):
                    break
            self.a = a
            z = torch.cat([d, a], 1)
            G, H = self._grad(z, self.P, self.t_t), self._hess(z, self.P, self.t_t)
            Kda, Kaa = H[:, :24, 24:], H[:, 24:, 24:]
            K = H[:, :24, :24] - Kda @ torch.linalg.solve(Kaa, Kda.transpose(1, 2))
        return G[:, :24].cpu().numpy(), K.cpu().numpy()

    @torch.no_grad()
    def neural_response_fast(self, d):
        """As neural_response from the closed-form gradient and Hessian, with the alpha Newton on the
        elements not yet converged only. Each element's force and tangent are those of its last
        evaluation, taken after its last alpha correction (as neural_response). Device tensors."""
        net, P, t = self.net, self.P, self.t_t
        a = self.a.clone()
        g, H = net.grad_hessian_da(d, a, P, t)
        act = torch.nonzero(g[:, 24:].norm(dim=1) > 1e-11 * g[:, :24].norm(dim=1) + 1e-30)[:, 0]
        sub = lambda idx: {k: (v[idx] if torch.is_tensor(v) and v.dim() and v.shape[0] == len(a) else v)
                           for k, v in P.items()}
        for _ in range(self.alpha_iters):
            if not len(act):
                break
            Pa, da_ = sub(act), -torch.linalg.solve(H[act, 24:, 24:], g[act, 24:, None])[..., 0]
            r0 = g[act, 24:].norm(dim=1)
            floor = 1e-11 * g[act, :24].norm(dim=1) + 1e-30       # round-off level of the mode residual
            s = torch.ones_like(r0)[:, None]
            for k in range(6):         # backstop: per element, halve the step until the residual does not grow
                gn, Hn = net.grad_hessian_da(d[act], a[act] + s * da_, Pa, t[act])
                worse = gn[:, 24:].norm(dim=1) > torch.maximum(r0 * (1 + 1e-9), floor)
                if not worse.any() or k == 5:      # (the last halving is kept, evaluated)
                    break
                s = torch.where(worse[:, None], 0.5 * s, s)
            step = s * da_
            a[act] += step
            g[act], H[act] = gn, Hn
            # converged: step at round-off, or no further progress (exact Hessian of a convex
            # sub-problem: a full step that does not cut the residual fourfold is at round-off)
            done = ((step.abs().amax(1) <= 1e-12 * a[act].abs().amax(1).clamp_min(1.0))
                    | (gn[:, 24:].norm(dim=1) > 0.25 * r0) | (gn[:, 24:].norm(dim=1) <= floor))
            act = act[~done]
            if not len(act):
                break
        self.a = a
        Kda, Kaa = H[:, :24, 24:], H[:, 24:, 24:]
        return g[:, :24], H[:, :24, :24] - Kda @ torch.linalg.solve(Kaa, Kda.transpose(1, 2))

    @torch.no_grad()
    def _force_and_tangent_fast(self):
        q = torch.tensor(self._q(), device=self.device)
        Qn = torch.tensor(self.Qn[self.quads], device=self.device)
        args = (self.Xe_t, self.xl0_t, self.R0_t, Qn, q)
        J = _jac(*args)
        fb, Kb = self.neural_response_fast(_dbar(*args))
        fe = (J.transpose(1, 2) @ fb[..., None])[..., 0]
        Ke = J.transpose(1, 2) @ Kb @ J + _geo_hess(fb, *args)
        f = torch.zeros(self.ndof, device=self.device).index_add_(0, self.edofs_t, fe.reshape(-1))
        data = torch.zeros(len(self.pattern()[1]), device=self.device).index_add_(0, self.slot_t, Ke.reshape(-1))
        return f.cpu().numpy(), self.csr(data.cpu().numpy())

    def force_and_tangent(self):
        if self.net.rate and self.dt != self._P_dt:     # new step size: re-condition, keep alpha
            a = self.a
            self._condition()
            self.a = a
        if self.fast:
            return self._force_and_tangent_fast()
        q = self._q()
        qt, Qn = torch.tensor(q), torch.tensor(self.Qn[self.quads])
        args = (self.Xe, self.xl0, self.R0, Qn, qt)
        dbar = _dbar(*args).numpy()
        J = _jac(*args).numpy()
        fb, Kb = self.neural_response(dbar)
        fe = np.einsum("eji,ej->ei", J, fb)
        Ke = np.swapaxes(J, 1, 2) @ Kb @ J + _geo_hess(torch.tensor(fb), *args).numpy()
        f = np.zeros(self.ndof)
        np.add.at(f, self.edofs.ravel(), fe.ravel())
        rows = np.repeat(self.edofs, 24, axis=1).ravel()
        cols = np.tile(self.edofs, (1, 24)).ravel()
        return f, sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(self.ndof, self.ndof))

    def commit(self):
        # classical state recovery at the converged deformational DOFs
        q = self._q()
        dbar = _dbar(self.Xe, self.xl0, self.R0, torch.tensor(self.Qn[self.quads]), torch.tensor(q)).numpy()
        if not self.fast:
            _, _, self.trial = self.sec.response(dbar, self.state, self.material_extra())
            self.n_recovered.append(len(self.quads))
        else:
            with torch.no_grad():
                d = torch.tensor(dbar, device=self.device)
                e = self.net.layer_strain(d, self.a, self.P)
                on = self.net.infconv_root(d, self.a, self.P)[1]
                idx = np.flatnonzero(on.any(2).any(1).cpu().numpy())
                alpha_n = (self.a * self.P["L"][:, None]).cpu().numpy()
                sig_el = (self.net.sigma_ref * e @ _d0(e, self.net.nu)).cpu().numpy()   # classical elastic stress
            trial = {k: v.copy() for k, v in self.state.items()}
            trial["alpha"], trial["sigma"] = alpha_n, sig_el
            if len(idx):
                tr = self.sec.subset(idx).recover(dbar[idx], {k: v[idx] for k, v in self.state.items()},
                                                  self.material_extra())
                for k in ("eps_p", "ebar", "alpha", "sigma"):
                    trial[k][idx] = tr[k]
                if "converged" in tr and not tr["converged"].all():
                    # the local incompatible-mode solve did not converge in some element: refuse
                    # the step (the solver restores the displacements and halves the step)
                    self.recovery_failures = getattr(self, "recovery_failures", 0) + 1
                    return False
            trial["psi"] = None
            self.trial = trial
            self.n_recovered.append(len(idx))
        super().commit()
        self._condition(idx if self.fast else None)
