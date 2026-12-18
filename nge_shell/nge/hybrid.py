"""Hybrid Newton solver with neural shell elements (small deformation).

During the Newton iterations of a step, every element's force and tangent come from the
neural pseudo-potential W_e(d; state_n), state frozen at the start of the step (membrane and
bending learned, transverse shear and drilling classical, see model.py). After the
step converges, the material state is recovered classically: one return mapping per Gauss
point and layer at the converged d (the paper's post-convergence state recovery). A
rate-dependent element is conditioned on the step's dt as well (re-conditioned whenever the
solver changes dt, e.g. on a cutback).

fast_recovery (default): the classical recovery runs only in elements where the overstress gate
is positive at some Gauss point and layer at the converged d. The gate's trial strain is the
exact classical elastic trial (incompatible modes condensed, plastic strain offsets included),
so in every other element the classical step is elastic: plastic strain and ebar stay as they
are, and the classical solve would give back the elastic solution. Those elements keep their
incompatible-mode guess alpha (only a start value for later recoveries) and their stored stress
(sigma, not used by the solver). The recovery cost then follows the plastic zone, not the mesh.

lean_recovery (default): the recovered elements use LayeredS4Mesh.recover, the state update
without element force and tangent (which only the Newton iterations need), instead of response.
Its local incompatible-mode solve is safeguarded (line search on the element energy); if it still
does not converge in some element, commit() returns False and the solver halves the step.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.func import hessian, vmap

from ..core.inelastic import InelasticShellModel
from .data import node_state
from .model import ARCHS_RATE, ARCHS, N_MB, OVERSTRESS_KINDS, NeuralShellElement


def load_element(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    corr, rate = ck.get("correction", "affine"), ck.get("rate", False)
    want = ARCHS_RATE.get(corr) if rate else ARCHS[corr]
    if ck.get("arch") != want:
        raise ValueError(f"{path}: checkpoint energy form {ck.get('arch')!r}, this code is {want!r}")
    net = NeuralShellElement(n_state=ck["n_state"], encoder=ck.get("encoder", "mpnn"), correction=corr, rate=rate)
    net.load_state_dict(ck["state_dict"])
    return net.to(device, torch.float64).eval()


def hat_hessian(net):
    """Per-element Hessian of W_hat in y: (y (B,24), hat inputs) -> (B,24,24)."""
    def w_hat(y, Q):
        return net.energy_hat(y[None], {k: v[None] for k, v in Q.items()})[0]
    return vmap(hessian(w_hat, argnums=0))


@torch.no_grad()
def condition_subset(net, P, xl_t, t_t, state, idx, dt=None):
    """P with the entries of elements idx recomputed (every entry of P is batched by element).
    Returns a new dict of new tensors; the old P is left untouched."""
    if len(idx) == 0:
        return P
    it = torch.as_tensor(idx, device=xl_t.device)
    st = torch.tensor(node_state({k: state[k][idx] for k in ("eps_p", "ebar")}), device=xl_t.device)
    Ps = net.prepare(xl_t[it], t_t[it], st, dt)
    return {k: v.index_copy(0, it, Ps[k]) for k, v in P.items()}


class NeuralShellModel(InelasticShellModel):
    def __init__(self, nodes, quads, material, thickness, net, device="cuda", fast_recovery=True,
                 lean_recovery=True):
        super().__init__(nodes, quads, material, thickness, kinematics="small")
        self.net, self.device, self.fast_recovery, self.lean_recovery = net, device, fast_recovery, lean_recovery
        self.n_recovered = []
        self.xl_t = torch.tensor(self.xl0.numpy()[:, :, :2], device=device)
        self.t_t = torch.full((len(self.quads),), float(thickness), device=device)
        self._condition()

        self._hess = hat_hessian(net)
        # rotation to global and scatter into the CSR data run on the device; only the
        # assembled vectors come back to the host
        self.T0_t = torch.tensor(self.T0, device=device)
        self.edofs_t = torch.tensor(self.edofs.ravel(), device=device)
        self.slot_t = torch.tensor(self.pattern()[2], device=device)

    @torch.no_grad()
    def _condition(self, idx=None):
        """The step-independent network inputs P (net.prepare). idx: re-condition only these
        elements, the ones whose plastic state changed at the last commit; P depends on an
        element's own geometry, thickness and plastic state only (and on dt for the rate
        network, where a new dt re-conditions every element), so the rest are unchanged."""
        dt = torch.tensor(self.dt, device=self.device) if self.net.rate else None
        if idx is None or not getattr(self, "incremental_condition", True) or (self.net.rate and self.dt != self._P_dt):
            st = torch.tensor(node_state(self.state), device=self.device)
            self._P_dt = self.dt
            self.P = self.net.prepare(self.xl_t, self.t_t, st, dt)
            return
        self.P = condition_subset(self.net, self.P, self.xl_t, self.t_t, self.state, idx, dt)

    def force_and_tangent(self):
        if self.net.rate and self.dt != self._P_dt:
            self._condition()
        q = self._q()
        P = self.P
        if self.net.correction_kind in OVERSTRESS_KINDS:
            return self._force_and_tangent_closed(torch.tensor(q, device=self.device), P)
        dbar = np.einsum("eij,ej->ei", self.T0, q)
        d = torch.tensor(dbar, device=self.device, requires_grad=True)
        W = self.net.energy_from(d, P, self.t_t)
        (fb,) = torch.autograd.grad(W.sum(), d)
        with torch.no_grad():
            Smb, Ssd = P["S"][:, :N_MB], P["S"][:, N_MB:]
            y = (Smb @ d[..., None])[..., 0] / self.net.eps_ref - P["xp"]
            H = self._hess(y, self.net.hat_inputs(P))
            scale = self.net.sigma_ref * self.t_t * P["A"] / self.net.eps_ref**2
            Kb = scale[:, None, None] * (Smb.transpose(1, 2) @ H @ Smb)
            Kb += Ssd.transpose(1, 2) @ (P["k_sd"][..., None] * Ssd)   # classical shear + drill
            T0 = self.T0_t
            fe = (T0.transpose(1, 2) @ fb.detach()[..., None])[..., 0]
            Ke = T0.transpose(1, 2) @ Kb @ T0
        return self._scatter(fe, Ke)

    @torch.no_grad()
    def _scatter(self, fe, Ke):
        f = torch.zeros(self.ndof, device=self.device).index_add_(0, self.edofs_t, fe.reshape(-1))
        data = torch.zeros(len(self.pattern()[1]), device=self.device).index_add_(0, self.slot_t, Ke.reshape(-1))
        return f.cpu().numpy(), self.csr(data.cpu().numpy())

    @torch.no_grad()
    def _force_and_tangent_closed(self, q, P):
        """Overstress corrections: force and tangent in global axes from the closed-form
        gradient and Hessian of W_hat (no autograd). With G = S_mb T0 (strain rows in global
        axes) and the classical shear + drilling stiffness K_sd in global axes, both fixed
        while P is (one step):
            f_e = c G^T grad W_hat + K_sd q,   K_e = (c / eps_ref) G^T Hess W_hat G + K_sd,
        c = sigma_ref t A / eps_ref, y = G q / eps_ref - x_p."""
        net = self.net
        if getattr(self, "_geo_P", None) is not P:
            T0 = self.T0_t
            Ssd = P["S"][:, N_MB:] @ T0
            self._G = P["S"][:, :N_MB] @ T0
            self._Ksd = Ssd.transpose(1, 2) @ (P["k_sd"][..., None] * Ssd)
            self._c = net.sigma_ref * self.t_t * P["A"] / net.eps_ref
            self._geo_P = P
        G, c = self._G, self._c
        y = (G @ q[..., None])[..., 0] / net.eps_ref - P["xp"]
        g, H = net.grad_hessian_hat(y, P)
        Gt = G.transpose(1, 2)
        fe = c[:, None] * (Gt @ g[..., None])[..., 0] + (self._Ksd @ q[..., None])[..., 0]
        Ke = (c / net.eps_ref)[:, None, None] * (Gt @ H @ G) + self._Ksd
        return self._scatter(fe, Ke)

    def commit(self):
        # classical state recovery at the converged displacements
        dbar = np.einsum("eij,ej->ei", self.T0, self._q())
        if not self.fast_recovery:
            _, _, self.trial = self.sec.response(dbar, self.state, self.material_extra())
            self.n_recovered.append(len(self.quads))
        else:
            with torch.no_grad():
                d = torch.tensor(dbar, device=self.device)
                y = (self.P["S"][:, :N_MB] @ d[..., None])[..., 0] / self.net.eps_ref - self.P["xp"]
                idx = np.flatnonzero((self.net.overstress(y, self.P) > 0).any(2).any(1).cpu().numpy())
            trial = {k: v.copy() for k, v in self.state.items()}
            nl = len(self.sec.z)
            trial["sigma"] = getattr(self, "sigma", np.zeros((len(self.quads), 4, nl, 3))).copy()
            if len(idx):
                sub, st = self.sec.subset(idx), {k: v[idx] for k, v in self.state.items()}
                if self.lean_recovery:
                    tr = sub.recover(dbar[idx], st, self.material_extra())
                    self.recover_halvings = getattr(self, "recover_halvings", 0) + sub.recover_halvings
                else:
                    _, _, tr = sub.response(dbar[idx], st, self.material_extra())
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
        self._condition(idx if self.fast_recovery else None)
