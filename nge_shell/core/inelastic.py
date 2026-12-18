"""Path-dependent shell model: layered S4-like element with small or corotational kinematics.

kinematics = "small": d_bar = T0 q (linear, rotations additive)
kinematics = "corot": d_bar(q) from the corotational map in corot.py; then
    f = J^T f_bar,   K = J^T K_bar J + Hess_q( f_bar_frozen . d_bar(q) )
with J = d d_bar / d q, both by autodiff. Material state is committed per converged step.

The interface (force_and_tangent / update / commit / set_dofs) is what the Newton solver uses,
so a neural element only has to supply (f_bar, K_bar, state) from d_bar.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch.func import hessian, jacrev, vmap

from ..elements.s4 import element_frame
from ..elements.s4_layered import LayeredS4Mesh
from .corot import deformational, rodrigues

torch.set_default_dtype(torch.float64)


def _geo(fbar, X, xl0, R0, Qn, q):
    return fbar @ deformational(X, xl0, R0, Qn, q)


_jac = vmap(jacrev(deformational, argnums=4))
_dbar = vmap(deformational)
_geo_hess = vmap(hessian(_geo, argnums=5))


class InelasticShellModel:
    def __init__(self, nodes, quads, material, thickness, kinematics="small", finite_strain=None,
                 **elastic_kw):
        """finite_strain (default: True for corot) uses the Hencky membrane strain with the
        material stress read as Kirchhoff stress on the reference section, which accounts for
        thickness change; small kinematics always uses linear strain."""
        self.nodes = np.asarray(nodes, float)
        self.quads = np.asarray(quads, int)
        self.kin = kinematics
        self.sec = LayeredS4Mesh(self.nodes, self.quads, material, thickness, **elastic_kw)
        self.sec.finite_strain = (kinematics == "corot") if finite_strain is None else bool(finite_strain)
        nel = len(self.quads)
        R0 = np.empty((nel, 3, 3))
        xl0 = np.empty((nel, 4, 3))
        for e, q in enumerate(self.quads):
            R, Xc, _, _ = element_frame(self.nodes[q])
            R0[e], xl0[e] = R, (self.nodes[q] - Xc) @ R.T
        self.R0np = R0
        self.T0 = np.einsum("ab,eij->eaibj", np.eye(8), R0).reshape(nel, 24, 24)
        self.R0, self.xl0 = torch.tensor(R0), torch.tensor(xl0)
        self.Xe = torch.tensor(self.nodes[self.quads])
        n = len(self.nodes)
        self.u = np.zeros((n, 3))
        self.psi = np.zeros((n, 3))     # small: total rotations; corot: step increment
        self.Qn = np.tile(np.eye(3), (n, 1, 1))
        self.state = self.sec.initial_state()
        self.trial = None
        self.edofs = (6 * self.quads[:, :, None] + np.arange(6)).reshape(nel, 24)
        self.ndof = 6 * n
        self.time = 0.0
        self.dt = 0.0
        self.symmetric_tangent = True   # associative J2 with consistent tangent; corot Hessian symmetric

    def _q(self):
        return np.concatenate([self.u, self.psi], 1)[self.quads].reshape(-1, 24)

    def material_extra(self):
        if getattr(self.sec.mat, "rate_dependent", False):
            return {"dt": self.dt}
        return None

    def force_and_tangent(self):
        q = self._q()
        if self.kin == "small":
            dbar = np.einsum("eij,ej->ei", self.T0, q)
            fb, Kb, self.trial = self.sec.response(dbar, self.state, self.material_extra())
            fe = np.einsum("eji,ej->ei", self.T0, fb)
            Ke = np.swapaxes(self.T0, 1, 2) @ Kb @ self.T0
        else:
            qt, Qn = torch.tensor(q), torch.tensor(self.Qn[self.quads])
            args = (self.Xe, self.xl0, self.R0, Qn, qt)
            dbar = _dbar(*args).numpy()
            J = _jac(*args).numpy()
            fb, Kb, self.trial = self.sec.response(dbar, self.state, self.material_extra())
            fe = np.einsum("eji,ej->ei", J, fb)
            Kg = _geo_hess(torch.tensor(fb), *args).numpy()
            Ke = np.swapaxes(J, 1, 2) @ Kb @ J + Kg
        return self.assemble(fe, Ke)

    def pattern(self):
        """CSR pattern of the global tangent (indptr, indices) and the CSR data slot of every
        element-matrix entry, built once per mesh."""
        if getattr(self, "_pattern", None) is None:
            rows = np.repeat(self.edofs, 24, axis=1).ravel().astype(np.int64)
            cols = np.tile(self.edofs, (1, 24)).ravel()
            key, slot = np.unique(rows * self.ndof + cols, return_inverse=True)
            indptr = np.searchsorted(key, np.arange(self.ndof + 1, dtype=np.int64) * self.ndof).astype(np.int32)
            self._pattern = (indptr, (key % self.ndof).astype(np.int32), slot.ravel())
        return self._pattern

    def csr(self, data):
        indptr, indices, _ = self.pattern()
        K = sp.csr_matrix((data, indices, indptr), shape=(self.ndof, self.ndof), copy=False)
        K.has_sorted_indices = True
        return K

    def assemble(self, fe, Ke):
        """Global force and tangent from element (nel, 24) and (nel, 24, 24) arrays."""
        slot = self.pattern()[2]
        f = np.bincount(self.edofs.ravel(), fe.ravel(), minlength=self.ndof)
        return f, self.csr(np.bincount(slot, Ke.ravel(), minlength=len(self.pattern()[1])))

    def update(self, dq):
        dq = dq.reshape(-1, 6)
        self.u += dq[:, :3]
        self.psi += dq[:, 3:]

    def set_dofs(self, dofs, values):
        dofs = np.asarray(dofs, int)
        n, c = dofs // 6, dofs % 6
        if np.any(c >= 3):
            raise ValueError("only translations can be prescribed")
        self.u[n, c] = values

    def snapshot(self):
        return self.u.copy(), self.psi.copy()

    def restore(self, snap):
        self.u, self.psi = snap[0].copy(), snap[1].copy()

    def commit(self):
        self.state = {k: v for k, v in self.trial.items() if k not in ("sigma", "psi")}
        self.sigma = self.trial["sigma"]
        if self.kin == "corot":
            self.Qn = rodrigues(torch.tensor(self.psi)).numpy() @ self.Qn
            self.psi[:] = 0.0
        self.time += self.dt

    def element_peeq(self, layers=(0, -1)):
        """Max equivalent plastic strain per element over Gauss points at the given layers."""
        return self.state["ebar"][:, :, list(layers)].max(axis=(1, 2))
