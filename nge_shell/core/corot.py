"""Element-independent corotational (EICR) shell kinematics with autodiff forces and tangents.

Per element, the deformational DOFs d_bar (24) are measured in a frame that follows the
element, so rigid motion gives d_bar = 0. The element energy is

    W_e = 1/2 d_bar^T K_bar d_bar        (K_bar: linear S4-like stiffness, initial element frame)

and the internal force and tangent are its first and second derivatives with respect to
the nodal unknowns [u_a, psi_a], where u is the total translation and psi the incremental
rotation vector of the current load step: Q_a = exp(psi_a) Q_a^n. A neural element only has
to replace `energy` with a learned W_e(d_bar).

Conventions:
  frame rows e1, e2, e3; e3 normal to the mean plane, e1 along the mid-side vector
  deformational rotation: R_bar_a = R_n Q_a R_0^T, theta_bar = axial(R_bar - R_bar^T) / 2
  (accurate to O(theta^3); deformational rotations are small even when total rotations are not)
"""
from __future__ import annotations

import numpy as np
import torch
from torch.func import grad, hessian, vmap

from ..elements.s4 import ShellS4, element_frame

torch.set_default_dtype(torch.float64)


def rodrigues(psi):
    """exp of a rotation vector, safe (and twice differentiable) at psi = 0."""
    t2 = (psi * psi).sum(-1, keepdim=True)[..., None]  # (...,1,1)
    small = t2 < 1e-12
    t2s = torch.where(small, torch.ones_like(t2), t2)
    t = torch.sqrt(t2s)
    a = torch.where(small, 1 - t2 / 6 + t2**2 / 120, torch.sin(t) / t)
    b = torch.where(small, 0.5 - t2 / 24 + t2**2 / 720, (1 - torch.cos(t)) / t2s)
    z = torch.zeros_like(psi[..., 0])
    S = torch.stack([torch.stack([z, -psi[..., 2], psi[..., 1]], -1),
                     torch.stack([psi[..., 2], z, -psi[..., 0]], -1),
                     torch.stack([-psi[..., 1], psi[..., 0], z], -1)], -2)
    eye = torch.eye(3, dtype=psi.dtype, device=psi.device).expand(S.shape)
    return eye + a * S + b * (S @ S)


def frame(x):
    """Corotated element frame from current nodal coordinates x (4,3)."""
    c = x.mean(0)
    n = torch.linalg.cross(x[2] - x[0], x[3] - x[1])
    e3 = n / torch.linalg.norm(n)
    a = 0.5 * (x[1] + x[2]) - 0.5 * (x[0] + x[3])
    a = a - (a @ e3) * e3
    e1 = a / torch.linalg.norm(a)
    e2 = torch.linalg.cross(e3, e1)
    return torch.stack([e1, e2, e3]), c


def deformational(X, xl0, R0, Qn, q):
    """d_bar (24,) for one element. q (24,) = [u_a, psi_a] per node, node-major."""
    q = q.reshape(4, 6)
    x = X + q[:, :3]
    Q = rodrigues(q[:, 3:]) @ Qn
    Rn, c = frame(x)
    ubar = (x - c) @ Rn.T - xl0
    Rb = Rn @ Q @ R0.T  # (4,3,3)
    th = 0.5 * torch.stack([Rb[:, 2, 1] - Rb[:, 1, 2],
                            Rb[:, 0, 2] - Rb[:, 2, 0],
                            Rb[:, 1, 0] - Rb[:, 0, 1]], -1)
    return torch.cat([ubar, th], -1).reshape(24)


def energy(Kbar, X, xl0, R0, Qn, q):
    d = deformational(X, xl0, R0, Qn, q)
    return 0.5 * d @ Kbar @ d


_force = vmap(grad(energy, argnums=5))
_tangent = vmap(hessian(energy, argnums=5))
_energy = vmap(energy)


class CorotShellModel:
    """Mesh-level corotational model: state (u, Q^n, psi) and assembled force/tangent."""

    def __init__(self, nodes, quads, element: ShellS4):
        self.nodes = np.asarray(nodes, float)
        self.quads = np.asarray(quads, int)
        self.element = element
        nel = len(self.quads)
        Kbar = np.empty((nel, 24, 24))
        R0 = np.empty((nel, 3, 3))
        xl0 = np.empty((nel, 4, 3))
        for e, q in enumerate(self.quads):
            Xe = self.nodes[q]
            R, Xc, _, _ = element_frame(Xe)
            T0 = np.kron(np.eye(8), R)
            Kbar[e] = T0 @ element.stiffness(Xe) @ T0.T
            R0[e] = R
            xl0[e] = (Xe - Xc) @ R.T
        self.Kbar = torch.tensor(Kbar)
        self.R0 = torch.tensor(R0)
        self.xl0 = torch.tensor(xl0)
        self.Xe = torch.tensor(self.nodes[self.quads])
        n = len(self.nodes)
        self.u = np.zeros((n, 3))
        self.psi = np.zeros((n, 3))
        self.Qn = np.tile(np.eye(3), (n, 1, 1))
        self.edofs = (6 * self.quads[:, :, None] + np.arange(6)).reshape(nel, 24)
        self.ndof = 6 * n

    def _q(self):
        q = np.concatenate([self.u, self.psi], 1)[self.quads].reshape(-1, 24)
        return torch.tensor(q), torch.tensor(self.Qn[self.quads])

    def force_and_tangent(self):
        import scipy.sparse as sp
        q, Qn = self._q()
        args = (self.Kbar, self.Xe, self.xl0, self.R0, Qn, q)
        fe = _force(*args).numpy()
        Ke = _tangent(*args).numpy()
        f = np.zeros(self.ndof)
        np.add.at(f, self.edofs.ravel(), fe.ravel())
        rows = np.repeat(self.edofs, 24, axis=1).ravel()
        cols = np.tile(self.edofs, (1, 24)).ravel()
        K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(self.ndof, self.ndof))
        return f, K

    def total_energy(self):
        q, Qn = self._q()
        return float(_energy(self.Kbar, self.Xe, self.xl0, self.R0, Qn, q).sum())

    def update(self, dq):
        dq = dq.reshape(-1, 6)
        self.u += dq[:, :3]
        self.psi += dq[:, 3:]

    def commit(self):
        """End of a converged step: fold psi into the nodal rotations."""
        self.Qn = rodrigues(torch.tensor(self.psi)).numpy() @ self.Qn
        self.psi[:] = 0.0

    def deformational(self):
        q, Qn = self._q()
        return vmap(deformational)(self.Xe, self.xl0, self.R0, Qn, q).numpy()
