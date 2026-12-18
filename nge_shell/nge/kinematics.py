"""Generalised strains of the S4-like element as a linear map of the local DOFs, in torch.

x = S d,  S (B, 36, 24), for a flat element with local node coordinates xl (B, 4, 2):
  rows  0-11  membrane strain [exx, eyy, gxy] at the 4 Gauss points (compatible part)
  rows 12-23  curvature * t/2  [kx, ky, kxy] at the 4 Gauss points
  rows 24-31  MITC4 transverse shear [gxz, gyz] at the 4 Gauss points
  rows 32-35  drilling mismatch  tz_a - (dv/dx - du/dy)/2 at the 4 nodes
All rows vanish for rigid-body motion, so an energy of x is rigid-motion invariant.
Same conventions as elements/s4.py (bending kx = d(ty)/dx, ky = -d(tx)/dy, ...).
"""
from __future__ import annotations

import math

import torch

_g = 1.0 / math.sqrt(3.0)
GP = torch.tensor([(-_g, -_g), (_g, -_g), (_g, _g), (-_g, _g)], dtype=torch.float64)
NODE = torch.tensor([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)], dtype=torch.float64)


def _shape(xi, eta):
    """xi, eta (P,) -> N (P,4), dN (P,2,4)."""
    N = 0.25 * (1 + NODE[:, 0] * xi[:, None]) * (1 + NODE[:, 1] * eta[:, None])
    dxi = 0.25 * NODE[:, 0] * (1 + NODE[:, 1] * eta[:, None])
    deta = 0.25 * NODE[:, 1] * (1 + NODE[:, 0] * xi[:, None])
    return N, torch.stack([dxi, deta], 1)


def strain_operator(xl, t):
    """xl (B,4,2) local coordinates, t (B,). Returns S (B,36,24) and Gauss weights detJ (B,4)."""
    B, dev, dt = xl.shape[0], xl.device, xl.dtype
    S = xl.new_zeros(B, 36, 4, 6)
    N, dN = (a.to(dev, dt) for a in _shape(GP[:, 0], GP[:, 1]))
    J = torch.einsum("gkn,bnj->bgkj", dN, xl)                 # (B,4,2,2)
    detJ = torch.linalg.det(J)
    dNx = torch.linalg.solve(J, dN.expand(B, -1, -1, -1))     # (B,4,2,4)
    for g in range(4):
        r = 3 * g
        S[:, r + 0, :, 0] = dNx[:, g, 0]
        S[:, r + 1, :, 1] = dNx[:, g, 1]
        S[:, r + 2, :, 0] = dNx[:, g, 1]
        S[:, r + 2, :, 1] = dNx[:, g, 0]
        r = 12 + 3 * g
        h = (t / 2)[:, None]
        S[:, r + 0, :, 4] = h * dNx[:, g, 0]
        S[:, r + 1, :, 3] = -h * dNx[:, g, 1]
        S[:, r + 2, :, 4] = h * dNx[:, g, 1]
        S[:, r + 2, :, 3] = -h * dNx[:, g, 0]
    # MITC4: covariant shear tied at edge midpoints A(0,-1), C(0,1) [xi], B(1,0), D(-1,0) [eta]
    def cov(xi, eta, which):
        Nt, dNt = (a.to(dev, dt) for a in _shape(torch.tensor([xi], dtype=torch.float64), torch.tensor([eta], dtype=torch.float64)))
        Jt = torch.einsum("kn,bnj->bkj", dNt[0], xl)          # (B,2,2)
        gvec = Jt[:, which]                                    # (B,2)
        row = xl.new_zeros(B, 4, 6)
        row[:, :, 2] = dNt[0, which]
        row[:, :, 3] = -Nt[0] * gvec[:, 1:2]
        row[:, :, 4] = Nt[0] * gvec[:, 0:1]
        return row
    gA, gC = cov(0.0, -1.0, 0), cov(0.0, 1.0, 0)
    gB, gD = cov(1.0, 0.0, 1), cov(-1.0, 0.0, 1)
    for g in range(4):
        xi, eta = GP[g]
        cxi = 0.5 * (1 - eta) * gA + 0.5 * (1 + eta) * gC
        ceta = 0.5 * (1 - xi) * gD + 0.5 * (1 + xi) * gB
        cart = torch.linalg.solve(J[:, g], torch.stack([cxi, ceta], 1).reshape(B, 2, 24))
        S[:, 24 + 2 * g:26 + 2 * g] = cart.reshape(B, 2, 4, 6)
    # drilling at the nodes
    Nn, dNn = (a.to(dev, dt) for a in _shape(NODE[:, 0], NODE[:, 1]))
    Jn = torch.einsum("akn,bnj->bakj", dNn, xl)
    dNxn = torch.linalg.solve(Jn, dNn.expand(B, -1, -1, -1))  # (B,4,2,4)
    for a in range(4):
        S[:, 32 + a, :, 1] = -0.5 * dNxn[:, a, 0]
        S[:, 32 + a, :, 0] = 0.5 * dNxn[:, a, 1]
        S[:, 32 + a, a, 5] += 1.0
    return S.reshape(B, 36, 24), detJ


def incompatible_operator(xl):
    """Membrane strain of the 4 incompatible modes (QM6 with the J0 correction, as in
    elements/s4_layered.py) at the Gauss points: Ba (B, 4, 3, 4), alpha = [u1, u2, v1, v2]."""
    B = xl.shape[0]
    _, dN = (a.to(xl.device, xl.dtype) for a in _shape(GP[:, 0], GP[:, 1]))
    detJ = torch.linalg.det(torch.einsum("gkn,bnj->bgkj", dN, xl))
    _, dN0 = (a.to(xl.device, xl.dtype) for a in _shape(torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)))
    J0 = torch.einsum("kn,bnj->bkj", dN0[0], xl)
    d0 = torch.linalg.det(J0)
    gp = GP.to(xl.device, xl.dtype)
    Ba = xl.new_zeros(B, 4, 3, 4)
    for g in range(4):
        P = torch.diag(-2 * gp[g]).expand(B, 2, 2)
        dPx = (d0 / detJ[:, g])[:, None, None] * torch.linalg.solve(J0, P)
        Ba[:, g, 0, 0:2] = dPx[:, 0]
        Ba[:, g, 1, 2:4] = dPx[:, 1]
        Ba[:, g, 2, 0:2] = dPx[:, 1]
        Ba[:, g, 2, 2:4] = dPx[:, 0]
    return Ba


def shear_drill_weights(xl, t, E, nu, kappa=5.0 / 6.0, slenderness=0.25e-4, drill_factor=1.0 / 6.0):
    """Classical elastic transverse shear and drilling of ShellS4: W_sd = 1/2 sum_r k_r x_r^2
    over rows 24-35 of S. Returns k (B, 12). Same scalings as elements/s4.py."""
    G = E / (2 * (1 + nu))
    _, dN = (a.to(xl.device, xl.dtype) for a in _shape(GP[:, 0], GP[:, 1]))
    detJ = torch.linalg.det(torch.einsum("gkn,bnj->bgkj", dN, xl))
    _, dNn = (a.to(xl.device, xl.dtype) for a in _shape(NODE[:, 0], NODE[:, 1]))
    detJn = torch.linalg.det(torch.einsum("akn,bnj->bakj", dNn, xl))
    A = detJ.sum(1)
    ks = kappa * G * t / (1.0 + slenderness * A / t**2)
    alpha = drill_factor * G * t * t**2 / (t**2 + 0.1 * A)
    return torch.cat([(ks[:, None] * detJ).repeat_interleave(2, 1), alpha[:, None] * detJn], 1)
