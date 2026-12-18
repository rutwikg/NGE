"""2D Hencky (logarithmic) membrane strain from the in-plane displacement gradient, with
first and second derivatives by autodiff.

log C for a 2x2 SPD matrix, written without eigenvectors so it stays smooth when the
eigenvalues coincide (the undeformed state):
    log C = a I + b C,   m = tr C / 2,   q = 1 - det C / m^2,
    b = phi(q) / m,      phi(q) = atanh(sqrt q) / sqrt q = 1 + q/3 + q^2/5 + ...,
    a = ln(det C) / 2 - b m.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.func import hessian, jacfwd, vmap

torch.set_default_dtype(torch.float64)


def _phi(q):
    small = q < 1e-4
    qs = torch.where(small, torch.full_like(q, 0.5), q)
    s = torch.sqrt(qs)
    series = 1 + q / 3 + q**2 / 5 + q**3 / 7
    return torch.where(small, series, torch.atanh(s) / s)


def hencky_voigt(G):
    """G = [H11, H12, H21, H22] with H = du/dX. Returns [E11, E22, 2 E12], E = log(C)/2."""
    F = torch.eye(2, dtype=G.dtype) + G.reshape(2, 2)
    C = F.T @ F
    m = 0.5 * (C[0, 0] + C[1, 1])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    q = torch.clamp(1 - det / m**2, min=0.0)
    b = _phi(q) / m
    a = 0.5 * torch.log(det) - b * m
    L = a * torch.eye(2, dtype=G.dtype) + b * C
    return 0.5 * torch.stack([L[0, 0], L[1, 1], 2 * L[0, 1]])


_val = vmap(hencky_voigt)
_jac = vmap(jacfwd(hencky_voigt))
_hes = vmap(hessian(hencky_voigt))


def hencky_with_derivatives(G):
    """G (n, 4) numpy -> e (n,3), de/dG (n,3,4), d2e/dG2 (n,3,4,4)."""
    Gt = torch.tensor(G)
    return _val(Gt).numpy(), _jac(Gt).numpy(), _hes(Gt).numpy()
