"""Neural shell element for large deformation (corotational, Hencky membrane strain).

Global rigid motion is removed classically by the corotational map (core/corot.py); the element
sees the deformational DOFs d_bar in its own frame, exactly as the classical layered element
with NLGEOM. Per Gauss point g and Simpson layer l (z = s_l t/2) the strain / eps_ref is

  e_gl = (E_H(G_g) + s_l b_g - eps_p,gl) / eps_ref
  G_g  = Lc_g d + La_g alpha_hat     displacement gradient [H11, H12, H21, H22], compatible part
                                     plus the 4 incompatible modes (alpha_hat = alpha / L)
  E_H  = Hencky membrane strain [E11, E22, 2 E12] (as core/strain.py), b_g = curvature * t/2

and the element energy is

  W_e = sigma_ref eps_ref t A sum_g w_g sum_l c_l/12 (1/2 e.D0.e - g(f_gl)) + k0 + W_sd

with f_gl the trial Mises overstress of the layer and g learned, as in the small-deformation
element (model.py): "overstress" g = 1/2 k1 f^2 + 1/3 k3 f^3, "infconv" (model.py, convex for any learned
hardening), or "bounded" (bounded_g), whose
curvature bound keeps the energy convex in the layer strains, which the alpha sub-problem needs. The first term is the exact classical
elastic energy with the full layered state, so every elastic step is exact; W_sd is the
classical transverse shear and drilling. Unlike the small element the incompatible modes cannot
be condensed linearly (E_H is nonlinear), so alpha_hat is an internal variable: forces are
dW/dd at dW/dalpha = 0, solved by a few Newton iterations per element, and the tangent is
condensed (hybrid_large.py). Training uses the classical converged alpha of each sample and
asks for dW/dalpha = 0 as an extra force label.

Flat elements only (no warping correction), as all training and test meshes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .kinematics import GP, _shape, incompatible_operator, shear_drill_weights, strain_operator
from torch.func import hessian, jacfwd, vmap

from .model import _C, _S, N_MB, OVERSTRESS_KINDS, NeuralShellElement, _d0, infconv_point, infconv_return, infconv_tangent

ARCHS_LARGE = {"overstress": "overstress_large_v1", "bounded": "overstress_bounded_large_v1",
               "infconv": "infconv_large_v1"}
ARCH_RATE_LARGE = "overstress_bounded_rate_large_v1"   # bounded, time increment as an input
ARCHS_RATE_LARGE = {"bounded": ARCH_RATE_LARGE, "infconv": "infconv_rate_large_v1"}
ARCH_LARGE = ARCHS_LARGE["bounded"]


def hencky(G):
    """G (..., 4) = [H11, H12, H21, H22] -> [E11, E22, 2 E12], E = log(C)/2, C = F^T F.
    Written in terms of C - I so small strains keep their precision in float32:
    log C = 1/2 ln det C I + b (C - m I), m = tr C / 2, b = phi(q) / m,
    q = 1 - det C / m^2 = ((C11 - C22)^2 / 4 + C12^2) / m^2, phi(q) = atanh(sqrt q) / sqrt q."""
    h11, h12, h21, h22 = G.unbind(-1)
    c11 = 2 * h11 + h11**2 + h21**2
    c22 = 2 * h22 + h12**2 + h22**2
    c12 = h12 + h21 + h11 * h12 + h21 * h22
    m = 1 + 0.5 * (c11 + c22)
    half = 0.5 * (c11 - c22)
    ldet = torch.log1p(c11 + c22 + c11 * c22 - c12**2)
    q = (half**2 + c12**2) / m**2
    small = q < 1e-3
    qs = torch.where(small, torch.full_like(q, 0.5), q)
    s = torch.sqrt(qs)
    phi = torch.where(small, 1 + q / 3 + q**2 / 5 + q**3 / 7, torch.atanh(s) / s)
    b = phi / m
    return 0.5 * torch.stack([0.5 * ldet + b * half, 0.5 * ldet - b * half, 2 * b * c12], -1)


_dE = vmap(jacfwd(lambda G: hencky(G[None])[0]))                     # (n,4) -> (n,3,4)
_NdE2 = vmap(hessian(lambda G, N: (N * hencky(G[None])[0]).sum()))   # (n,4), (n,3) -> (n,4,4)


def gradient_operators(xl):
    """Lc (B,4,4,24): compatible displacement gradient at the Gauss points from local DOFs;
    La (B,4,4,4): incompatible part from alpha = [u1, u2, v1, v2] (as LayeredS4Mesh.Lg)."""
    B = xl.shape[0]
    _, dN = (a.to(xl.device, xl.dtype) for a in _shape(GP[:, 0], GP[:, 1]))
    J = torch.einsum("gkn,bnj->bgkj", dN, xl)
    dNx = torch.linalg.solve(J, dN.expand(B, -1, -1, -1))      # (B,4,2,4)
    Lc = xl.new_zeros(B, 4, 4, 4, 6)
    Lc[:, :, 0, :, 0] = dNx[:, :, 0]
    Lc[:, :, 1, :, 0] = dNx[:, :, 1]
    Lc[:, :, 2, :, 1] = dNx[:, :, 0]
    Lc[:, :, 3, :, 1] = dNx[:, :, 1]
    Ba = incompatible_operator(xl)
    La = xl.new_zeros(B, 4, 4, 4)
    La[:, :, 0, 0:2] = Ba[:, :, 0, 0:2]
    La[:, :, 1, 0:2] = Ba[:, :, 2, 0:2]
    La[:, :, 2, 2:4] = Ba[:, :, 2, 2:4]
    La[:, :, 3, 2:4] = Ba[:, :, 1, 2:4]
    return Lc.reshape(B, 4, 4, 24), La


class NeuralShellElementLarge(NeuralShellElement):
    HAT_KEYS = None

    def __init__(self, correction="bounded", **kw):
        if correction not in OVERSTRESS_KINDS:
            raise ValueError(f"large-deformation element: correction {correction!r}")
        super().__init__(correction=correction, **kw)

    def prepare(self, xl, t, state, dt=None):
        """Everything independent of (d, alpha): embeddings, operators, state terms."""
        S, detJ = strain_operator(xl, t)
        red = self.reduced_state(state)
        nodes, E = self.features(xl, t, red, detJ)
        h = self.node_in(nodes)
        for layer in self.layers:
            h = layer(h, E)
        A = detJ.sum(1)
        L = self.size(xl)
        Lc, La = gradient_operators(xl)
        B = xl.shape[0]
        s4 = state.reshape(B, 4, 5, 4)
        eb = s4[..., 3]
        A0, B0, n = self.hardening
        sl = _S.to(state)
        inp = torch.cat([h[:, :, None].expand(-1, -1, 5, -1), sl.expand(B, 4, 5)[..., None],
                         (eb / 0.05)[..., None]], -1)
        inp = self.with_dt(inp, dt)
        return {"S": S, "A": A, "w": detJ / A[:, None], "L": L, "Lc": Lc, "La": La * L[:, None, None, None],
                "ep": s4[..., :3], "sy": (A0 + B0 * eb.clamp_min(0) ** n) / self.sigma_ref,
                **self.g_coefficients(inp), "k0": self.const(h.mean(1))[..., 0], "k_sd": shear_drill_weights(xl, t, self.E, self.nu)}

    def layer_strain(self, d, a, P):
        """d (B,24), a = alpha_hat (B,4) -> e (B,4,5,3), strain / eps_ref per Gauss point and layer."""
        G = (P["Lc"] @ d[:, None, :, None])[..., 0] + (P["La"] @ a[:, None, :, None])[..., 0]
        em = hencky(G)                                                   # (B,4,3)
        b = (P["S"][:, 12:24] @ d[..., None])[..., 0].reshape(-1, 4, 1, 3)
        return (em[:, :, None] + _S.to(d)[:, None] * b - P["ep"]) / self.eps_ref

    def energy_da(self, d, a, P, t):
        nu = self.nu
        D0 = d.new_tensor([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
        e = self.layer_strain(d, a, P)
        sg = e @ D0.T
        el = 0.5 * (sg * e).sum(-1)                                      # (B,4,5)
        if self.correction_kind == "infconv":
            # as model.py: g = 1/2 e.D0.e - W_ic(e), the plane-stress return with learned hardening;
            # the autograd Hessian (hybrid_large) is exact at the converged root since dW/d(dg) = 0
            # (hybrid_large passes the root in P: under vmap(hessian) no_grad does not stop the
            # forward-mode tangents, which would otherwise run through all return iterations)
            dg, on = (P["dg"], P["on"]) if "dg" in P else infconv_return(e, P["sy"], P, nu)
            W = infconv_point(e, P["sy"], P, nu, dg, on)[2]
            g = torch.where(on, el - W, torch.zeros_like(W))
        else:
            qm = sg[..., 0]**2 + sg[..., 1]**2 - sg[..., 0] * sg[..., 1] + 3 * sg[..., 2]**2
            f = F.relu(torch.sqrt(qm + 1e-12) - P["sy"])
            g = self.g(f, P)
        wl = _C.to(d) / 12
        hat = (P["w"] * ((el - g) * wl).sum(-1)).sum(-1) + P["k0"]
        x = (P["S"][:, N_MB:] @ d[..., None])[..., 0]
        W_sd = 0.5 * (P["k_sd"] * x**2).sum(-1)
        return self.sigma_ref * self.eps_ref * t * P["A"] * hat + W_sd

    @torch.no_grad()
    def grad_hessian_da(self, d, a, P, t):
        """infconv: closed-form gradient (B,28) and Hessian (B,28,28) of energy_da in z = [d, alpha_hat],
        as the classical layered section with finite strain. Per Gauss point g, with Gz = [Lc_g, La_g]
        (G = Gz z), the Hencky strain E(G) and its derivative dE, Ez = dE Gz, Bz the curvature rows
        ([S_b,g, 0], times t/2) and per layer the stress sigma and consistent tangent D_alg
        (infconv_tangent), weights c_gl = sigma_ref t A w_g C_l / 12:
            grad = sum_g Ez^T N_g + Bz^T M_g,    N_g = sum_l c_gl sigma_gl, M_g = sum_l c_gl s_l sigma_gl
            Hess = sum_g [Ez; Bz]^T [[A, B], [B, D]]_g [Ez; Bz] / eps_ref + Gz^T (N_g . d2E) Gz
        with A, B, D the layer sums of c D_alg times 1, s_l, s_l^2; plus the classical shear and drilling."""
        Bn = d.shape[0]
        sl = _S.to(d)
        G = (P["Lc"] @ d[:, None, :, None])[..., 0] + (P["La"] @ a[:, None, :, None])[..., 0]   # (B,4,4)
        em = hencky(G)
        b = (P["S"][:, 12:24] @ d[..., None])[..., 0].reshape(Bn, 4, 1, 3)
        e = (em[:, :, None] + sl[:, None] * b - P["ep"]) / self.eps_ref                        # (B,4,5,3)
        sig, Dt = infconv_tangent(e, P["sy"], P, self.nu)
        c = (self.sigma_ref * t * P["A"])[:, None, None] * P["w"][..., None] * _C.to(d) / 12      # (B,4,5)
        N, M = (c[..., None] * sig).sum(2), (c[..., None] * sl[:, None] * sig).sum(2)          # (B,4,3)
        cD = c[..., None, None] * Dt / self.eps_ref
        A_, B_, D_ = cD.sum(2), (sl[:, None, None] * cD).sum(2), (sl[:, None, None]**2 * cD).sum(2)
        Gz = torch.cat([P["Lc"], P["La"]], -1)                                                 # (B,4,4,28)
        Ez = _dE(G.reshape(-1, 4)).reshape(Bn, 4, 3, 4) @ Gz                                    # (B,4,3,28)
        Bz = torch.cat([P["S"][:, 12:24].reshape(Bn, 4, 3, 24), d.new_zeros(Bn, 4, 3, 4)], -1)
        g = (Ez.transpose(-1, -2) @ N[..., None] + Bz.transpose(-1, -2) @ M[..., None])[..., 0].sum(1)
        Hg = _NdE2(G.reshape(-1, 4), N.reshape(-1, 3)).reshape(Bn, 4, 4, 4)
        EzT, BzT = Ez.transpose(-1, -2), Bz.transpose(-1, -2)
        H = (EzT @ A_ @ Ez + EzT @ B_ @ Bz + BzT @ B_ @ Ez + BzT @ D_ @ Bz
             + Gz.transpose(-1, -2) @ Hg @ Gz).sum(1)
        Ssd = P["S"][:, N_MB:]
        Ksd = Ssd.transpose(1, 2) @ (P["k_sd"][..., None] * Ssd)
        g[:, :24] += (Ksd @ d[..., None])[..., 0]
        H[:, :24, :24] += Ksd
        return g, H

    @torch.no_grad()
    def infconv_root(self, d, a, P):
        """dg, on of the infconv return at (d, alpha_hat), for P["dg"], P["on"] in energy_da."""
        return infconv_return(self.layer_strain(d, a, P), P["sy"], P, self.nu)

    def force_da(self, d, a, xl, t, state, create_graph=False, dt=None):
        """Training: W, dW/dd and dW/dalpha_hat at the given alpha_hat."""
        d = d.requires_grad_(True) if not d.requires_grad else d
        a = a.requires_grad_(True) if not a.requires_grad else a
        W = self.energy_da(d, a, self.prepare(xl, t, state, dt), t)
        fd, fa = torch.autograd.grad(W.sum(), (d, a), create_graph=create_graph)
        return W, fd, fa
