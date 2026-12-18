"""Neural shell element: graph encoder over the element's 4 nodes + input-convex energies.

  x = S(xl, t) d / eps_ref        generalised strains (36), see kinematics.py
  x_p                             generalised plastic strains of the frozen state
  W_hat = eps_ref * (1/2 y.C_el.y - R(y)),          y = (x - x_p)[membrane, bending]
  R     = sum_a w_a Phi(y_a; h_a) + Psi(y; c)
  W_e   = sigma_ref * t * A_e * W_hat + W_sd,    f = dW_e/dd,    K = d2W_e/dd2

Elastic prior: 1/2 y.C_el.y is the exact classical elastic energy of the element about the
frozen plastic strain (membrane with the incompatible modes condensed, bending, both from the
reduced state, whose two through-thickness moments are all an elastic energy's gradient
needs). Elastic steps, including unloading from a plastic state, are exact by construction,
and the network learns only R, the softening by plastic flow. For J2, psi = W_el - R with R
convex (for perfect plasticity R = 1/2 dist_C^2 to the elastic domain), so R is a PICNN;
total convexity needs Hess R <= C_el, which is not enforced but checked (see hybrid.py).

The network learns only membrane and bending, which carry the plasticity. Transverse shear
and drilling are elastic in the classical element (and in Abaqus S4), so W_sd = 1/2 sum k x^2
on rows 24-35 is the exact classical term (kinematics.shear_drill_weights). Learning them
failed: the drilling penalty spans orders of magnitude with t^2/A and its moments are tiny.

Node a pairs with Gauss point a: y_a holds its membrane strain and curvature * t/2 (6), w_a is
its Gauss weight / area, and h_a is the node's embedding after message passing. Psi is a
global convex term on the 24 membrane and bending strains, conditioned on the pooled
embedding c (coupling through the condensed incompatible modes).
Phi and Psi are partially input-convex networks plus convex quadratics, so W_hat is convex
in d for every conditioning and K is positive semi-definite. d never enters the encoder.

Reduced state per node (8): generalised plastic membrane strain (3), plastic curvature * t/2
(3), mean and max of ebar through the thickness. From the 5 Simpson layers
(z_l = t/2 s_l, weights t/12 c_l):
  membrane      eps_p_m = sum_l c_l eps_p_l / 12
  curvature*t/2 kap_p   = sum_l c_l s_l eps_p_l / 4        (both independent of t)

Node features (14): position / L (2), t / L, 4 w_a, corner angle (cos, sin), reduced state (8).
Edge features: geometric g_ij (5) = [x_j - x_i (2), length, t / length, length / opposite edge],
state difference dm_ij = m_j - m_i (8), descriptor product d_i * d_j (3), d_i = [cos, sin, 4 w_i].

Encoders (all over the 12 directed edges of the complete 4-node graph):
  mpnn   edge MLP on [h_i, h_j, e_ij], sum aggregation, node MLP update
  gatv2  multi-head attention a^T LeakyReLU(W_s h_i + W_t h_j), message W_v h_j (Brody et al.)
  femat  as gatv2, with the attention score also given W_x g_ij + W_m dm_ij + W_d (d_i * d_j)
         (FEM-aware attention of the DI-GNN, PAMM 2026, eq. 6)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kinematics import incompatible_operator, shear_drill_weights, strain_operator

# edges grouped by destination: for node i, sources j != i (3 each), so attention is a softmax
# over a reshaped (4, 3) block
_EDGES = torch.tensor([(j, i) for i in range(4) for j in range(4) if j != i]).T  # (2, 12): src, dst
# energy form, stored in checkpoints: older ones (no elastic prior) have the same parameter
# shapes and would load silently into this model with a different meaning
ARCHS = {"affine": "elastic_prior_v1", "softplus2": "elastic_prior_v1", "overstress": "overstress_v1",
         "bounded": "overstress_bounded_v1", "infconv": "infconv_v1"}
ARCH_RATE = "overstress_bounded_rate_v1"   # bounded, with the time increment as an input
# rate-dependent energy forms by correction (time increment as an input of the coefficient net)
ARCHS_RATE = {"bounded": ARCH_RATE, "infconv": "infconv_rate_v1"}
DT_REF = 1e-3


def dt_feature(dt):
    """Time-increment input of the coefficient net, ~[-1, 1.5] for dt in [1e-5, 1] s."""
    return torch.log10(dt / DT_REF) / 2
OVERSTRESS_KINDS = ("overstress", "bounded", "infconv")
# diagnostic only: scales the curvature bound of bounded_g (1 = the convexity bound the models
# were trained with; > 1 gives up the convexity guarantee)
KAPPA_SCALE = 1.0


def bounded_g(f, P, nu):
    """Plastic correction g(f) of one layer with curvature bounded so the layer energy
    1/2 e.D0.e - g(f), f = (q(D0 e) - sigma_y)_+, q the Mises norm, stays convex in e.

    With n = dq/dsigma and w = D0 v, the Hessian along v is
        v.D0.v - (g'/q) (w.P.w - (n.w)^2) - g'' (n.w)^2,
    and (n.w)^2 <= w.P.w (n.P^-1.n = 1), g' <= f sup g'' <= q sup g''. So 0 <= g'' <= kappa
    with kappa = 1/lambda_max(P D0) = (1 + nu)/1.5 is sufficient. Here
        g'' = kappa (b - (b - a) exp(-f/f0)),  a, b in (0, 1), f0 > 0,
    i.e. curvature a at first yield (the 1D exact value is E/(E+H) relative to the elastic
    curvature) moving to b at large overstress, integrated with g(0) = g'(0) = 0."""
    kappa = KAPPA_SCALE * (1 + nu) / 1.5
    a, b, f0 = P["ka"], P["kb"], P["kf"]
    x = f / f0
    return kappa * (0.5 * b * f**2 - (b - a) * f0 * (f + f0 * torch.expm1(-x)))
# plane-stress Mises matrix (Voigt, engineering shear): q^2 = sigma.PM.sigma
_PM = ((1.0, -0.5, 0.0), (-0.5, 1.0, 0.0), (0.0, 0.0, 3.0))


def _d0(t, nu):
    return t.new_tensor([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)


def hardening_phi(k, P):
    """Learned in-step hardening of the infconv correction: phi''(k) = b + (a - b) exp(-k/k0),
    a, b, k0 > 0, so phi is convex with phi(0) = phi'(0) = 0. Returns phi, phi', phi''."""
    a, b, k0 = P["ha"], P["hb"], P["hk"]
    ex = torch.exp(-k / k0)
    return (0.5 * b * k**2 + (a - b) * k0 * (k + k0 * torch.expm1(-k / k0)),
            b * k + (a - b) * k0 * (1 - ex), b + (a - b) * ex)


def _rotated(e, nu):
    """Trial stress D0 e in the basis that diagonalises D0 PM: ((s11 + s22), (s22 - s11))/sqrt2, s12,
    with q^2 = sum c x^2 and the eigenvalues lam of D0 PM (Simo & Taylor 1986)."""
    sg = e @ _d0(e, nu).T
    x = torch.stack([(sg[..., 0] + sg[..., 1]) / 2**0.5, (sg[..., 1] - sg[..., 0]) / 2**0.5, sg[..., 2]], -1)
    return x, e.new_tensor([0.5, 1.5, 3.0]), e.new_tensor([0.5 / (1 - nu), 1.5 / (1 + nu), 1.5 / (1 + nu)])


def infconv_return(e, sy, P, nu, iters=12):
    """Per point the minimiser of  1/2 (e - p).D0.(e - p) + sy |p| + phi(|p|),  |p| the norm dual
    to the Mises norm (sqrt(p.PM^-1.p)), so sy |p| is the support function of the elastic set
    q(sigma) <= sy. Optimality gives the plane-stress return map: p = dg PM sigma and
    sigma = (I + dg D0 PM)^-1 D0 e, diagonal in the basis of _rotated. The scalar dg >= 0 solves
        F(dg) = q(dg) - sy - phi'(dg q(dg)) = 0,
    F decreasing, so the root is unique and below the root of q(dg) = sy; safeguarded Newton on the
    equivalent 1 - (sy + phi')/q
    (bisection on the bracket whenever a step leaves it). Returns dg (no gradient) and the mask
    of plastic points."""
    with torch.no_grad():
        x, c, lam = _rotated(e, nu)
        cx2 = c * x**2
        q0 = torch.sqrt(cx2.sum(-1) + 1e-30)
        on = q0 > sy
        # q(dg) <= q0 / (1 + lam_min dg), so q reaches sy no later than (q0 / sy - 1) / lam_min
        lo = torch.zeros_like(q0)
        hi = torch.where(on, (q0 / sy - 1).clamp_min(0) / lam.min(), lo)
        dg = torch.zeros_like(q0)
        for _ in range(iters):
            r = 1 + lam * dg[..., None]
            q = torch.sqrt((cx2 / r**2).sum(-1) + 1e-30)
            dq = -(cx2 * lam / r**3).sum(-1) / q
            # residual 1 - (sy + phi')/q: nearly linear in dg (1/q is linear in dg when the
            # eigenvalues are equal), so Newton converges in a few steps even from far away;
            # q - sy - phi' is hyperbolic there and Newton from dg = 0 crawls
            _, p1, p2 = hardening_phi(dg * q, P)
            F = 1 - (sy + p1) / q
            dF = ((sy + p1) * dq - p2 * (q + dg * dq) * q) / q**2
            lo = torch.where(F > 0, dg, lo)
            hi = torch.where(F > 0, hi, dg)
            nxt = dg - F / dF
            bad = (nxt < lo) | (nxt > hi) | ~torch.isfinite(nxt)       # a converged point sits on a bracket end
            dg = torch.where(on, torch.where(bad, 0.5 * (lo + hi), nxt), dg)
    return dg, on


def infconv_point(e, sy, P, nu, dg, on):
    """sigma, |p| and W = 1/2 sigma.D0^-1.sigma + sy |p| + phi(|p|) at the root dg. One Newton
    step is taken with the gradient on (dg itself detached), so first derivatives through dg, in
    e and in the network's coefficients, are those of the exact root (implicit function theorem;
    W is stationary in p, so they also give the exact force and its parameter gradient)."""
    x, c, lam = _rotated(e, nu)
    def q_of(g):
        r = 1 + lam * g[..., None]
        return torch.sqrt((c * x**2 / r**2).sum(-1) + 1e-30), r
    q, r = q_of(dg)
    with torch.no_grad():
        qd = q.detach()
        dq = -(c * x.detach()**2 * lam / r**3).sum(-1) / qd
        dF = dq - hardening_phi(dg * qd, P)[2] * (qd + dg * dq)
        dF = torch.where(on, dF, torch.ones_like(dF))
    F = q - sy - hardening_phi(dg * q, P)[1]
    g1 = torch.where(on, dg - F / dF, torch.zeros_like(dg))
    q, r = q_of(g1)
    z = x / r
    s = torch.stack([(z[..., 0] - z[..., 1]) / 2**0.5, (z[..., 0] + z[..., 1]) / 2**0.5, z[..., 2]], -1)
    k = g1 * q
    W = 0.5 * ((s @ torch.linalg.inv(_d0(e, nu))) * s).sum(-1) + sy * k + hardening_phi(k, P)[0]
    return s, k, W


def infconv_tangent(e, sy, P, nu):
    """Stress (..., 3) and consistent tangent (..., 3, 3) of the infconv point energy at e:
    sigma = dW/de and D_alg = d2W/de2 (sigma = D0 e, D_alg = D0 on elastic points), with
        D_alg = X - a X n n^T X / (a n.X.n + h),   a = 1 - h dg,
    X = (D0^-1 + dg PM)^-1, n = PM sigma / q, h = phi''(|p|) (implicit differentiation of
    sigma = X e and q(sigma) = sy + phi'(dg q))."""
    D0, Pm = _d0(e, nu), e.new_tensor(_PM)
    dg, on = infconv_return(e, sy, P, nu)
    s, k, _ = infconv_point(e, sy, P, nu, dg, on)
    s = torch.where(on[..., None], s, e @ D0)
    X = torch.linalg.inv(torch.linalg.inv(D0) + dg[..., None, None] * Pm)
    q = torch.sqrt(((s @ Pm) * s).sum(-1) + 1e-30)
    Xn = (X @ ((s @ Pm) / q[..., None])[..., None])[..., 0]
    h = hardening_phi(k, P)[2]
    a = 1 - h * dg
    nXn = ((s @ Pm) / q[..., None] * Xn).sum(-1)
    D_alg = X - (a / (a * nXn + h))[..., None, None] * Xn[..., :, None] * Xn[..., None, :]
    return s, torch.where(on[..., None, None], D_alg, D0)


N_STRAIN = 36
N_MB = 24          # membrane + bending rows, the learned part
N_RED = 8
_C = torch.tensor([1.0, 4.0, 2.0, 4.0, 1.0], dtype=torch.float64)
_S = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
# per node: membrane rows 3a..3a+2, bending rows 12+3a..
NODE_ROWS = torch.tensor([[3 * a, 3 * a + 1, 3 * a + 2, 12 + 3 * a, 13 + 3 * a, 14 + 3 * a]
                          for a in range(4)])


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class PICNN(nn.Module):
    """Convex in y for any conditioning u: softplus layers with non-negative z-weights, plus
    1/2 |A(u) y|^2 + l(u).y + k(u)."""

    def __init__(self, n_in, n_cond, width, depth, quad_rank, quad_init=0.1, affine=True):
        super().__init__()
        self.Wy = nn.ModuleList([nn.Linear(n_in, width, bias=False) for _ in range(depth)])
        self.Uc = nn.ModuleList([nn.Linear(n_cond, width) for _ in range(depth)])
        self.Wz = nn.ParameterList([nn.Parameter(torch.empty(width, width)) for _ in range(depth - 1)])
        self.w_out = nn.Parameter(torch.empty(width))
        for w in self.Wz:
            nn.init.normal_(w, mean=-1.0, std=0.3)
        nn.init.normal_(self.w_out, mean=-1.0, std=0.3)
        self.quad = nn.Linear(n_cond, quad_rank * n_in)
        self.lin = nn.Linear(n_cond, n_in)
        self.const = nn.Linear(n_cond, 1)
        # start near zero energy so initial forces are not orders of magnitude off the targets
        # softplus(-5) ~ 0.0067 keeps a pure energy small at start; a softplus-only correction
        # needs a larger gain, or it gets no useful gradient
        self.gain = nn.Parameter(torch.tensor(-5.0 if affine else 0.0))
        with torch.no_grad():
            self.quad.weight.mul_(quad_init)
            self.quad.bias.zero_()
            for lin in (self.lin, self.const):
                lin.weight.zero_()
                lin.bias.zero_()
        self.n_in, self.rank, self.affine = n_in, quad_rank, affine

    def forward(self, y, u):
        z = F.softplus(self.Wy[0](y) + self.Uc[0](u))
        if not self.affine:
            # 1/2 softplus^2: convex, non-decreasing, ~0 below threshold and quadratic above,
            # the shape of the plastic correction (1D: 1/2 (E - E_t)(eps - eps_y)^2)
            z = 0.5 * z**2
        for k, Wz in enumerate(self.Wz, start=1):
            z = F.softplus(z @ F.softplus(Wz).T / Wz.shape[0] + self.Wy[k](y) + self.Uc[k](u))
        w = F.softplus(self.gain) * (z @ F.softplus(self.w_out) / z.shape[-1])
        if not self.affine:      # softplus part only: can vanish on a region (no global curvature)
            return w + self.const(u)[..., 0]
        A = self.quad(u).reshape(*u.shape[:-1], self.rank, self.n_in)
        q = 0.5 * ((A @ y[..., None])[..., 0] ** 2).sum(-1)
        return w + q + (self.lin(u) * y).sum(-1) + self.const(u)[..., 0]


class MPNNLayer(nn.Module):
    def __init__(self, hidden, n_edge):
        super().__init__()
        self.edge = mlp(2 * hidden + n_edge, hidden, hidden)
        self.node = mlp(2 * hidden, hidden, hidden)

    def forward(self, h, E):
        src, dst = _EDGES.to(h.device)
        m = self.edge(torch.cat([h[:, dst], h[:, src], E["all"]], -1))
        agg = m.reshape(h.shape[0], 4, 3, -1).sum(2)     # edges are grouped by destination
        return h + self.node(torch.cat([h, agg], -1))


class AttentionLayer(nn.Module):
    """GATv2 (femat=False) or FEMAT (femat=True) on the complete 4-node graph."""

    def __init__(self, hidden, heads, femat):
        super().__init__()
        self.heads, self.dh, self.femat = heads, hidden // heads, femat
        self.Ws = nn.Linear(hidden, hidden, bias=False)
        self.Wt = nn.Linear(hidden, hidden)
        self.Wv = nn.Linear(hidden, hidden)
        self.a = nn.Parameter(torch.randn(heads, self.dh) / self.dh**0.5)
        if femat:
            self.Wx = nn.Linear(5, hidden, bias=False)
            self.Wm = nn.Linear(N_RED, hidden, bias=False)
            self.Wd = nn.Linear(3, hidden, bias=False)
        self.out = mlp(2 * hidden, hidden, hidden)

    def forward(self, h, E):
        B = h.shape[0]
        src, dst = _EDGES.to(h.device)
        s = self.Ws(h)[:, dst] + self.Wt(h)[:, src]
        if self.femat:
            s = s + self.Wx(E["geo"]) + self.Wm(E["dm"]) + self.Wd(E["dd"])
        s = F.leaky_relu(s, 0.2).reshape(B, 12, self.heads, self.dh)
        score = (s * self.a).sum(-1).reshape(B, 4, 3, self.heads)
        alpha = torch.softmax(score, dim=2)
        v = self.Wv(h)[:, src].reshape(B, 4, 3, self.heads, self.dh)
        agg = (alpha[..., None] * v).sum(2).reshape(B, 4, -1)
        return h + self.out(torch.cat([h, agg], -1))


class NeuralShellElement(nn.Module):
    def __init__(self, n_state=20, hidden=64, rounds=3, width=96, depth=3, encoder="femat",
                 heads=4, sigma_ref=520.0, E=70000.0, nu=0.33, correction="affine",
                 hardening=(520.0, 477.0, 0.52), rate=False):
        super().__init__()
        self.rate = rate
        self.sigma_ref, self.eps_ref, self.encoder = sigma_ref, sigma_ref / E, encoder
        self.E, self.nu = E, nu
        self.register_buffer("s_red", torch.ones(N_RED))
        self.node_in = mlp(6 + N_RED, hidden, hidden)
        n_edge = 5 + N_RED + 3
        if encoder == "mpnn":
            self.layers = nn.ModuleList([MPNNLayer(hidden, n_edge) for _ in range(rounds)])
        elif encoder in ("gatv2", "femat"):
            self.layers = nn.ModuleList([AttentionLayer(hidden, heads, encoder == "femat")
                                         for _ in range(rounds)])
        else:
            raise ValueError(f"unknown encoder {encoder}")
        self.cond = mlp(hidden, hidden, hidden)
        # plastic correction R. "affine": PICNN with quadratic and linear terms (curvature
        # everywhere, so elastic steps come out ~10 % soft). "softplus2": first layer 1/2 softplus^2
        # and no affine terms, so R can vanish; tried, learns worse (ridges cannot follow the
        # Mises ellipsoid)
        # "overstress": R = sum over Gauss points and layers of g(f), f the trial Mises overstress
        # of the layer (zero on every elastic step, see overstress()), g convex non-decreasing
        # with coefficients from the node embedding
        self.correction_kind = correction
        # "bounded": as "overstress" with g of bounded curvature (bounded_g), so the element
        # energy is convex in the layer strains by construction
        if correction in OVERSTRESS_KINDS:
            self.hardening = hardening
            nk = 2 if correction == "overstress" else 3
            if rate and correction not in ("bounded", "infconv"):
                raise ValueError("rate-dependent element: correction 'bounded' only")
            self.k_net = mlp(hidden + 2 + int(rate), hidden, nk)
            with torch.no_grad():
                self.k_net[-1].weight.mul_(0.1)
                # infconv: in-step hardening slopes start near the material's (H/E ~ 0.03 at 1 % strain)
                self.k_net[-1].bias.copy_(torch.tensor([0.0, -3.0] if nk == 2 else
                                                       [-3.5, -3.5, 0.0] if correction == "infconv" else [0.0, 0.0, 0.0]))
            self.const = nn.Linear(hidden, 1)
        else:
            aff = correction == "affine"
            self.phi = PICNN(6, hidden, width, depth, 6, quad_init=0.02, affine=aff)
            self.psi = PICNN(N_MB, hidden, width // 2, 2, N_MB, quad_init=0.02, affine=aff)

    @staticmethod
    def size(xl):
        a = 0.5 * torch.abs((xl[:, 2, 0] - xl[:, 0, 0]) * (xl[:, 3, 1] - xl[:, 1, 1])
                            - (xl[:, 2, 1] - xl[:, 0, 1]) * (xl[:, 3, 0] - xl[:, 1, 0]))
        return torch.sqrt(a)

    @staticmethod
    def reduced_state(state):
        """Full state (B,4,5*4) -> reduced state (B,4,8): plastic membrane strain (3), plastic
        curvature * t/2 (3), mean and max ebar through the thickness."""
        B = state.shape[0]
        s4 = state.reshape(B, 4, 5, 4)
        ep, eb = s4[..., :3], s4[..., 3]
        c, s = _C.to(state), _S.to(state)
        mem = torch.einsum("l,bglk->bgk", c / 12, ep)
        ben = torch.einsum("l,bglk->bgk", c * s / 4, ep)
        return torch.cat([mem, ben, (eb * c / 12).sum(-1, keepdim=True), eb.amax(-1, keepdim=True)], -1)

    @staticmethod
    def plastic_offset(red):
        """Reduced state (B,4,8) -> generalised plastic strains (B,24), membrane and bending."""
        B = red.shape[0]
        xp = red.new_zeros(B, N_MB)
        xp[:, :12] = red[..., :3].reshape(B, 12)
        xp[:, 12:24] = red[..., 3:6].reshape(B, 12)
        return xp

    def features(self, xl, t, red, detJ):
        A = detJ.sum(1)
        L = torch.sqrt(A)
        xn = (xl - xl.mean(1, keepdim=True)) / L[:, None, None]
        w = detJ / A[:, None]
        u = torch.roll(xl, -1, 1) - xl
        v = torch.roll(xl, 1, 1) - xl
        nu, nv = u.norm(dim=-1), v.norm(dim=-1)
        cos = (u * v).sum(-1) / (nu * nv)
        sin = (u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]) / (nu * nv)
        desc = torch.stack([cos, sin, 4 * w], -1)                     # (B,4,3)
        m = red / self.s_red
        nodes = torch.cat([xn, (t / L)[:, None, None].expand(-1, 4, 1), 4 * w[..., None],
                           cos[..., None], sin[..., None], m], -1)
        src, dst = _EDGES.to(xl.device)
        rel = xn[:, src] - xn[:, dst]
        ln = rel.norm(dim=-1, keepdim=True)
        diag = ((src - dst) % 4 == 2)
        opp_src = torch.where(diag, (src + 1) % 4, (src + 2) % 4)
        opp_dst = torch.where(diag, (dst + 1) % 4, (dst + 2) % 4)
        lopp = (xn[:, opp_src] - xn[:, opp_dst]).norm(dim=-1, keepdim=True)
        geo = torch.cat([rel, ln, (t / L)[:, None, None] / ln, ln / lopp], -1)
        dm = m[:, src] - m[:, dst]
        dd = desc[:, src] * desc[:, dst]
        return nodes, {"geo": geo, "dm": dm, "dd": dd, "all": torch.cat([geo, dm, dd], -1)}

    def elastic_matrix(self, xl, w):
        """C_el (B,24,24): 1/2 y.C_el.y = elastic membrane + bending energy / (sigma t A eps_ref),
        incompatible modes condensed. w (B,4) Gauss weights / area. Also M (B,4,3,12): the
        elastic-trial membrane strain at Gauss point g, compatible plus incompatible part, is
        M_g y_m (alpha = -Kaa^-1 R y_m)."""
        nu = self.nu
        D0 = xl.new_tensor([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
        B = xl.shape[0]
        Ba = incompatible_operator(xl) * self.size(xl)[:, None, None, None]   # alpha scaled by L
        C = xl.new_zeros(B, N_MB, N_MB)
        R = xl.new_zeros(B, 4, 12)
        Kaa = xl.new_zeros(B, 4, 4)
        for g in range(4):
            m, b = slice(3 * g, 3 * g + 3), slice(12 + 3 * g, 15 + 3 * g)
            wg = w[:, g, None, None]
            C[:, m, m] = wg * D0
            C[:, b, b] = wg * D0 / 3                       # int z^2 dz = t (t/2)^2 / 3
            BD = Ba[:, g].transpose(1, 2) @ D0             # (B,4,3)
            R[:, :, m] = wg * BD
            Kaa += wg * BD @ Ba[:, g]
        KR = torch.linalg.solve(Kaa, R)
        C[:, :12, :12] -= R.transpose(1, 2) @ KR
        M = -Ba @ KR[:, None]                                 # (B,4,3,12)
        for g in range(4):
            M[:, g, :, 3 * g:3 * g + 3] += torch.eye(3, dtype=xl.dtype, device=xl.device)
        return C, M

    def prepare(self, xl, t, state, dt=None):
        """Everything independent of d: node embeddings h, pooled c, strain operator S,
        area A, Gauss weights w, plastic offset xp (scaled), elastic prior C and classical
        shear/drill k. dt (B,): time increment, for the rate-dependent element only."""
        S, detJ = strain_operator(xl, t)
        red = self.reduced_state(state)
        nodes, E = self.features(xl, t, red, detJ)
        h = self.node_in(nodes)
        for layer in self.layers:
            h = layer(h, E)
        A = detJ.sum(1)
        w = detJ / A[:, None]
        C, M = self.elastic_matrix(xl, w)
        xp = self.plastic_offset(red) / self.eps_ref
        P = {"h": h, "c": self.cond(h.mean(1)), "S": S, "A": A, "w": w, "C": C, "xp": xp,
             "k_sd": shear_drill_weights(xl, t, self.E, self.nu)}
        if self.correction_kind in OVERSTRESS_KINDS:
            P.update(self.overstress_terms(state, h, M, xp, dt))
        return P

    def overstress_terms(self, state, h, M, xp, dt=None):
        """Per Gauss point g and layer l (z = s_l t/2), the elastic-trial strain / eps_ref is
        e_gl = M_g y_m + s_l y_b,g + o_gl, o_gl = xp_m,g + s_l xp_b,g - eps_p,gl / eps_ref, and
        the trial stress / sigma_ref is D0 e_gl. Returns M, o, the yield stress / sigma_ref at
        the start of the step and the coefficients of g (all independent of d).
        Rate dependence (Johnson-Cook, factor >= 1 acting only on plastic flow) leaves the gate
        exact, since the step is elastic exactly when the trial stress is below the static
        sig_y; dt only changes how much flow there is, so it enters g's coefficients."""
        B = state.shape[0]
        s4 = state.reshape(B, 4, 5, 4)
        ep, eb = s4[..., :3], s4[..., 3]
        sl = _S.to(state)
        xm, xb = xp[:, :12].reshape(B, 4, 1, 3), xp[:, 12:].reshape(B, 4, 1, 3)
        o = xm + sl[:, None] * xb - ep / self.eps_ref                       # (B,4,5,3)
        A0, B0, n = self.hardening
        sy = (A0 + B0 * eb.clamp_min(0) ** n) / self.sigma_ref               # (B,4,5)
        inp = torch.cat([h[:, :, None].expand(-1, -1, 5, -1), sl.expand(B, 4, 5)[..., None],
                         (eb / 0.05)[..., None]], -1)
        inp = self.with_dt(inp, dt)
        return {"M": M, "o": o, "sy": sy, **self.g_coefficients(inp), "k0": self.const(h.mean(1))[..., 0]}

    def with_dt(self, inp, dt):
        if not self.rate:
            return inp
        if dt is None:
            raise ValueError("rate-dependent element needs dt")
        u = dt_feature(torch.as_tensor(dt, dtype=inp.dtype, device=inp.device).expand(inp.shape[0]))
        return torch.cat([inp, u[:, None, None, None].expand(*inp.shape[:3], 1)], -1)

    def g_coefficients(self, inp):
        k = self.k_net(inp)
        if self.correction_kind == "bounded":
            return {"ka": torch.sigmoid(k[..., 0]), "kb": torch.sigmoid(k[..., 1]),
                    "kf": F.softplus(k[..., 2]) + 1e-3}
        if self.correction_kind == "infconv":
            return {"ha": F.softplus(k[..., 0]), "hb": F.softplus(k[..., 1]), "hk": F.softplus(k[..., 2]) + 1e-3}
        # k1 in (0, 1.5): the 1D exact value is E / (E + H) for linear hardening; k3 >= 0
        return {"k1": 1.5 * torch.sigmoid(k[..., 0]), "k3": F.softplus(k[..., 1])}

    def g(self, f, P):
        if self.correction_kind == "bounded":
            return bounded_g(f, P, self.nu)
        return 0.5 * P["k1"] * f**2 + P["k3"] * f**3 / 3

    def trial_strain(self, y, P):
        """Elastic-trial layer strains / eps_ref (B,4,5,3) at the Gauss points and layers."""
        B = y.shape[0]
        em = (P["M"] @ y[:, None, :12, None])[..., 0]
        return em[:, :, None] + _S.to(y)[:, None] * y[:, 12:].reshape(B, 4, 1, 3) + P["o"]

    def overstress(self, y, P):
        """Trial Mises overstress (sqrt(sig.P.sig) - sig_y)_+ / sigma_ref, (B,4,5). Zero at every
        Gauss point and layer exactly when the step is elastic (the trial state is then the
        solution); convex in y (norm of an affine map minus a constant, then max with 0)."""
        B = y.shape[0]
        nu = self.nu
        D0 = y.new_tensor([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
        em = (P["M"] @ y[:, None, :12, None])[..., 0]                      # (B,4,3)
        e = em[:, :, None] + _S.to(y)[:, None] * y[:, 12:].reshape(B, 4, 1, 3) + P["o"]
        sg = e @ D0.T
        q = sg[..., 0]**2 + sg[..., 1]**2 - sg[..., 0] * sg[..., 1] + 3 * sg[..., 2]**2
        return F.relu(torch.sqrt(q + 1e-12) - P["sy"])

    # entries of prepare() that energy_hat uses (all but S, A, xp, k_sd)
    HAT_KEYS = ("h", "c", "w", "C", "M", "o", "sy", "k1", "k3", "ka", "kb", "kf", "ha", "hb", "hk", "k0")

    def hat_inputs(self, P):
        return {k: P[k] for k in self.HAT_KEYS if k in P}

    def correction(self, y, P):
        """Learned plastic correction R. y (B,24) = (x - x_p) membrane and bending."""
        if self.correction_kind == "infconv":
            # R = sum over points of 1/2 e.D0.e - W(e), W the infimal convolution of the elastic
            # energy with a convex plastic potential: the element energy is convex for any learned
            # hardening (no curvature bound), and R is exactly zero on elastic points
            e = self.trial_strain(y, P)
            dg, on = infconv_return(e, P["sy"], P, self.nu)
            W = infconv_point(e, P["sy"], P, self.nu, dg, on)[2]
            g = torch.where(on, 0.5 * ((e @ _d0(y, self.nu)) * e).sum(-1) - W, torch.zeros_like(W))
            return (P["w"] * (g * _C.to(y) / 12).sum(-1)).sum(-1) - P["k0"]
        if self.correction_kind in OVERSTRESS_KINDS:
            g = self.g(self.overstress(y, P), P)                               # convex, non-decreasing
            return (P["w"] * (g * _C.to(y) / 12).sum(-1)).sum(-1) - P["k0"]  # Simpson weights / t
        ya = y[:, NODE_ROWS.to(y.device)]                            # (B,4,6)
        return (P["w"] * self.phi(ya, P["h"])).sum(-1) + self.psi(y, P["c"])

    def energy_hat(self, y, P):
        el = 0.5 * (y[:, None, :] @ P["C"] @ y[..., None])[:, 0, 0]
        return self.eps_ref * (el - self.correction(y, P))

    def hessian_hat(self, y, P):
        return self.grad_hessian_hat(y, P)[1]

    def grad_hessian_hat(self, y, P):
        """Closed-form gradient (B,24) and Hessian (B,24,24) of energy_hat in y, for the
        overstress corrections. The gradient of g is g'(f) n with n below.
        Per Gauss point g and layer l the trial strain is e = J y + o with J = [M_g, s_l I] on the
        membrane rows and the Gauss point's curvature rows, sigma = D0 e and f = (s - sy)_+ with
        s = sqrt(sigma.Pm.sigma + 1e-12) (Pm the Mises matrix). With n = ds/de = D0 Pm sigma / s,
            d2 g / de2 = g''(f) n n^T + g'(f) (D0 Pm D0 - n n^T) / s     where f > 0, else 0,
        assembled with the Simpson and Gauss weights of correction(). Same value as autodiff
        through energy_hat (relu' = 0 at f = 0 as in torch)."""
        if self.correction_kind not in OVERSTRESS_KINDS:
            raise ValueError("closed-form Hessian only for the overstress corrections")
        if self.correction_kind == "infconv":
            return self._grad_hessian_infconv(y, P)
        B, nu = y.shape[0], self.nu
        D0 = y.new_tensor([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
        Pm = y.new_tensor([[1.0, -0.5, 0], [-0.5, 1.0, 0], [0, 0, 3.0]])
        sl = _S.to(y)
        em = (P["M"] @ y[:, None, :12, None])[..., 0]
        e = em[:, :, None] + sl[:, None] * y[:, 12:].reshape(B, 4, 1, 3) + P["o"]       # (B,4,5,3)
        sg = e @ D0.T
        s = torch.sqrt((sg @ Pm * sg).sum(-1) + 1e-12)                                  # (B,4,5)
        f = s - P["sy"]
        on = f > 0
        f = f.clamp_min(0)
        if self.correction_kind == "bounded":
            kappa, a, b, f0 = KAPPA_SCALE * (1 + nu) / 1.5, P["ka"], P["kb"], P["kf"]
            ex = torch.exp(-f / f0)
            g1 = kappa * (b * f - (b - a) * f0 * (1 - ex))
            g2 = kappa * (b - (b - a) * ex)
        else:
            g1, g2 = P["k1"] * f + P["k3"] * f**2, P["k1"] + 2 * P["k3"] * f
        n = sg @ Pm @ D0 / s[..., None]                                                 # D0 symmetric
        nn_ = n[..., :, None] * n[..., None, :]
        wgt = on * P["w"][..., None] * _C.to(y) / 12                                     # (B,4,5)
        ge = (wgt * g1)[..., None] * n                                                  # (B,4,5,3)
        M = P["M"]                                                                      # (B,4,3,12)
        gR = torch.cat([(M.transpose(-1, -2) @ ge.sum(2)[..., None])[..., 0].sum(1),
                        (sl[:, None] * ge).sum(2).reshape(B, 12)], 1)
        He = (g2 - g1 / s)[..., None, None] * nn_ + (g1 / s)[..., None, None] * (D0 @ Pm @ D0)
        He = He * wgt[..., None, None]                                                  # (B,4,5,3,3)
        H0, H1, H2 = He.sum(2), (sl[:, None, None] * He).sum(2), (sl[:, None, None] ** 2 * He).sum(2)
        HR = y.new_zeros(B, 24, 24)
        HR[:, :12, :12] = (M.transpose(-1, -2) @ H0 @ M).sum(1)
        mb = (M.transpose(-1, -2) @ H1)                                                 # (B,4,12,3)
        HR[:, :12, 12:] = mb.permute(0, 2, 1, 3).reshape(B, 12, 12)
        HR[:, 12:, :12] = HR[:, :12, 12:].transpose(1, 2)
        for g in range(4):
            HR[:, 12 + 3 * g:15 + 3 * g, 12 + 3 * g:15 + 3 * g] = H2[:, g]
        return (self.eps_ref * ((P["C"] @ y[..., None])[..., 0] - gR),
                self.eps_ref * (P["C"] - HR))

    def _grad_hessian_infconv(self, y, P):
        """infconv: per point dR/de = D0 e - sigma (envelope theorem) and d2R/de2 = D0 - D_alg,
        with the consistent tangent of the return map
            D_alg = X - a X n n^T X / (a n.X.n + h),   a = 1 - h dg,
        X = (D0^-1 + dg PM)^-1, n = PM sigma / q, h = phi''(|p|) (implicit differentiation of
        sigma = X e and q(sigma) = sy + phi'(dg q)); D_alg = D0 on elastic points. Assembled as in
        grad_hessian_hat."""
        B, nu = y.shape[0], self.nu
        D0, sl = _d0(y, nu), _S.to(y)
        e = self.trial_strain(y, P)
        s, D_alg = infconv_tangent(e, P["sy"], P, nu)
        wgt = P["w"][..., None] * _C.to(y) / 12
        ge = wgt[..., None] * (e @ D0 - s)
        M = P["M"]
        gR = torch.cat([(M.transpose(-1, -2) @ ge.sum(2)[..., None])[..., 0].sum(1),
                        (sl[:, None] * ge).sum(2).reshape(B, 12)], 1)
        He = (D0 - D_alg) * wgt[..., None, None]
        H0, H1, H2 = He.sum(2), (sl[:, None, None] * He).sum(2), (sl[:, None, None] ** 2 * He).sum(2)
        HR = y.new_zeros(B, 24, 24)
        HR[:, :12, :12] = (M.transpose(-1, -2) @ H0 @ M).sum(1)
        HR[:, :12, 12:] = (M.transpose(-1, -2) @ H1).permute(0, 2, 1, 3).reshape(B, 12, 12)
        HR[:, 12:, :12] = HR[:, :12, 12:].transpose(1, 2)
        for g in range(4):
            HR[:, 12 + 3 * g:15 + 3 * g, 12 + 3 * g:15 + 3 * g] = H2[:, g]
        return (self.eps_ref * ((P["C"] @ y[..., None])[..., 0] - gR),
                self.eps_ref * (P["C"] - HR))

    def energy_from(self, d, P, t):
        x = (P["S"] @ d[..., None])[..., 0]
        y = x[:, :N_MB] / self.eps_ref - P["xp"]
        W_sd = 0.5 * (P["k_sd"] * x[:, N_MB:] ** 2).sum(-1)
        return self.sigma_ref * t * P["A"] * self.energy_hat(y, P) + W_sd

    def energy(self, d, xl, t, state, dt=None):
        return self.energy_from(d, self.prepare(xl, t, state, dt), t)

    def force(self, d, xl, t, state, create_graph=False, dt=None):
        d = d.requires_grad_(True) if not d.requires_grad else d
        W = self.energy(d, xl, t, state, dt)
        (f,) = torch.autograd.grad(W.sum(), d, create_graph=create_graph)
        return W, f
