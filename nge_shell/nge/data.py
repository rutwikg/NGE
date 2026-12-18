"""Training data for neural shell elements, generated with the classical layered element.

Each simulation is a random flat plate (optional hole, gmsh or distorted grid), clamped on
the left edge, with the right edge driven along a random non-proportional path combining
tension/compression, in-plane shear and bending, out-of-plane bending and twist, including
unloading and reversal. At every converged step a random subset of elements is sampled:

  inputs : local nodal coordinates (4,2), thickness, material state at the start of the step
           (per node: the state of its Gauss point, 5 layers x [eps_p (3), ebar]), and local
           element DOFs d (24) -- the converged value and points along the increment
  labels : element force f (24) and incremental pseudo-potential psi, from the classical
           element with the same start-of-step state

Labels are element-level, so any d can be labelled without a global solve; sampling along
the increment covers the states Newton visits.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.inelastic import InelasticShellModel
from ..core.nonlinear import NewtonOptions, solve_prescribed_path
from ..elements.s4 import element_frame
from ..materials.j2_plane_stress import JohnsonCookJ2
from ..mesh_tools import distorted_grid, plate_with_hole

MATERIAL = dict(E=70000.0, nu=0.33, A=520.0, B=477.0, n=0.52)
# Johnson-Cook rate law of the viscoplastic data: C, eps0_dot (as the S4 viscoplastic
# benchmarks), and the range of the total path time T (log-uniform per simulation)
RATE = dict(C_rate=0.05, eps0_dot=5e-4)
T_RANGE = (1e-4, 10.0)


def random_problem(rng, eps_max=0.02):
    Lx = rng.uniform(60, 200)
    Ly = rng.uniform(30, min(100, Lx))
    t = rng.uniform(0.5, 4.0)
    if rng.uniform() < 0.3:
        h = rng.uniform(Ly / 12, Ly / 4)
        nodes, quads = distorted_grid(Lx, Ly, max(2, int(Lx / h)), max(2, int(Ly / h)),
                                      rng.uniform(0, 0.3), rng)
    else:
        hole = None
        if rng.uniform() < 0.7:
            r = rng.uniform(0.1, 0.3) * Ly
            hole = (rng.uniform(r + 0.2 * Lx, Lx - r - 0.2 * Lx) if Lx > 2 * r + 0.4 * Lx else Lx / 2,
                    rng.uniform(1.3 * r, Ly - 1.3 * r) if Ly > 2.6 * r else Ly / 2, r)
        h_far = rng.uniform(Ly / 12, Ly / 5)
        nodes, quads = plate_with_hole(Lx, Ly, hole, h_far=h_far, h_hole=rng.uniform(0.3, 0.8) * h_far)
    # right-edge modes: u = ax + bx*eta, v = ay, w = az + bz*eta, eta in [-1, 1] across the width
    eps = lambda: rng.uniform(0.003, eps_max) * rng.choice([-1, 1])
    amp = np.zeros(5)
    active = rng.choice(5, size=rng.integers(1, 4), replace=False)
    scale = [Lx, 2 * Lx**2 / (3 * Ly), Lx, 2 * Lx**2 / (3 * t), Lx * Ly / (2 * t)]
    for k in active:
        amp[k] = eps() * scale[k]
    # path: piecewise linear through random waypoints, first one is full loading
    n_steps = 24
    way = np.concatenate([[0.0, 1.0], rng.uniform(-1.0, 1.2, size=rng.integers(1, 3))])
    knots = np.linspace(0, n_steps, len(way))
    lam = np.interp(np.arange(1, n_steps + 1), knots, way)
    return dict(nodes=nodes, quads=quads, t=t, Lx=Lx, Ly=Ly, amp=amp, lam=lam)


def element_geometry(nodes, quads):
    nel = len(quads)
    xl = np.empty((nel, 4, 3))
    R0 = np.empty((nel, 3, 3))
    for e, q in enumerate(quads):
        R, Xc, _, _ = element_frame(nodes[q])
        R0[e], xl[e] = R, (nodes[q] - Xc) @ R.T
    T0 = np.einsum("ab,eij->eaibj", np.eye(8), R0).reshape(nel, 24, 24)
    return xl, T0


def node_state(state):
    """(nel, 4 gp, nl, 3) eps_p and (nel, 4, nl) ebar -> (nel, 4 nodes, 4*nl); Gauss point g
    is nearest node g in the 2x2 ordering."""
    return np.concatenate([state["eps_p"], state["ebar"][..., None]], -1).reshape(
        state["ebar"].shape[0], 4, -1)


def _rigid_modes(xn):
    """Linearised rigid modes (nel, 24, 6) for node coordinates xn (nel, 4, 2), flat element,
    in DOFs with translations divided by the element size."""
    R = np.zeros((len(xn), 4, 6, 6))
    x, y = xn[..., 0], xn[..., 1]
    for k in range(3):
        R[:, :, k, k] = 1.0
    R[:, :, 0, 3], R[:, :, 1, 3], R[:, :, 5, 3] = -y, x, 1.0
    R[:, :, 2, 4], R[:, :, 3, 4] = y, 1.0
    R[:, :, 2, 5], R[:, :, 4, 5] = -x, 1.0
    return R.reshape(len(xn), 24, 6)


def deformational_noise(xl, dd, rel, rng):
    """Random perturbation whose deformational part is rel times the deformational part of the
    increment dd, separately for translations and rotations. Rigid motion of the increment
    (often tens of mm) must not set the noise level, or the noise becomes huge strains."""
    xy = xl[:, :, :2]
    L = np.sqrt(0.5 * np.abs(np.cross(xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1])))
    xn = (xy - xy.mean(1, keepdims=True)) / L[:, None, None]
    scale = np.concatenate([np.repeat(L[:, None], 3, 1), np.ones((len(L), 3))], 1)
    scale = np.tile(scale, (1, 4))                       # (nel, 24): d = scale * d_hat
    R = _rigid_modes(xn)
    proj = lambda v: v - (R @ np.linalg.solve(np.swapaxes(R, 1, 2) @ R, np.swapaxes(R, 1, 2) @ v[..., None]))[..., 0]
    dh = proj(dd / scale)
    tr = np.tile([True] * 3 + [False] * 3, 4)
    amp = np.zeros_like(dh)
    for mask in (tr, ~tr):
        amp[:, mask] = rel * np.sqrt((dh[:, mask] ** 2).mean(1, keepdims=True))
    return scale * proj(amp * rng.normal(size=dh.shape))


def simulate(seed, out_path, sample_frac=0.25, n_along=2, kinematics="small", eps_max=0.02, rate=False,
             time_limit=None):
    """kinematics "corot": corotational with the Hencky membrane strain (NLGEOM); d is then the
    deformational d_bar of the corotational map, and the converged incompatible modes at d are
    recorded too (alpha), since the large-deformation neural element solves them itself.
    rate: Johnson-Cook viscoplasticity (RATE), path time T drawn from T_RANGE; the time
    increment of each sample is recorded (dt).
    time_limit (s): abandon the run (TimeoutError) once it takes longer; the very slow large-
    deformation runs are the collapsing ones whose samples keep_mask drops anyway."""
    import time
    t_start = time.time()
    rng = np.random.default_rng(seed)
    p = random_problem(rng, eps_max)
    nodes, quads, t = p["nodes"], p["quads"], p["t"]
    mat = JohnsonCookJ2(**MATERIAL, **(RATE if rate else {}))
    T = float(np.exp(rng.uniform(*np.log(T_RANGE)))) if rate else 1.0
    model = InelasticShellModel(nodes, quads, mat, t, kinematics=kinematics)
    left = np.where(np.abs(nodes[:, 0]) < 1e-6)[0]
    right = np.where(np.abs(nodes[:, 0] - p["Lx"]) < 1e-6)[0]
    eta = (nodes[right, 1] - p["Ly"] / 2) / (p["Ly"] / 2)
    ax, ay, bx, az, bz = p["amp"]
    vals = np.concatenate([ax + bx * eta, ay + 0 * eta, az + bz * eta])
    p_dofs = np.concatenate([6 * right + 0, 6 * right + 1, 6 * right + 2])
    fixed = (6 * left[:, None] + np.arange(6)).ravel()
    xl, T0 = element_geometry(nodes, quads)
    sec = model.sec
    rec = {k: [] for k in ("xl", "t", "state", "d", "f", "psi", "plastic", "alpha") + (("dt",) if rate else ())}
    prev_d = [np.zeros((len(quads), 24))]

    def on_step(model, s, state_before):
        if time_limit is not None and time.time() - t_start > time_limit:
            raise TimeoutError(f"over {time_limit:.0f} s at step {s}")
        q = np.concatenate([model.u, model.psi], 1)[quads].reshape(-1, 24)
        if kinematics == "corot":
            import torch
            from ..core.inelastic import _dbar
            d1 = _dbar(model.Xe, model.xl0, model.R0, torch.tensor(model.Qn[quads]), torch.tensor(q)).numpy()
        else:
            d1 = np.einsum("eij,ej->ei", T0, q)
        d0 = prev_d[0]
        st = {k: state_before[k] for k in ("eps_p", "ebar", "alpha")}
        taus = [1.0] + list(rng.uniform(0.0, 1.5, size=n_along))
        for tau in taus:
            d = d0 + tau * (d1 - d0)
            if tau != 1.0:
                d = d + deformational_noise(xl, d1 - d0, 0.05, rng)
            f, _, tr = sec.response(d, st, model.material_extra())
            pick = rng.uniform(size=len(quads)) < sample_frac
            rec["xl"].append(xl[pick, :, :2])
            rec["t"].append(np.full(pick.sum(), t))
            rec["state"].append(node_state(st)[pick])
            rec["d"].append(d[pick])
            rec["f"].append(f[pick])
            rec["psi"].append(tr["psi"][pick])
            rec["plastic"].append((tr["ebar"] > st["ebar"]).any(axis=(1, 2))[pick])
            rec["alpha"].append(tr["alpha"][pick])
            if rate:
                rec["dt"].append(np.full(pick.sum(), model.dt))
        prev_d[0] = d1

    path = p["lam"][:, None] * vals[None, :]
    solve_prescribed_path(model, fixed, p_dofs, path, NewtonOptions(total_time=T), callback=on_step)
    out = {k: np.concatenate(v).astype(np.float64 if k in ("d", "f", "psi", "alpha", "dt") else np.float32)
           for k, v in rec.items()}
    np.savez_compressed(out_path, seed=seed, nel=len(quads), T=T, **out)
    return len(out["d"]), int(out["plastic"].sum())
