"""Newton-Raphson load stepping for shell models (elastic corotational or inelastic).

Targets n_steps equal load levels; an increment that fails to converge is halved
(state restored) until it does, so the returned history always hits every target.
Loads and prescribed translations both scale with the load factor lambda; the model's
dt is set to the time of each increment (lambda maps linearly to [0, total_time]).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

os.environ.setdefault("MKL_NUM_THREADS", "5")      # shared machine: at most 5 cores
# torch and MKL each ship Intel's OpenMP runtime; without this the second copy aborts the process.
# Every solve is checked anyway: Newton tests the force residual after each correction.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import pypardiso
except ImportError:
    pypardiso = None


def linsolve(K, b):
    """The sparse solve of every solver here, classical and neural alike: PARDISO (Intel MKL,
    multithreaded direct solver) when pypardiso is installed, else SciPy's SuperLU.
    NGE_SOLVER=superlu forces SuperLU."""
    if pypardiso is not None and os.environ.get("NGE_SOLVER", "pardiso") == "pardiso":
        return pypardiso.spsolve(K.tocsr(), np.ascontiguousarray(b))
    return spla.spsolve(K.tocsc(), b)


_free, _solvers = {}, {}


def solve_free(K, free, b, symmetric=False):
    """Solve K[free][:, free] x = b with the shared solver. With PARDISO, the restriction to the
    free DOFs and PARDISO's symbolic analysis (fill-reducing ordering) are kept while the
    sparsity pattern and the free set stay the same, as they do through a whole analysis; each
    call then pays only the numerical factorisation and the solve. symmetric: the tangent is
    symmetric, so only its upper triangle is factorised (mtype -2, LDL^T with pivoting, which
    also covers indefinite tangents)."""
    if pypardiso is None or os.environ.get("NGE_SOLVER", "pardiso") != "pardiso":
        return linsolve(K[free][:, free], b)
    K = K.tocsr()
    if not K.has_canonical_format:
        K.sum_duplicates()
    c = _free
    same = (c and c["sym"] == symmetric and c["shape"] == K.shape and np.array_equal(c["free"], free)
            and np.array_equal(c["indptr"], K.indptr) and np.array_equal(c["indices"], K.indices))
    if not same:
        n = K.shape[0]
        new = np.full(n, -1)
        new[free] = np.arange(len(free))
        r, cc = new[np.repeat(np.arange(n), np.diff(K.indptr))], new[K.indices]
        keep = (r >= 0) & (cc >= 0)
        if symmetric:
            keep &= cc >= r
        sel = np.flatnonzero(keep)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(r[sel], minlength=len(free)))]).astype(np.int32)
        if c.get("solver") is not None:
            c["solver"].free_memory(everything=True)
        mtype = -2 if symmetric else 11
        if mtype not in _solvers:
            # PyPardisoSolver() searches for the MKL library (about 6 s on this machine); pypardiso
            # already did that at import for its own solver, so share its library handle and give
            # this one its own PARDISO handle and parameters
            sv = copy.copy(pypardiso.ps)
            sv.pt, sv.iparm = np.zeros_like(sv.pt), np.zeros(64, dtype=np.int32)
            sv.perm, sv.mtype, sv.factorized_A = np.zeros(0, dtype=np.int32), mtype, sp.csr_matrix((0, 0))
            _solvers[mtype] = sv
        solver = _solvers[mtype]
        c.clear()
        c.update(sym=symmetric, shape=K.shape, free=np.array(free), indptr=K.indptr.copy(), indices=K.indices.copy(),
                 sel=sel, sub=(cc[sel].astype(np.int32), ptr), solver=solver, analysed=False)
    A = sp.csr_matrix((K.data[c["sel"]], *c["sub"]), shape=(len(free),) * 2, copy=False)
    b = np.asfortranarray(b, dtype=np.float64)
    if not c["analysed"]:
        c["solver"].set_phase(11)
        c["solver"]._call_pardiso(A, b)
        c["analysed"] = True
    c["solver"].set_phase(23)
    return c["solver"]._call_pardiso(A, b)


@dataclass
class NewtonOptions:
    n_steps: int = 10
    tol: float = 1e-8       # on ||R|| / reference force
    dq_tol: float = 1e-10   # correction at round-off, relative to max |u| (or 1)
    max_iter: int = 25
    max_cutbacks: int = 10
    total_time: float = 1.0
    max_disp: float = 10.0  # an iterate with a translation beyond this times the model size has diverged


def _linalg_errors():
    """Exceptions that mean a singular or ill-posed local or global solve in one iterate: the
    attempt has failed and the step is cut back, as for a diverged Newton iteration."""
    errs = [np.linalg.LinAlgError]
    try:
        import torch
        errs.append(torch.linalg.LinAlgError)
    except (ImportError, AttributeError):
        pass
    return tuple(errs)


LINALG_ERRORS = _linalg_errors()
LINALG_FAILURES = [0]   # attempts ended by a singular solve (diagnostic count, never reset here)


def _snapshot(model):
    """Everything a rejected attempt must restore: the model's own snapshot when it has one (a
    neural large-deformation model also keeps its incompatible modes there), else u and psi."""
    if hasattr(model, "snapshot"):
        return model.snapshot()
    return model.u.copy(), model.psi.copy()


def _restore(model, snap):
    if hasattr(model, "restore"):
        model.restore(snap)
    else:
        model.u, model.psi = snap


def _newton(model, F, lam, free, constrained, opts):
    try:
        return _newton_iterate(model, F, lam, free, constrained, opts)
    except LINALG_ERRORS:
        LINALG_FAILURES[0] += 1
        return False, 0


def _newton_iterate(model, F, lam, free, constrained, opts):
    """Converged when the force residual is below tol, or when the correction has dropped to
    round-off (thin shells: membrane stiffness >> load sets a force noise floor in d_bar).
    On convergence model.last_f is the internal force at the accepted solution, from the model's
    own element (for a neural model: the neural force, before the classical state recovery).

    Both scales (the reaction norm in the residual reference, max |u| in the round-off test) are
    capped at 10 times their value at entry: a diverging iterate has huge reactions and
    displacements, and measured against itself it would pass (|u| ~ 1e9 accepted at r ~ 1e-7).
    A non-convex neural energy (the cubic g) also has genuine equilibria at |u| ~ 1e7-1e9, so any
    iterate moving further than opts.max_disp times the larger of the model size and the
    displacement at entry is rejected as diverged (relative to entry too: small-deformation runs may
    prescribe deflections far beyond the model size, the thickness sweep 4800 mm on a 200 mm plate)."""
    fc0 = u0 = None
    size = np.ptp(model.nodes, axis=0).max() if hasattr(model, "nodes") else np.inf
    reach = opts.max_disp * max(size, np.abs(model.u).max())
    for it in range(opts.max_iter + 1):
        umax = np.abs(model.u).max()
        if umax > reach:
            return False, it
        f, K = model.force_and_tangent()
        R = lam * F - f
        fc = np.linalg.norm(f[constrained])
        if fc0 is None:
            fc0, u0 = fc, max(1.0, umax)
        ref = max(np.linalg.norm(lam * F[free]), min(fc, 10 * fc0), 1e-30)
        r = np.linalg.norm(R[free]) / ref
        if not np.isfinite(r):
            return False, it
        if r < opts.tol:
            model.last_f = f
            return True, it
        dq = np.zeros(model.ndof)
        dq[free] = solve_free(K, free, R[free], getattr(model, "symmetric_tangent", False))
        if not np.all(np.isfinite(dq)):
            return False, it
        if it > 0 and r < 1e-2 and np.abs(dq).max() < opts.dq_tol * min(max(1.0, umax), 10 * u0):
            model.update(dq)
            model.last_f, _ = model.force_and_tangent()  # trial state consistent with the accepted solution
            return True, it + 1
        model.update(dq)
    return False, it


def solve_prescribed_path(model, fixed_dofs, p_dofs, p_path, opts=NewtonOptions(), callback=None):
    """Follow a sequence of prescribed translation values p_path (nsteps, len(p_dofs)), no
    external forces (loading, unloading and reversal are all allowed). After each converged
    step, callback(model, step, state_before) is called. Steps that fail are subdivided."""
    p_dofs = np.asarray(p_dofs, int)
    constrained = np.union1d(np.asarray(fixed_dofs, int), p_dofs)
    free = np.setdiff1d(np.arange(model.ndof), constrained)
    F = np.zeros(model.ndof)
    current = model.u[p_dofs // 6, p_dofs % 6].copy()
    for s, target in enumerate(np.asarray(p_path, float)):
        start = current.copy()
        frac, dfrac, cuts = 0.0, 1.0, 0
        state_before = {k: v.copy() for k, v in model.state.items()} if hasattr(model, "state") else None
        while frac < 1.0 - 1e-12:
            step = min(dfrac, 1.0 - frac)
            snap = _snapshot(model)
            model.dt = step * opts.total_time / len(p_path)
            try:
                _, K = model.force_and_tangent()
                dq = np.zeros(model.ndof)
                du_p = step * (target - start)
                dq[free] = solve_free(K, free, -(K[free][:, p_dofs] @ du_p), getattr(model, "symmetric_tangent", False))
                model.update(dq)
                model.u[p_dofs // 6, p_dofs % 6] = start + (frac + step) * (target - start)
                ok, _ = _newton(model, F, 1.0, free, constrained, opts)
            except LINALG_ERRORS:
                LINALG_FAILURES[0] += 1
                ok = False
            if ok and model.commit() is False:   # state recovery refused the step
                ok = False
            if ok:
                frac += step
            else:
                _restore(model, snap)
                cuts += 1
                if cuts > opts.max_cutbacks:
                    raise RuntimeError(f"step {s}: no convergence")
                dfrac = 0.5 * step
        current = target.copy()
        if callback is not None:
            callback(model, s, state_before)


def solve_load_path(model, F, fixed_dofs, opts=NewtonOptions(), prescribed=None, probe=None, log=print):
    """prescribed: {translation dof: value at lambda = 1}. Returns list of dicts with
    lambda, u, iterations and the internal force vector (reactions at constrained DOFs)."""
    prescribed = prescribed or {}
    p_dofs = np.array(sorted(prescribed), int)
    p_vals = np.array([prescribed[d] for d in p_dofs])
    constrained = np.union1d(np.asarray(fixed_dofs, int), p_dofs)
    free = np.setdiff1d(np.arange(model.ndof), constrained)
    history = []
    lam = 0.0
    for s in range(1, opts.n_steps + 1):
        target = s / opts.n_steps
        dlam, iters, cuts = target - lam, 0, 0
        while lam < target - 1e-12:
            step = min(dlam, target - lam)
            snap = _snapshot(model)
            model.dt = step * opts.total_time
            try:
                if len(p_dofs):
                    # consistent predictor: spread the prescribed increment into the free DOFs
                    # with the tangent of the last converged state, instead of one element row
                    _, K = model.force_and_tangent()
                    du_p = step * p_vals
                    dq = np.zeros(model.ndof)
                    dq[free] = solve_free(K, free, -(K[free][:, p_dofs] @ du_p), getattr(model, "symmetric_tangent", False))
                    model.update(dq)
                    model.u[p_dofs // 6, p_dofs % 6] = (lam + step) * p_vals
                ok, it = _newton(model, F, lam + step, free, constrained, opts)
            except LINALG_ERRORS:
                LINALG_FAILURES[0] += 1
                ok, it = False, 0
            iters += it
            if ok and model.commit() is False:   # state recovery refused the step
                ok = False
            if ok:
                lam += step
                dlam = min(2 * step, target - lam) if cuts else dlam
            else:
                _restore(model, snap)
                cuts += 1
                if cuts > opts.max_cutbacks:
                    raise RuntimeError(f"no convergence near lambda={lam + step:.4f}")
                dlam = 0.5 * step
        # the force Newton balanced; re-evaluating after commit would give, for a neural model, the
        # classically recovered stress at the neural displacements instead of the neural force
        f = model.last_f
        history.append({"lam": target, "u": model.u.copy(), "iters": iters, "f": f, "cutbacks": cuts})
        if log:
            extra = f"  probe={model.u[probe[0], probe[1]]:.6g}" if probe else ""
            log(f"  step {s:3d}  lambda={target:.3f}  iters={iters:2d}  cutbacks={cuts}{extra}")
    return history
