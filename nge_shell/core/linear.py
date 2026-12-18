"""Linear static solve for quad shell meshes (6 DOF/node), sparse assembly."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def assemble(nodes, quads, element):
    ndof = 6 * len(nodes)
    rows, cols, vals = [], [], []
    for conn in quads:
        Ke = element.stiffness(nodes[conn])
        dofs = (6 * conn[:, None] + np.arange(6)).ravel()
        rows.append(np.repeat(dofs, 24))
        cols.append(np.tile(dofs, 24))
        vals.append(Ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof))
    return K


def solve(K, f, fixed_dofs):
    """Homogeneous Dirichlet on fixed_dofs; returns full displacement vector."""
    ndof = K.shape[0]
    free = np.setdiff1d(np.arange(ndof), np.asarray(fixed_dofs, int))
    u = np.zeros(ndof)
    from .nonlinear import linsolve
    u[free] = linsolve(K[free][:, free], f[free])
    return u
