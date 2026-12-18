"""Four-node shell element modelled on Abaqus S4 (linear, small strain).

6 DOF per node in global axes: [ux, uy, uz, rx, ry, rz].

Built in a flat element frame on the mean plane of the four nodes:
  membrane : bilinear Q4, 2x2 Gauss, optional incompatible modes (statically condensed)
  bending  : Reissner-Mindlin rotations, 2x2 Gauss
  shear    : MITC4 assumed transverse shear (Bathe-Dvorkin), 2x2 Gauss
  drilling : nodal penalty on (rz - in-plane rotation of the membrane field)

The shear and drilling stiffness scalings were fitted against Abaqus S4 element
matrices (verification/s4_single_element); they are empirical, not documented.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_G = 1.0 / np.sqrt(3.0)
GAUSS_2x2 = [(-_G, -_G), (_G, -_G), (_G, _G), (-_G, _G)]
NODE_XI = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def shape_q4(xi, eta):
    N = 0.25 * (1 + NODE_XI[:, 0] * xi) * (1 + NODE_XI[:, 1] * eta)
    dN = np.empty((2, 4))
    dN[0] = 0.25 * NODE_XI[:, 0] * (1 + NODE_XI[:, 1] * eta)
    dN[1] = 0.25 * NODE_XI[:, 1] * (1 + NODE_XI[:, 0] * xi)
    return N, dN  # dN rows: d/dxi, d/deta


def element_frame(Xe):
    """Local frame on the mean plane. Returns R (rows e1,e2,e3), centre, local xy (4,2)
    and the out-of-plane offsets h (4,) of a warped element."""
    Xc = Xe.mean(axis=0)
    e3 = np.cross(Xe[2] - Xe[0], Xe[3] - Xe[1])
    e3 /= np.linalg.norm(e3)
    a = 0.5 * (Xe[1] + Xe[2]) - 0.5 * (Xe[0] + Xe[3])
    e1 = a - a.dot(e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    R = np.vstack([e1, e2, e3])
    xl = (Xe - Xc) @ R.T
    return R, Xc, xl[:, :2], xl[:, 2]


@dataclass
class ShellS4:
    E: float
    nu: float
    thickness: float
    kappa: float = 5.0 / 6.0
    membrane: str = "im"          # "q4" | "im"
    shear: str = "mitc4"          # "mitc4" | "full" | "reduced" | "mix_mitc4" | "mix_full"
    shear_slenderness: float = 0.25e-4  # xi in K_ts / (1 + xi * A / t^2); fitted to S4
    drill_factor: float = 1.0 / 6.0  # alpha = f * G t * t^2 / (t^2 + 0.1 A); fitted

    dofs_per_node: int = 6
    nnodes: int = 4

    # ---- constitutive -------------------------------------------------------
    def _D(self):
        E, nu, t = self.E, self.nu, self.thickness
        D0 = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
        return E * t * D0, E * t**3 / 12.0 * D0, self.E / (2 * (1 + nu))

    # ---- local stiffness, DOFs per node [u, v, w, tx, ty, tz] ---------------
    def local_stiffness(self, xy):
        t = self.thickness
        Dm, Db, G = self._D()
        K = np.zeros((24, 24))
        iu = np.arange(4) * 6

        # Jacobians at Gauss points
        gp = []
        for xi, eta in GAUSS_2x2:
            N, dN = shape_q4(xi, eta)
            J = dN @ xy
            detJ = np.linalg.det(J)
            if detJ <= 0:
                raise ValueError("non-positive Jacobian: check node ordering")
            dNx = np.linalg.solve(J, dN)
            gp.append((xi, eta, N, dN, J, detJ, dNx))
        A = sum(g[5] for g in gp)

        # membrane (+ incompatible modes, Taylor QM6 with J0 correction)
        Kuu = np.zeros((8, 8))
        Kua = np.zeros((8, 4))
        Kaa = np.zeros((4, 4))
        _, dN0 = shape_q4(0.0, 0.0)
        J0 = dN0 @ xy
        detJ0 = np.linalg.det(J0)
        for xi, eta, N, dN, J, detJ, dNx in gp:
            Bm = np.zeros((3, 8))
            Bm[0, 0::2] = dNx[0]
            Bm[1, 1::2] = dNx[1]
            Bm[2, 0::2] = dNx[1]
            Bm[2, 1::2] = dNx[0]
            Kuu += Bm.T @ Dm @ Bm * detJ
            if self.membrane == "im":
                # modes (1-xi^2), (1-eta^2) in u and v; derivatives via J0
                dP = np.array([[-2 * xi, 0.0], [0.0, -2 * eta]])  # d/dxi, d/deta of the two modes
                dPx = (detJ0 / detJ) * np.linalg.solve(J0, dP)
                Ba = np.zeros((3, 4))
                Ba[0, 0:2] = dPx[0]
                Ba[1, 2:4] = dPx[1]
                Ba[2, 0:2] = dPx[1]
                Ba[2, 2:4] = dPx[0]
                Kua += Bm.T @ Dm @ Ba * detJ
                Kaa += Ba.T @ Dm @ Ba * detJ
        if self.membrane == "im":
            Kuu -= Kua @ np.linalg.solve(Kaa, Kua.T)
        mdofs = np.ravel(np.column_stack([iu, iu + 1]))
        K[np.ix_(mdofs, mdofs)] += Kuu

        # bending: kx = d(ty)/dx, ky = -d(tx)/dy, kxy = d(ty)/dy - d(tx)/dx
        bdofs = np.ravel(np.column_stack([iu + 2, iu + 3, iu + 4]))  # w, tx, ty
        Kb = np.zeros((12, 12))
        for xi, eta, N, dN, J, detJ, dNx in gp:
            Bb = np.zeros((3, 12))
            Bb[0, 2::3] = dNx[0]
            Bb[1, 1::3] = -dNx[1]
            Bb[2, 2::3] = dNx[1]
            Bb[2, 1::3] = -dNx[0]
            Kb += Bb.T @ Db @ Bb * detJ

        # MITC4 transverse shear: covariant strains tied at edge midpoints
        # gamma_xz = dw/dx + ty, gamma_yz = dw/dy - tx
        def cov_row(xi, eta, which):
            N, dN = shape_q4(xi, eta)
            J = dN @ xy
            row = np.zeros(12)
            g = J[which]  # covariant base vector (dx/dxi or dx/deta)
            row[0::3] = dN[which]                 # dw/dxi_which
            row[1::3] = -N * g[1]                 # -tx * dy/dxi
            row[2::3] = N * g[0]                  #  ty * dx/dxi
            return row
        gA = cov_row(0.0, -1.0, 0)  # xi-strain, edge eta=-1
        gC = cov_row(0.0, 1.0, 0)   # xi-strain, edge eta=+1
        gB = cov_row(1.0, 0.0, 1)   # eta-strain, edge xi=+1
        gD = cov_row(-1.0, 0.0, 1)  # eta-strain, edge xi=-1
        ks = self.kappa * G * t / (1.0 + self.shear_slenderness * A / t**2)
        Ds = ks * np.eye(2)

        def shear_K(kind):
            Ks = np.zeros((12, 12))
            if kind == "reduced":
                pts = [(0.0, 0.0, 4.0)]
            else:
                pts = [(xi, eta, 1.0) for xi, eta in GAUSS_2x2]
            for xi, eta, w in pts:
                N, dN = shape_q4(xi, eta)
                J = dN @ xy
                if kind == "mitc4":
                    Bcov = np.vstack([0.5 * (1 - eta) * gA + 0.5 * (1 + eta) * gC,
                                      0.5 * (1 - xi) * gD + 0.5 * (1 + xi) * gB])
                else:
                    Bcov = np.vstack([cov_row(xi, eta, 0), cov_row(xi, eta, 1)])
                Bs = np.linalg.solve(J, Bcov)  # covariant -> cartesian
                Ks += Bs.T @ Ds @ Bs * np.linalg.det(J) * w
            return Ks

        if self.shear.startswith("mix_"):
            Kb += 0.5 * (shear_K(self.shear[4:]) + shear_K("reduced"))
        else:
            Kb += shear_K(self.shear)
        K[np.ix_(bdofs, bdofs)] += Kb

        # drilling penalty, nodal (Lobatto) quadrature: (tz_i - omega_i), omega = (dv/dx - du/dy)/2
        alpha = self.drill_factor * G * t * t**2 / (t**2 + 0.1 * A)
        for a in range(4):
            N, dN = shape_q4(*NODE_XI[a])
            J = dN @ xy
            dNx = np.linalg.solve(J, dN)
            r = np.zeros(24)
            r[iu + 1] = 0.5 * dNx[0]
            r[iu] = -0.5 * dNx[1]
            r[iu[a] + 5] -= 1.0
            K += alpha * np.linalg.det(J) * np.outer(r, r)
        return K

    warping_correction: bool = True

    def section_stresses(self, Xe, ue, zs):
        """In-plane stresses [sxx, syy, sxy] in the element frame at the 2x2 Gauss points
        for each through-thickness coordinate z in zs. Returns (4, len(zs), 3)."""
        T = self._transform(np.asarray(Xe, float))
        _, _, xy, _ = element_frame(np.asarray(Xe, float))
        ul = (T @ np.asarray(ue, float)).reshape(4, 6)
        E, nu = self.E, self.nu
        Q = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        _, dN0 = shape_q4(0.0, 0.0)
        J0 = dN0 @ xy
        detJ0 = np.linalg.det(J0)
        um = ul[:, :2].ravel()
        rows = []
        Kua = np.zeros((8, 4))
        Kaa = np.zeros((4, 4))
        for xi, eta in GAUSS_2x2:
            N, dN = shape_q4(xi, eta)
            J = dN @ xy
            detJ = np.linalg.det(J)
            dNx = np.linalg.solve(J, dN)
            Bm = np.zeros((3, 8))
            Bm[0, 0::2] = dNx[0]
            Bm[1, 1::2] = dNx[1]
            Bm[2, 0::2] = dNx[1]
            Bm[2, 1::2] = dNx[0]
            dPx = (detJ0 / detJ) * np.linalg.solve(J0, np.array([[-2 * xi, 0.0], [0.0, -2 * eta]]))
            Ba = np.zeros((3, 4))
            Ba[0, 0:2] = dPx[0]
            Ba[1, 2:4] = dPx[1]
            Ba[2, 0:2] = dPx[1]
            Ba[2, 2:4] = dPx[0]
            if self.membrane != "im":
                Ba[:] = 0.0
            Kua += Bm.T @ Q @ Ba * detJ
            Kaa += Ba.T @ Q @ Ba * detJ
            kap = np.array([dNx[0] @ ul[:, 4], -dNx[1] @ ul[:, 3], dNx[1] @ ul[:, 4] - dNx[0] @ ul[:, 3]])
            rows.append((Bm, Ba, kap))
        alpha = -np.linalg.solve(Kaa, Kua.T @ um) if self.membrane == "im" else np.zeros(4)
        out = np.empty((4, len(zs), 3))
        for g, (Bm, Ba, kap) in enumerate(rows):
            em = Bm @ um + Ba @ alpha
            for k, z in enumerate(zs):
                out[g, k] = Q @ (em + z * kap)
        return out

    def _transform(self, Xe):
        R, _, _, h = element_frame(Xe)
        T = np.kron(np.eye(8), R)
        if self.warping_correction:
            W = np.eye(24)
            for a in range(4):
                W[6 * a + 0, 6 * a + 4] = -h[a]
                W[6 * a + 1, 6 * a + 3] = h[a]
            T = W @ T
        return T

    def stiffness(self, Xe):
        """Global 24x24 stiffness for nodal coordinates Xe (4,3)."""
        R, _, xy, h = element_frame(np.asarray(Xe, float))
        Kl = self.local_stiffness(xy)
        T = np.kron(np.eye(8), R)  # 8 blocks of 3 (translations, rotations per node)
        if self.warping_correction:
            # rigid link from each node to its projection on the mean plane (offset -h e3):
            # u_p = u + theta x (-h e3)  ->  u_p = u - h*ty,  v_p = v + h*tx
            W = np.eye(24)
            for a in range(4):
                W[6 * a + 0, 6 * a + 4] = -h[a]
                W[6 * a + 1, 6 * a + 3] = h[a]
            T = W @ T
        return T.T @ Kl @ T
