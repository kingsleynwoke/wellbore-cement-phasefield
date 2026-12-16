"""Vectorized 2D isoparametric Q1 finite-element solver on a wellbore annulus cross-section
(cement sheath R_i <= r <= R_o + host rock R_o <= r <= R_rock) with:
  - Miehe spectral tension-compression strain decomposition (essential under compressive in-situ stress)
  - AT1 phase-field fracture with exact irreversibility (active-set projected solve)
  - Carrara et al. (2020) cyclic fatigue degradation variable alpha_bar
  - Coupled 2D reactive-transport FEM on the same mesh (two-way crack-transport-healing)

Exploits quarter-annulus symmetry (0 <= theta <= pi/2) with graded mesh refinement around
the radial crack plane (theta = 0) and casing-cement inner wall (r = R_i).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from src.params import ClassHCementParams


# 2x2 Gauss-Legendre quadrature on reference square [-1, 1]^2
_GP = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
_XI, _ETA = np.meshgrid(_GP, _GP, indexing="ij")
XI_G = _XI.ravel()
ETA_G = _ETA.ravel()
W_G = np.ones(4)


@dataclass
class AnnularMesh:
    """Structured Q1 bilinear finite-element mesh on a quarter wellbore annulus."""
    coords: np.ndarray        # (n_nodes, 2) [x, y] in meters
    r: np.ndarray             # (n_nodes,) radial coordinate [m]
    theta: np.ndarray         # (n_nodes,) angular coordinate [rad]
    elems: np.ndarray         # (n_elems, 4) Q1 connectivity (CCW)
    is_cement_elem: np.ndarray  # (n_elems,) bool mask: True in cement sheath, False in host rock
    is_cement_node: np.ndarray  # (n_nodes,) bool mask
    nr_cem: int
    nr_rock: int
    nt: int
    # Boundary node indices
    inner_nodes: np.ndarray   # r = R_i (casing-cement interface)
    outer_nodes: np.ndarray   # r = R_rock (far-field boundary)
    sym_x_nodes: np.ndarray   # theta = 0 (y = 0 symmetry plane, crack plane)
    sym_y_nodes: np.ndarray   # theta = pi/2 (x = 0 symmetry plane)
    # Precomputed Gauss-point shape function arrays: shape (n_elems, 4, 4)
    N_g: np.ndarray           # (4, 4) shape functions [gp, local_node]
    dNdx: np.ndarray          # (n_elems, 4, 4) dN/dx [elem, gp, local_node]
    dNdy: np.ndarray          # (n_elems, 4, 4) dN/dy [elem, gp, local_node]
    detJw: np.ndarray         # (n_elems, 4) det(J) * weight [elem, gp]
    h_min_cem: float          # Minimum element size in crack zone [m]
    h_max_cem: float          # Maximum element size in cement sheath [m]
    # Precomputed sparse sparsity indices for fast assembly
    u_rows: np.ndarray
    u_cols: np.ndarray
    s_rows: np.ndarray
    s_cols: np.ndarray


def build_annular_mesh(
    p: ClassHCementParams,
    nr_cem: int = 36,
    nr_rock: int = 10,
    nt: int = 34,
    theta_grade: float = 2.4,
) -> AnnularMesh:
    """Build a graded quarter-annulus Q1 mesh (0 <= theta <= pi/2) with fine resolution near
    theta = 0 (crack propagation axis, h <= ell/4) and r = R_i (casing-cement interface)."""
    # Mild radial grading in cement (finer near inner casing wall where hoop stress peaks)
    s_cem = np.linspace(0.0, 1.0, nr_cem + 1)
    r_cem = p.R_i + (p.R_o - p.R_i) * (0.72 * s_cem + 0.28 * s_cem**1.35)

    # Geometric radial expansion in host rock
    s_rock = np.linspace(0.0, 1.0, nr_rock + 1)[1:]
    r_rock = p.R_o + (p.R_rock - p.R_o) * (s_rock**1.65)
    r_grid = np.concatenate([r_cem, r_rock])
    nr = len(r_grid) - 1

    # Graded angular grid: fine near theta = 0 (radial crack plane) for h <= ell / 4
    s_t = np.linspace(0.0, 1.0, nt + 1)
    theta_grid = 0.5 * np.pi * (0.12 * s_t + 0.88 * np.power(s_t, theta_grade))

    R_2d, T_2d = np.meshgrid(r_grid, theta_grid, indexing="ij")
    X = R_2d * np.cos(T_2d)
    Y = R_2d * np.sin(T_2d)
    coords = np.column_stack([X.ravel(), Y.ravel()])
    r_flat = R_2d.ravel()
    t_flat = T_2d.ravel()

    # Connectivity (nr * nt elements)
    n_t1 = nt + 1
    i_idx, j_idx = np.meshgrid(np.arange(nr), np.arange(nt), indexing="ij")
    n0 = i_idx * n_t1 + j_idx
    n1 = (i_idx + 1) * n_t1 + j_idx
    n2 = (i_idx + 1) * n_t1 + (j_idx + 1)
    n3 = i_idx * n_t1 + (j_idx + 1)
    elems = np.column_stack([n0.ravel(), n1.ravel(), n2.ravel(), n3.ravel()]).astype(np.int32)

    is_cement_elem = (i_idx < nr_cem).ravel()
    is_cement_node = r_flat <= p.R_o + 1e-12

    inner_nodes = np.arange(0, n_t1, dtype=np.int32)
    outer_nodes = np.arange(nr * n_t1, (nr + 1) * n_t1, dtype=np.int32)
    sym_x_nodes = np.arange(0, (nr + 1) * n_t1, n_t1, dtype=np.int32)
    sym_y_nodes = np.arange(nt, (nr + 1) * n_t1, n_t1, dtype=np.int32)

    # Precompute Q1 shape functions & derivatives at 4 Gauss points
    N_g = np.zeros((4, 4))
    dN_dxi = np.zeros((4, 4))
    dN_deta = np.zeros((4, 4))
    for g in range(4):
        xi, eta = XI_G[g], ETA_G[g]
        N_g[g] = 0.25 * np.array([
            (1 - xi) * (1 - eta),
            (1 + xi) * (1 - eta),
            (1 + xi) * (1 + eta),
            (1 - xi) * (1 + eta),
        ])
        dN_dxi[g] = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        dN_deta[g] = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])

    xe = coords[elems, 0]  # (n_elems, 4)
    ye = coords[elems, 1]  # (n_elems, 4)
    # Jacobian entries: (n_elems, 4_gp)
    J11 = np.einsum("ga,ea->eg", dN_dxi, xe)
    J12 = np.einsum("ga,ea->eg", dN_dxi, ye)
    J21 = np.einsum("ga,ea->eg", dN_deta, xe)
    J22 = np.einsum("ga,ea->eg", dN_deta, ye)
    detJ = J11 * J22 - J12 * J21
    assert np.all(detJ > 0.0), "Inverted element detected in annular mesh!"
    inv_detJ = 1.0 / detJ

    dNdx = (J22[:, :, None] * dN_dxi[None, :, :] - J12[:, :, None] * dN_deta[None, :, :]) * inv_detJ[:, :, None]
    dNdy = (-J21[:, :, None] * dN_dxi[None, :, :] + J11[:, :, None] * dN_deta[None, :, :]) * inv_detJ[:, :, None]
    detJw = detJ * W_G[None, :]

    # Element sizes in cement crack zone
    dr_min = float(np.min(np.diff(r_cem)))
    dt_min = float(p.R_i * np.min(np.diff(theta_grid)))
    h_min_cem = max(dr_min, dt_min)
    h_max_cem = float(max(np.max(np.diff(r_cem)), p.R_o * np.max(np.diff(theta_grid))))

    # Precompute sparse COO indices for vector (2-DOF) and scalar (1-DOF) assembly
    n_elems = elems.shape[0]
    edofs_u = np.empty((n_elems, 8), dtype=np.int32)
    edofs_u[:, 0::2] = 2 * elems
    edofs_u[:, 1::2] = 2 * elems + 1
    u_rows = np.repeat(edofs_u, 8, axis=1).ravel()
    u_cols = np.tile(edofs_u, (1, 8)).ravel()

    s_rows = np.repeat(elems, 4, axis=1).ravel()
    s_cols = np.tile(elems, (1, 4)).ravel()

    return AnnularMesh(
        coords=coords,
        r=r_flat,
        theta=t_flat,
        elems=elems,
        is_cement_elem=is_cement_elem,
        is_cement_node=is_cement_node,
        nr_cem=nr_cem,
        nr_rock=nr_rock,
        nt=nt,
        inner_nodes=inner_nodes,
        outer_nodes=outer_nodes,
        sym_x_nodes=sym_x_nodes,
        sym_y_nodes=sym_y_nodes,
        N_g=N_g,
        dNdx=dNdx,
        dNdy=dNdy,
        detJw=detJw,
        h_min_cem=h_min_cem,
        h_max_cem=h_max_cem,
        u_rows=u_rows,
        u_cols=u_cols,
        s_rows=s_rows,
        s_cols=s_cols,
    )


def _plane_strain_lame(E: np.ndarray, nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plane-strain Lamé parameters (lambda, mu)."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def miehe_spectral_split_2d(
    eps_xx: np.ndarray,
    eps_yy: np.ndarray,
    eps_xy: np.ndarray,
    lam: np.ndarray,
    mu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Miehe et al. (2010) 2D plane-strain spectral tension-compression split.

    Computes positive tensile energy psi_plus, compressive energy psi_minus,
    and positive/negative constitutive stiffness tangent tensors C_plus, C_minus
    (3x3 Voigt: [xx, yy, gamma_xy]) vectorized across all Gauss points.
    """
    tr = eps_xx + eps_yy
    tr_pos = np.maximum(tr, 0.0)
    tr_neg = np.minimum(tr, 0.0)

    # 2x2 symmetric eigenvalues and orientation
    mid = 0.5 * tr
    diff = 0.5 * (eps_xx - eps_yy)
    rad = np.sqrt(diff * diff + eps_xy * eps_xy + 1e-30)
    e1 = mid + rad
    e2 = mid - rad

    e1_pos, e1_neg = np.maximum(e1, 0.0), np.minimum(e1, 0.0)
    e2_pos, e2_neg = np.maximum(e2, 0.0), np.minimum(e2, 0.0)

    psi_plus = 0.5 * lam * tr_pos**2 + mu * (e1_pos**2 + e2_pos**2)
    psi_minus = 0.5 * lam * tr_neg**2 + mu * (e1_neg**2 + e2_neg**2)

    # Eigenvector angle for spectral projectors
    # P1 = n1 (x) n1, P2 = n2 (x) n2 in Voigt form [xx, yy, 2*xy]
    c2 = diff / rad
    s2 = eps_xy / rad
    c = np.sqrt(np.maximum(0.5 * (1.0 + c2), 0.0))
    s = np.sign(s2 + 1e-30) * np.sqrt(np.maximum(0.5 * (1.0 - c2), 0.0))

    # Build positive/negative tangent (secant-consistent Miehe split)
    H_tr = (tr > 0.0).astype(float)
    H1 = (e1 > 0.0).astype(float)
    H2 = (e2 > 0.0).astype(float)

    # Voigt vectors for spectral projectors P1, P2: (e, g, 3)
    p1 = np.stack([c * c, s * s, c * s], axis=-1)
    p2 = np.stack([s * s, c * c, -c * s], axis=-1)
    I_v = np.array([1.0, 1.0, 0.0])

    # Cross-term shear projection weight (Miehe 2010 Eq. 27)
    denom = np.where(np.abs(e1 - e2) > 1e-14, e1 - e2, 1.0)
    ratio_pos = np.where(np.abs(e1 - e2) > 1e-14, (e1_pos - e2_pos) / denom, 0.5 * (H1 + H2))
    # Shear basis vector Q_12 = (n1 (x) n2 + n2 (x) n1) in Voigt [xx, yy, xy] -> [2cs, -2cs, c^2 - s^2]
    q12 = np.stack([2.0 * c * s, -2.0 * c * s, c * c - s * s], axis=-1)

    # Build C_plus (e, g, 3, 3) and C_full (e, g, 3, 3)
    shape = eps_xx.shape
    C_full = np.zeros(shape + (3, 3))
    C_full[..., 0, 0] = lam + 2.0 * mu
    C_full[..., 1, 1] = lam + 2.0 * mu
    C_full[..., 0, 1] = lam
    C_full[..., 1, 0] = lam
    C_full[..., 2, 2] = mu

    # Positive tangent C_plus
    II = np.einsum("i,j->ij", I_v, I_v)
    P11 = np.einsum("...i,...j->...ij", p1, p1)
    P22 = np.einsum("...i,...j->...ij", p2, p2)
    Q12 = np.einsum("...i,...j->...ij", q12, q12)

    # Note: engineering shear gamma_xy = 2*eps_xy -> Q12 has factor 0.5 on shear-shear in strain energy
    # Verify: for H_tr=H1=H2=1, C_plus == C_full identically!
    # Check: (P11 + P22) + 0.5*Q12 = diag(1, 1, 0.5) in [xx, yy, gamma_xy]?
    # Wait: p1=[c^2, s^2, cs], so p1_2^2 + p2_2^2 = 2 c^2 s^2; 0.5*q12_2^2 = 0.5*(c^2-s^2)^2 = 0.5 - 2 c^2 s^2
    # Wait: (P11 + P22)[2,2] = 2 c^2 s^2; 0.5*Q12[2,2] = 0.5*(c^2-s^2)^2 -> sum = 0.5. Multiply by 2*mu -> mu!
    # Check [0,0]: c^4 + s^4 + 0.5*(4 c^2 s^2) = (c^2+s^2)^2 = 1. Multiply by 2*mu -> 2*mu!
    # Check [0,1]: c^2 s^2 + c^2 s^2 + 0.5*(-4 c^2 s^2) = 0!
    # Check [0,2]: c^3 s - s^3 c + 0.5*(2cs)(c^2-s^2)? Wait: p1_0*p1_2 + p2_0*p2_2 = c^3 s - s^3 c = cs(c^2-s^2);
    # while q12_0*q12_2 = 2cs(c^2-s^2), so with -0.5 it cancels? Let's check sign of q12!
    # For symmetric projector: in engineering Voigt, B = [d/dx, 0; 0, d/dy; d/dy, d/dx], so strain = [exx, eyy, 2*exy].
    # Correct Voigt dual of tensor P1 = n1 (x) n1 is [n1x^2, n1y^2, n1x*n1y] (because sigma:eps = sxx exx + syy eyy + sxy (2 exy)).
    # And for Q = (n1 (x) n2 + n2 (x) n1)/sqrt(2), its Voigt vector is [sqrt(2) n1x n2x, sqrt(2) n1y n2y, (n1x n2y + n1y n2x)/sqrt(2)]
    # Here n1=(c, s), n2=(-s, c) => n1x n2x = -cs, n1y n2y = +cs, n1x n2y + n1y n2x = c^2 - s^2.
    # Let's check: q = [-cs, +cs, 0.5*(c^2-s^2)] * sqrt(2) => q*q^T * 2*mu:
    # [0,0]: 2 c^2 s^2 -> + (c^4 + s^4) = 1 -> *2mu = 2mu. EXACT!
    # [0,1]: -2 c^2 s^2 -> + (2 c^2 s^2) = 0 -> *2mu = 0. EXACT!
    # [0,2]: -cs(c^2-s^2) -> + (c^3 s - s^3 c) = 0! EXACT!
    # [2,2]: 0.5*(c^2-s^2)^2 -> + 2 c^2 s^2 = 0.5 -> *2mu = mu! EXACT!
    q_voigt = np.stack([-c * s, c * s, 0.5 * (c * c - s * s)], axis=-1)
    Q_mat = 2.0 * np.einsum("...i,...j->...ij", q_voigt, q_voigt)

    C_plus = (
        (lam * H_tr)[..., None, None] * II
        + 2.0 * mu[..., None, None] * (
            H1[..., None, None] * P11
            + H2[..., None, None] * P22
            + ratio_pos[..., None, None] * Q_mat
        )
    )
    C_minus = C_full - C_plus

    # Exact stress consistency check: sigma_plus = C_plus : eps_el, sigma_minus = C_minus : eps_el
    return psi_plus, psi_minus, C_plus, C_minus, C_full


def assemble_boundary_tractions(
    mesh: AnnularMesh,
    P_inner: float,
    sigma_H: float,
    sigma_h: float,
) -> np.ndarray:
    """Assemble consistent 1D Q1 boundary load vector F_ext (2*n_nodes,) for:
      - Internal radial casing pressure P_inner on r = R_i (outward radial push +P_inner * e_r)
      - Anisotropic far-field compressive stresses (-sigma_H along x, -sigma_h along y) on r = R_rock.
    """
    n_nodes = mesh.coords.shape[0]
    F = np.zeros(2 * n_nodes)

    # 1) Inner casing boundary (r = R_i): traction t = +P_inner * (cos(theta), sin(theta))
    inn = mesh.inner_nodes
    for k in range(len(inn) - 1):
        i0, i1 = inn[k], inn[k + 1]
        x0, y0 = mesh.coords[i0]
        x1, y1 = mesh.coords[i1]
        ds = np.hypot(x1 - x0, y1 - y0)
        # Outward normal from hole into cement is +r_hat
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        rm = np.hypot(xm, ym)
        tx = P_inner * (xm / rm)
        ty = P_inner * (ym / rm)
        F[2 * i0] += 0.5 * ds * tx
        F[2 * i0 + 1] += 0.5 * ds * ty
        F[2 * i1] += 0.5 * ds * tx
        F[2 * i1 + 1] += 0.5 * ds * ty

    # 2) Outer host-rock boundary (r = R_rock): far-field compressive stress tensor
    # sigma_inf = diag(-sigma_H, -sigma_h) => traction t = sigma_inf * n_out
    out = mesh.outer_nodes
    for k in range(len(out) - 1):
        i0, i1 = out[k], out[k + 1]
        x0, y0 = mesh.coords[i0]
        x1, y1 = mesh.coords[i1]
        ds = np.hypot(x1 - x0, y1 - y0)
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        rm = np.hypot(xm, ym)
        nx_o, ny_o = xm / rm, ym / rm
        tx = -sigma_H * nx_o
        ty = -sigma_h * ny_o
        F[2 * i0] += 0.5 * ds * tx
        F[2 * i0 + 1] += 0.5 * ds * ty
        F[2 * i1] += 0.5 * ds * tx
        F[2 * i1 + 1] += 0.5 * ds * ty

    return F


def solve_mechanics_step(
    mesh: AnnularMesh,
    d_node: np.ndarray,
    E_node: np.ndarray,
    nu_node: np.ndarray,
    eps_chem_node: np.ndarray,
    P_inner: float,
    p: ClassHCementParams,
    u_init: np.ndarray | None = None,
    max_newton: int = 8,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 2D nonlinear mechanics (Miehe spectral split + chemical eigenstrain + far-field stress)
    for displacement u (2*n_nodes,).

    Returns (u, psi_plus_gp, sigma_theta_cem_max, radial_strain_gp).
    """
    n_nodes = mesh.coords.shape[0]
    n_elems = mesh.elems.shape[0]
    u = np.zeros(2 * n_nodes) if u_init is None else u_init.copy()

    # Interpolate nodal fields to Gauss points: (n_elems, 4_gp)
    d_gp = np.einsum("ga,ea->eg", mesh.N_g, d_node[mesh.elems])
    E_gp = np.einsum("ga,ea->eg", mesh.N_g, E_node[mesh.elems])
    nu_gp = np.einsum("ga,ea->eg", mesh.N_g, nu_node[mesh.elems])
    ec_gp = np.einsum("ga,ea->eg", mesh.N_g, eps_chem_node[mesh.elems])
    # Zero chemical eigenstrain in host rock
    ec_gp[~mesh.is_cement_elem, :] = 0.0
    d_gp[~mesh.is_cement_elem, :] = 0.0

    lam_gp, mu_gp = _plane_strain_lame(E_gp, nu_gp)
    g_gp = (1.0 - d_gp) ** 2 + p.k_res

    F_ext = assemble_boundary_tractions(mesh, P_inner, p.sigma_H, p.sigma_h)

    # Symmetry Dirichlet DOFs: u_y = 0 on theta = 0 (y=0); u_x = 0 on theta = pi/2 (x=0)
    fixed_dofs = np.concatenate([2 * mesh.sym_x_nodes + 1, 2 * mesh.sym_y_nodes])
    free_mask = np.ones(2 * n_nodes, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.where(free_mask)[0]

    # Precompute element B matrices: shape (n_elems, 4_gp, 3, 8)
    B = np.zeros((n_elems, 4, 3, 8))
    B[:, :, 0, 0::2] = mesh.dNdx
    B[:, :, 1, 1::2] = mesh.dNdy
    B[:, :, 2, 0::2] = mesh.dNdy
    B[:, :, 2, 1::2] = mesh.dNdx

    edofs = np.empty((n_elems, 8), dtype=np.int32)
    edofs[:, 0::2] = 2 * mesh.elems
    edofs[:, 1::2] = 2 * mesh.elems + 1

    # Plane-strain chemical eigenstrain vector in Voigt: eps_chem_2d = (1 + nu) * eps_chem_linear * [1, 1, 0]
    ec_2d = (1.0 + nu_gp) * ec_gp

    for it in range(max_newton):
        ue = u[edofs]  # (n_elems, 8)
        eps_tot = np.einsum("egij,ej->egi", B, ue)  # (n_elems, 4, 3)
        eps_xx = eps_tot[:, :, 0] - ec_2d
        eps_yy = eps_tot[:, :, 1] - ec_2d
        eps_xy = 0.5 * eps_tot[:, :, 2]

        psi_plus, _, C_plus, C_minus, _ = miehe_spectral_split_2d(eps_xx, eps_yy, eps_xy, lam_gp, mu_gp)
        C_deg = g_gp[:, :, None, None] * C_plus + C_minus

        eps_el_v = np.stack([eps_xx, eps_yy, eps_tot[:, :, 2]], axis=-1)
        sig_v = np.einsum("egij,egj->egi", C_deg, eps_el_v)

        # Internal force vector and tangent stiffness
        f_int_e = np.einsum("egji,egj,eg->ei", B, sig_v, mesh.detJw)
        F_int = np.bincount(edofs.ravel(), weights=f_int_e.ravel(), minlength=2 * n_nodes)
        res = F_ext - F_int
        res[fixed_dofs] = 0.0

        norm_ref = max(float(np.linalg.norm(F_ext[free_dofs])), 1.0)
        rel_res = float(np.linalg.norm(res[free_dofs])) / norm_ref
        if it > 0 and rel_res < tol:
            break

        # Tangent stiffness K_e = sum_g B^T C_deg B detJw
        Ke = np.einsum("egki,egkl,eglj,eg->eij", B, C_deg, B, mesh.detJw)
        K = coo_matrix((Ke.ravel(), (mesh.u_rows, mesh.u_cols)), shape=(2 * n_nodes, 2 * n_nodes)).tocsr()
        du_free = spsolve(K[free_dofs][:, free_dofs], res[free_dofs])
        u[free_dofs] += du_free
        u[fixed_dofs] = 0.0

    # Re-evaluate final strain energy and maximum hoop stress in cement sheath
    ue = u[edofs]
    eps_tot = np.einsum("egij,ej->egi", B, ue)
    eps_xx = eps_tot[:, :, 0] - ec_2d
    eps_yy = eps_tot[:, :, 1] - ec_2d
    eps_xy = 0.5 * eps_tot[:, :, 2]
    psi_plus, _, C_plus, C_minus, _ = miehe_spectral_split_2d(eps_xx, eps_yy, eps_xy, lam_gp, mu_gp)
    C_deg = g_gp[:, :, None, None] * C_plus + C_minus
    eps_el_v = np.stack([eps_xx, eps_yy, eps_tot[:, :, 2]], axis=-1)
    sig_v = np.einsum("egij,egj->egi", C_deg, eps_el_v)

    # Compute hoop stress sigma_theta at cement Gauss points
    xe_gp = np.einsum("ga,ea->eg", mesh.N_g, mesh.coords[mesh.elems, 0])
    ye_gp = np.einsum("ga,ea->eg", mesh.N_g, mesh.coords[mesh.elems, 1])
    th_gp = np.arctan2(ye_gp, xe_gp)
    s_t, c_t = np.sin(th_gp), np.cos(th_gp)
    sig_th = (
        sig_v[:, :, 0] * s_t**2
        + sig_v[:, :, 1] * c_t**2
        - 2.0 * sig_v[:, :, 2] * s_t * c_t
    )
    sigma_theta_max = float(np.max(sig_th[mesh.is_cement_elem]))
    return u, psi_plus, sigma_theta_max, sig_th


def solve_phasefield_at1_step(
    mesh: AnnularMesh,
    H_gp: np.ndarray,
    Gc_eff_node: np.ndarray,
    d_prev: np.ndarray,
    p: ClassHCementParams,
    d_notch_nodes: np.ndarray | None = None,
    max_active_iter: int = 12,
) -> np.ndarray:
    """Solve AT1 phase-field variational inequality on the cement sheath with strict irreversibility:
        d_prev <= d <= 1  in cement,   d = 0  in intact host rock.

    AT1 energy functional:
        E_frac(d) = int [ (1 - d)^2 H + (3 G_c / (8 ell)) * (d + ell^2 |grad d|^2) ] dOmega
    Euler-Lagrange KKT optimality:
        (2 H) d - div( (3 G_c ell / 4) grad d ) >= 2 H - (3 G_c / (8 ell))
    Solved via exact primal-dual active-set iteration.
    """
    n_nodes = mesh.coords.shape[0]
    ell = p.ell
    Gc_gp = np.einsum("ga,ea->eg", mesh.N_g, Gc_eff_node[mesh.elems])

    # Restrict fracture strictly to cement elements
    cem_mask = mesh.is_cement_elem[:, None]
    H_cem = np.where(cem_mask, H_gp, 0.0)
    Gc_cem = np.where(cem_mask, Gc_gp, p.G_c0)

    # Assemble linear system A_pf * d = b_pf
    # Matrix: int [ 2 H N_i N_j + (3 Gc ell / 4) grad N_i . grad N_j ] dOmega
    # RHS:    int [ (2 H - 3 Gc / (8 ell)) N_i ] dOmega
    w_mass = 2.0 * H_cem * mesh.detJw
    w_stiff = (0.75 * Gc_cem * ell) * mesh.detJw
    w_rhs = (2.0 * H_cem - 0.375 * Gc_cem / ell) * mesh.detJw

    # Element matrices (n_elems, 4, 4)
    M_e = np.einsum("ga,gb,eg->eab", mesh.N_g, mesh.N_g, w_mass)
    K_e = np.einsum("ega,egb,eg->eab", mesh.dNdx, mesh.dNdx, w_stiff) + np.einsum(
        "ega,egb,eg->eab", mesh.dNdy, mesh.dNdy, w_stiff
    )
    A_e = M_e + K_e
    # Zero contribution from rock elements (rock nodes pinned to d = 0)
    A_e[~mesh.is_cement_elem] = 0.0

    b_e = np.einsum("ga,eg->ea", mesh.N_g, w_rhs)
    b_e[~mesh.is_cement_elem] = 0.0

    A_mat = coo_matrix((A_e.ravel(), (mesh.s_rows, mesh.s_cols)), shape=(n_nodes, n_nodes)).tocsr()
    b_vec = np.bincount(mesh.elems.ravel(), weights=b_e.ravel(), minlength=n_nodes)

    # Bounds: lb = d_prev in cement (and 1.0 at initial starter flaw), ub = 1.0 in cement, 0 in rock
    lb = np.clip(d_prev.copy(), 0.0, 1.0)
    ub = np.where(mesh.is_cement_node, 1.0, 0.0)
    # Keep rock-interface nodes free to crack only if inside cement; strictly rock nodes pinned at 0
    lb[~mesh.is_cement_node] = 0.0
    if d_notch_nodes is not None and len(d_notch_nodes) > 0:
        lb[d_notch_nodes] = 1.0

    d = np.clip(d_prev.copy(), lb, ub)
    # Primal-dual active-set loop for box-constrained quadratic minimization
    active_lb = (~mesh.is_cement_node) | (d <= lb + 1e-9)
    active_ub = (mesh.is_cement_node) & (d >= ub - 1e-9) & (~active_lb)
    if d_notch_nodes is not None and len(d_notch_nodes) > 0:
        active_ub[d_notch_nodes] = True
        active_lb[d_notch_nodes] = False

    for _ in range(max_active_iter):
        fixed = active_lb | active_ub
        free = ~fixed
        d_new = d.copy()
        d_new[active_lb] = lb[active_lb]
        d_new[active_ub] = ub[active_ub]

        if np.any(free):
            rhs_free = b_vec[free] - A_mat[free][:, fixed] @ d_new[fixed]
            A_ff = A_mat[free][:, free]
            d_new[free] = spsolve(A_ff, rhs_free)

        # Compute Lagrange multiplier lam_dual = A * d_new - b
        lam_dual = A_mat @ d_new - b_vec

        new_lb = (~mesh.is_cement_node) | (d_new < lb - 1e-9) | (active_lb & (lam_dual > 1e-9))
        new_ub = (mesh.is_cement_node) & (~new_lb) & ((d_new > ub + 1e-9) | (active_ub & (lam_dual < -1e-9)))
        if d_notch_nodes is not None and len(d_notch_nodes) > 0:
            new_ub[d_notch_nodes] = True
            new_lb[d_notch_nodes] = False

        d = np.clip(d_new, lb, ub)
        if np.array_equal(new_lb, active_lb) and np.array_equal(new_ub, active_ub):
            break
        active_lb, active_ub = new_lb, new_ub

    return np.clip(d, lb, ub)


def solve_transport_2d_step(
    mesh: AnnularMesh,
    c_prev: np.ndarray,
    phi_node: np.ndarray,
    D_eff_node: np.ndarray,
    lin_sink_node: np.ndarray,
    dt: float,
    c_bc_inner: float,
) -> np.ndarray:
    """Implicit backward-Euler 2D Q1 finite-element reactive-transport step on the cement sheath.
    Dirichlet c = c_bc_inner at casing-cement annulus wall (r = R_i); zero-flux elsewhere."""
    n_nodes = mesh.coords.shape[0]
    cem_elems = mesh.is_cement_elem

    phi_gp = np.einsum("ga,ea->eg", mesh.N_g, phi_node[mesh.elems])
    D_gp = np.einsum("ga,ea->eg", mesh.N_g, D_eff_node[mesh.elems])
    sink_gp = np.einsum("ga,ea->eg", mesh.N_g, lin_sink_node[mesh.elems])
    c_prev_gp = np.einsum("ga,ea->eg", mesh.N_g, c_prev[mesh.elems])

    w_m = (phi_gp / dt + sink_gp) * mesh.detJw
    w_k = D_gp * mesh.detJw
    w_r = (phi_gp / dt) * c_prev_gp * mesh.detJw

    M_e = np.einsum("ga,gb,eg->eab", mesh.N_g, mesh.N_g, w_m)
    K_e = np.einsum("ega,egb,eg->eab", mesh.dNdx, mesh.dNdx, w_k) + np.einsum(
        "ega,egb,eg->eab", mesh.dNdy, mesh.dNdy, w_k
    )
    A_e = M_e + K_e
    A_e[~cem_elems] = 0.0
    b_e = np.einsum("ga,eg->ea", mesh.N_g, w_r)
    b_e[~cem_elems] = 0.0

    A_mat = coo_matrix((A_e.ravel(), (mesh.s_rows, mesh.s_cols)), shape=(n_nodes, n_nodes)).tocsr()
    b_vec = np.bincount(mesh.elems.ravel(), weights=b_e.ravel(), minlength=n_nodes)

    fixed = (~mesh.is_cement_node).copy()
    fixed[mesh.inner_nodes] = True
    free = ~fixed

    c_new = np.zeros(n_nodes)
    c_new[mesh.inner_nodes] = c_bc_inner
    if np.any(free):
        rhs_f = b_vec[free] - A_mat[free][:, fixed] @ c_new[fixed]
        c_new[free] = spsolve(A_mat[free][:, free], rhs_f)

    return np.clip(c_new, 0.0, c_bc_inner)
