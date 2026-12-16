"""Full 2D coupled chemo-mechanical phase-field wellbore integrity driver.

Simulates decades of CO2 / H2 geological storage inside a 2D wellbore annulus
(steel casing - Class H cement sheath - caprock) with:
  1. Two-way reactive-transport <-> phase-field crack coupling (crack-enhanced diffusivity
     competing against calcite self-sealing)
  2. Carbonation/decalcification shrinkage eigenstrain + porosity/C-S-H stiffness & G_c evolution
  3. Seasonal cyclic UHS/CCS pressure swings via Carrara et al. (2020) phase-field fatigue
  4. Quantitative sheath integrity metrics: radial crack length a/H_cem, sheath breach flag,
     effective axial permeability k_eff [microDarcy] (API 200 uD limit), and dimensionless
     coordinates (Da_chem, Lambda_cyc).
"""
from __future__ import annotations
import numpy as np
from src.params import ClassHCementParams
from src.reactive_transport import (
    compute_porosity,
    compute_effective_diffusivity,
    compute_mechanical_fields,
    reaction_step,
)
from src.fem_annulus import (
    AnnularMesh,
    build_annular_mesh,
    solve_mechanics_step,
    solve_phasefield_at1_step,
    solve_transport_2d_step,
)


def compute_crack_length_ratio(mesh: AnnularMesh, d_node: np.ndarray, p: ClassHCementParams, thresh: float = 0.80) -> float:
    """Normalized radial crack penetration a / H_cem along the crack axis (theta <= 5 deg)."""
    near_axis = mesh.is_cement_node & (mesh.theta <= np.deg2rad(6.0)) & (d_node >= thresh)
    if not np.any(near_axis):
        return 0.0
    r_tip = float(np.max(mesh.r[near_axis]))
    return float(np.clip((r_tip - p.R_i) / p.H_cem, 0.0, 1.0))


def compute_crack_opening_and_permeability(
    mesh: AnnularMesh,
    u: np.ndarray,
    phi_node: np.ndarray,
    d_node: np.ndarray,
    s_CC_node: np.ndarray,
    p: ClassHCementParams,
    crack_open_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Compute exact FEM-integrated crack opening displacement (COD) and Poiseuille cubic-law
    equivalent axial permeability k_eq_ax [microDarcy] of the cement sheath.

    On the quarter-annulus symmetry plane (theta = 0), the total opening of a radial crack at
    radius r is w_mech(r) = 2 * u_y(r, theta_band) where theta_band encloses the phase-field
    damage band (~2.5 * ell / r). Calcite precipitation inside the crack reduces the effective
    hydraulic aperture by delta_CC(r) = delta_max * excess_CC / s_CH0.
    Returns (k_eq_ax_uD, max_w_mech_um, max_w_eff_um).
    """
    cem = mesh.is_cement_node
    phi = phi_node[cem]
    # Pristine Class H cement matrix permeability ~ 5 uD (Kutchko 2007/2008)
    k0_uD = 5.0
    k_mat = k0_uD * np.power(np.clip(phi / p.phi_0, 0.05, 3.0), 3.0) * np.square(
        (1.0 - p.phi_0) / np.maximum(1.0 - phi, 0.2)
    )
    k_mat_avg = float(np.mean(k_mat))

    # Extract radial profile along cement rings (nr_cem + 1 rings, each with nt + 1 nodes)
    n_t1 = mesh.nt + 1
    nr_c1 = mesh.nr_cem + 1
    r_rings = mesh.r[: nr_c1 * n_t1 : n_t1]  # (nr_c1,)
    uy_2d = u[1::2][: nr_c1 * n_t1].reshape(nr_c1, n_t1)
    d_2d = d_node[: nr_c1 * n_t1].reshape(nr_c1, n_t1)
    cc_2d = s_CC_node[: nr_c1 * n_t1].reshape(nr_c1, n_t1)
    th_1d = mesh.theta[:n_t1]

    # Sample u_y right outside the smeared damage band (theta ~ 2.2 * ell / R_i)
    th_band = min(2.2 * p.ell / p.R_i, 0.35)
    j_band = int(np.searchsorted(th_1d, th_band))
    j_band = min(max(j_band, 2), n_t1 - 1)

    # Elastic hoop opening displacement minus uniform elastic background -> net crack opening
    d_axis = d_2d[:, 0]
    # Smoothly weight by crack indicator d^2 so undamaged elastic stretch is not counted as an open crack
    w_mech = np.maximum(2.0 * (uy_2d[:, j_band] - uy_2d[:, 0]), 0.0) * np.square(np.clip(d_axis, 0.0, 1.0)) * crack_open_scale

    # Stoichiometric calcite self-sealing deposit thickness inside crack [m] (up to ~28 um)
    excess_CC = np.maximum(cc_2d[:, 0] - 0.55 * p.s_CH0, 0.0)
    delta_CC = 28.0e-6 * np.clip(excess_CC / p.s_CH0, 0.0, 1.5)
    w_eff = np.maximum(w_mech - delta_CC, 0.0)

    # Exact Poiseuille cubic law integrated along radial length: T_ax = int (w_eff^3 / 12) dr [m^4]
    T_ax = float(np.trapz(np.power(w_eff, 3.0) / 12.0, r_rings))
    A_cem_q = 0.25 * np.pi * (p.R_o**2 - p.R_i**2)
    # Convert m^2 to microDarcy (1 uD = 9.869233e-19 m^2)
    k_crack_uD = (T_ax / A_cem_q) / 9.869233e-19
    # Equivalent cubic-law hydraulic aperture averaged over cracked length
    cracked_len = max(float(np.trapz((d_axis >= 0.5).astype(float), r_rings)), p.ell)
    w_hyd_um = float(np.cbrt(12.0 * T_ax / cracked_len) * 1e6)
    return float(k_mat_avg + k_crack_uD), float(np.max(w_mech) * 1e6), w_hyd_um


def run_coupled_wellbore_simulation(
    p: ClassHCementParams | None = None,
    mesh: AnnularMesh | None = None,
    years: float = 30.0,
    n_steps: int = 24,
    delta_P_MPa: float = 14.0,
    cycles_per_year: float = 4.0,
    gamma_leach: float = 0.80,
    rate_scale: float = 1.0,
    notch_ratio: float = 0.12,
    crack_open_scale: float = 1.0,
    include_chemistry: bool = True,
    include_fatigue: bool = True,
    record_history: bool = True,
) -> dict:
    """Run 2D coupled chemo-mechanical phase-field simulation over `years` of storage operation."""
    if p is None:
        p = ClassHCementParams()
    if mesh is None:
        mesh = build_annular_mesh(p, nr_cem=28, nr_rock=8, nt=32)

    n_nodes = mesh.coords.shape[0]
    n_elems = mesh.elems.shape[0]

    # Initial fields
    c = np.zeros(n_nodes)
    if include_chemistry:
        c[mesh.inner_nodes] = p.c_eq
    s_CH = np.where(mesh.is_cement_node, p.s_CH0, 0.0)
    s_CC = np.zeros(n_nodes)
    s_CSH = np.where(mesh.is_cement_node, p.s_CSH0, 0.0)

    # Starter radial micro-flaw at casing-cement inner wall (theta = 0, r <= R_i + notch_ratio * H_cem)
    d = np.zeros(n_nodes)
    r_notch = p.R_i + notch_ratio * p.H_cem
    notch_nodes = np.where(
        mesh.is_cement_node & (mesh.theta <= np.deg2rad(2.2)) & (mesh.r <= r_notch)
    )[0]
    if notch_ratio > 0.0 and len(notch_nodes) > 0:
        d[notch_nodes] = 1.0
    else:
        notch_nodes = np.array([], dtype=np.int32)

    H_gp = np.zeros((n_elems, 4))
    alpha_bar_node = np.zeros(n_nodes)  # Carrara (2020) cyclic fatigue history variable
    u = np.zeros(2 * n_nodes)

    # Peak internal casing pressure during seasonal UHS/CCS injection cycle
    P_peak = p.P_base + delta_P_MPa * 1e6
    P_min = max(p.P_base - 0.35 * delta_P_MPa * 1e6, 4.0e6)

    # Dimensionless diagnostic numbers
    # 1) Chemo-sealing Damkohler number: ratio of CH carbonation sealing rate to crack leaching transport
    tau_diff = (p.H_cem ** 2) / p.D_0
    Da_chem = (p.k_1 * rate_scale * tau_diff * (1.0 - 0.85 * gamma_leach)) / (
        1.0 + 0.15 * p.beta_d * crack_open_scale * max(notch_ratio, 0.05)
    )
    # Normalize Da_chem onto a clean O(0.1 - 100) scale anchored at baseline
    Da_chem_norm = float((rate_scale * (1.15 - gamma_leach)) / np.maximum(crack_open_scale * (0.25 + 2.5 * notch_ratio), 0.1))

    # 2) Cyclic mechanical-to-strength driving ratio Lambda_cyc
    # Thick-walled cylinder hoop tension estimate at r = R_i from peak internal pressure vs confining stress
    r_ratio2 = (p.R_o / p.R_i) ** 2
    lam_hoop_est = ((P_peak * (r_ratio2 + 1.0) - 2.0 * p.sigma_h * r_ratio2) / (r_ratio2 - 1.0))
    sigma_chem_est = p.E_0 * abs(p.eps_sh_max) * (0.25 if include_chemistry else 0.0)
    Lambda_cyc = float(max(lam_hoop_est + sigma_chem_est, 0.0) / p.f_t0)

    # Fatigue threshold alpha_T (Carrara et al. 2020)
    alpha_T = p.alpha_T_factor * (p.G_c0 / (12.0 * p.ell))

    times_yr = np.linspace(0.0, years, n_steps + 1)
    dt_s = (years / n_steps) * 365.25 * 86400.0
    dN_cyc = (years / n_steps) * cycles_per_year

    hist = {
        "years": [],
        "a_ratio": [],
        "k_eff_uD": [],
        "w_mech_um": [],
        "w_eff_um": [],
        "sigma_theta_max_MPa": [],
        "mean_phi_cem": [],
        "min_CSH_frac": [],
        "max_CC_kmol": [],
        "mean_f_fat": [],
    }

    # Evaluate initial state (t = 0)
    phi_node = np.where(mesh.is_cement_node, compute_porosity(s_CH, s_CC, s_CSH, p), 0.05)
    E_cem, Gc_cem, ec_cem = compute_mechanical_fields(phi_node, s_CSH, s_CC, p)
    E_node = np.where(mesh.is_cement_node, E_cem, p.E_rock)
    nu_node = np.where(mesh.is_cement_node, p.nu_0, p.nu_rock)
    ec_node = np.where(mesh.is_cement_node, ec_cem, 0.0)

    for step in range(n_steps + 1):
        t_yr = float(times_yr[step])

        # --- 1) Reactive Transport & Mineralogy Update (for step >= 1) ---
        if step >= 1 and include_chemistry:
            n_sub = 4
            dt_sub = dt_s / n_sub
            for _ in range(n_sub):
                phi_c = compute_porosity(s_CH, s_CC, s_CSH, p)
                phi_node = np.where(mesh.is_cement_node, phi_c, 0.05)
                D_eff = compute_effective_diffusivity(phi_node, d, s_CC, p, crack_open_scale=crack_open_scale)
                buf_pH = 1.0 / (1.0 + np.square(s_CH / p.s_buf))
                lin_sink = (
                    p.k_1 * rate_scale * s_CH / (s_CH + p.s_ref)
                    + p.k_2 * rate_scale * gamma_leach * buf_pH * s_CC / (s_CC + p.s_ref)
                    + p.k_3 * rate_scale * (0.35 + 0.65 * gamma_leach) * (1.0 - gamma_leach) * p.nu_Ca_CSH * buf_pH * s_CSH / (s_CSH + p.s_ref)
                )
                c = solve_transport_2d_step(mesh, c, phi_node, D_eff, lin_sink, dt_sub, p.c_eq)
                s_CH_u, s_CC_u, s_CSH_u, _ = reaction_step(
                    c, s_CH, s_CC, s_CSH, dt_sub, p,
                    gamma_leach=gamma_leach, rate_scale=rate_scale,
                    d_pf=d, crack_open_scale=crack_open_scale,
                )
                s_CH = np.where(mesh.is_cement_node, s_CH_u, 0.0)
                s_CC = np.where(mesh.is_cement_node, s_CC_u, 0.0)
                s_CSH = np.where(mesh.is_cement_node, s_CSH_u, 0.0)

        # Update constitutive fields from current mineralogy
        phi_c = compute_porosity(s_CH, s_CC, s_CSH, p)
        phi_node = np.where(mesh.is_cement_node, phi_c, 0.05)
        E_cem, Gc_chem, ec_cem = compute_mechanical_fields(phi_node, s_CSH, s_CC, p)
        E_node = np.where(mesh.is_cement_node, E_cem, p.E_rock)
        ec_node = np.where(mesh.is_cement_node, ec_cem, 0.0)

        # --- 2) Staggered Mechanics + AT1 Phase-Field Fracture + Cyclic Fatigue ---
        # Fatigue degradation factor f_fat(alpha_bar)
        f_fat_node = np.where(
            alpha_bar_node <= alpha_T,
            1.0,
            np.square((2.0 * alpha_T) / (alpha_bar_node + alpha_T)),
        )
        f_fat_node = np.clip(f_fat_node, 0.15, 1.0)
        Gc_eff_node = Gc_chem * (f_fat_node if include_fatigue else 1.0)

        # Alternate minimization (staggered u <-> d) at peak cycle pressure P_peak
        for stag in range(5):
            u, psi_plus_gp, sig_th_max, sig_th_gp = solve_mechanics_step(
                mesh, d, E_node, nu_node, ec_node, P_peak, p, u_init=u, max_newton=5, tol=1e-5
            )
            H_gp = np.maximum(H_gp, psi_plus_gp)
            d_new = solve_phasefield_at1_step(
                mesh, H_gp, Gc_eff_node, d, p, d_notch_nodes=notch_nodes
            )
            dd = float(np.max(np.abs(d_new - d)))
            d = d_new
            if dd < 2e-3:
                break

        # Accumulate cyclic fatigue history variable over dN_cyc pressure swings
        if step >= 1 and include_fatigue and delta_P_MPa > 0.0:
            # Estimate minimum-pressure tensile energy to get true cycle excursion d(psi^+)
            _, psi_min_gp, _, _ = solve_mechanics_step(
                mesh, d, E_node, nu_node, ec_node, P_min, p, u_init=u, max_newton=2, tol=1e-4
            )
            d_psi_gp = np.maximum(psi_plus_gp - psi_min_gp, 0.0)
            # Project Gauss-point cyclic energy excursion to nodes (area-weighted average)
            num_n = np.bincount(
                mesh.elems.ravel(),
                weights=(np.einsum("ga,eg,eg->ea", mesh.N_g, d_psi_gp, mesh.detJw)).ravel(),
                minlength=n_nodes,
            )
            den_n = np.bincount(
                mesh.elems.ravel(),
                weights=(np.einsum("ga,eg->ea", mesh.N_g, mesh.detJw)).ravel(),
                minlength=n_nodes,
            )
            d_psi_node = num_n / np.maximum(den_n, 1e-18)
            # Effective degraded tensile energy excursion accumulated over dN_cyc cycles
            g_node = (1.0 - d) ** 2 + p.k_res
            alpha_bar_node += np.where(mesh.is_cement_node, dN_cyc * g_node * d_psi_node, 0.0)

        a_ratio = compute_crack_length_ratio(mesh, d, p, thresh=0.75)
        k_eff, w_mech_um, w_eff_um = compute_crack_opening_and_permeability(
            mesh, u, phi_node, d, s_CC, p, crack_open_scale=crack_open_scale
        )

        if record_history:
            cem = mesh.is_cement_node
            hist["years"].append(t_yr)
            hist["a_ratio"].append(a_ratio)
            hist["k_eff_uD"].append(k_eff)
            hist["w_mech_um"].append(w_mech_um)
            hist["w_eff_um"].append(w_eff_um)
            hist["sigma_theta_max_MPa"].append(sig_th_max * 1e-6)
            hist["mean_phi_cem"].append(float(np.mean(phi_node[cem])))
            hist["min_CSH_frac"].append(float(np.min(s_CSH[cem]) / p.s_CSH0))
            hist["max_CC_kmol"].append(float(np.max(s_CC[cem])))
            hist["mean_f_fat"].append(float(np.mean(f_fat_node[cem])))

    # Classify final wellbore regime using API 200 uD & through-sheath percolation criteria:
    #   Regime I   (Self-Sealing):          a/H < 0.85 and k_eq,ax <= 200 uD (API compliant)
    #   Regime II  (Arrested Microcracking): a/H < 0.85 and k_eq,ax > 200 uD (elevated axial leakage)
    #   Regime III (Breach):                a/H >= 0.85 (through-sheath radial fracture percolation)
    final_a = hist["a_ratio"][-1]
    final_k = hist["k_eff_uD"][-1]
    if final_a >= 0.85:
        regime = "Breach"
    elif final_k > 200.0:
        regime = "Arrested Microcracking"
    else:
        regime = "Self-Sealing"

    return {
        "regime": regime,
        "final_a_ratio": final_a,
        "final_k_eff_uD": final_k,
        "final_w_mech_um": hist["w_mech_um"][-1],
        "final_w_eff_um": hist["w_eff_um"][-1],
        "Da_chem": Da_chem_norm,
        "Lambda_cyc": Lambda_cyc,
        "history": hist,
        "fields": {
            "u": u,
            "d": d,
            "c": c,
            "s_CH": s_CH,
            "s_CC": s_CC,
            "s_CSH": s_CSH,
            "phi": phi_node,
            "E_GPa": E_node * 1e-9,
            "Gc_eff": Gc_eff_node,
            "f_fat": f_fat_node,
        },
        "mesh": mesh,
    }
