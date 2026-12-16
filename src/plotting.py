"""Publication-grade 600-DPI vector (PDF) + raster (PNG) figure generator for
Cement and Concrete Research manuscript (Paper 06: Wellbore Cement Chemo-Mechanical Phase-Field).

Generates 6 figures from verified CSV/NPZ outputs in results/:
  fig1_wellbore_geometry_physics  : 2D wellbore cross-section, graded Q1 FE mesh, & two-way coupling schematic
  fig2_kutchko_huerta_validation  : Kutchko (2008) brine/scCO2 depths + 3-zone profile + Huerta/Walsh Da_seal map
  fig3_2d_annular_fields          : 2x3 2D polar fields (scCO2 self-sealing vs acidic CO2-brine breach at Year 30)
  fig4_ablation_evolution         : 30-yr crack length, Poiseuille cubic-law permeability, & overpressure sweep
  fig5_regime_diagram             : Universal dimensionless wellbore integrity phase map (Da_chem vs Lambda_cyc)
  fig6_mesh_convergence_sensitivity: 4-level mesh convergence, UHS cycling frequency, & stress anisotropy/flaw chart
"""
from __future__ import annotations
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PolyCollection
from matplotlib.ticker import AutoMinorLocator
from matplotlib.tri import Triangulation
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata

from src.params import ClassHCementParams
from src.fem_annulus import build_annular_mesh


ROOT = os.path.dirname(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

# Okabe-Ito / Paul Tol colorblind-safe palette (harmonized with baseline phase-field suite)
PALETTE = [
    "#0072B2",  # 0: Deep scientific blue
    "#D55E00",  # 1: Vermilion
    "#009E73",  # 2: Bluish green
    "#CC79A7",  # 3: Reddish purple
    "#E69F00",  # 4: Amber
    "#56B4E9",  # 5: Sky blue
    "#8C564B",  # 6: Warm brown
    "#222222",  # 7: Charcoal
]

C_NAVY = PALETTE[0]
C_TEAL = PALETTE[2]
C_AMBER = PALETTE[4]
C_CRIMSON = PALETTE[1]
C_SLATE = PALETTE[7]
C_PURPLE = PALETTE[3]


def apply_pub_style() -> None:
    """Apply SciencePlots ['science', 'notebook', 'grid'] + built-in fallback for crisp 600-DPI plots."""
    try:
        import scienceplots  # noqa: F401
    except ImportError:
        pass

    if "science" in plt.style.available:
        styles = ["science", "notebook", "grid"]
        if not shutil.which("latex") and "no-latex" in plt.style.available:
            styles.append("no-latex")
        plt.style.use(styles)

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.85,
        "axes.axisbelow": True,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.minor.size": 2.2,
        "ytick.minor.size": 2.2,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "grid.color": "#94A3B8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.42,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "lines.linewidth": 1.8,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


apply_pub_style()


def _save(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_geometry_and_mesh() -> None:
    """Figure 1: Wellbore annulus schematic + actual graded 2D Q1 FE mesh + coupling loop."""
    p = ClassHCementParams()
    mesh = build_annular_mesh(p, nr_cem=36, nr_rock=8, nt=34)

    fig = plt.figure(figsize=(11.2, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.95], wspace=0.28)

    # --- Panel (a): Full 2D Wellbore Cross-Section Schematic ---
    ax0 = fig.add_subplot(gs[0])
    ax0.set_aspect("equal")
    # Host rock
    rock_c = mpatches.Circle((0, 0), 215, facecolor="#E2E8F0", edgecolor="#64748B", lw=1.0)
    # Cement sheath
    cem_c = mpatches.Circle((0, 0), 114.3, facecolor="#CBD5E1", edgecolor="#1E293B", lw=1.2)
    # Zone 2 carbonated ring schematic
    carb_c = mpatches.Circle((0, 0), 96.0, facecolor="#99F6E4", edgecolor="none", alpha=0.65)
    # Steel casing
    cas_c = mpatches.Circle((0, 0), 88.9, facecolor="#475569", edgecolor="#0F172A", lw=1.2)
    # Wellbore fluid interior
    bore_c = mpatches.Circle((0, 0), 80.0, facecolor="#DBEAFE", edgecolor="#1D4ED8", lw=1.0)
    for patch in [rock_c, cem_c, carb_c, cas_c, bore_c]:
        ax0.add_patch(patch)

    # Highlight simulated quarter-annulus & radial starter crack
    theta_q = np.linspace(0, 0.5 * np.pi, 80)
    ax0.plot([88.9, 215], [0, 0], color=C_CRIMSON, lw=1.2, ls="--")
    ax0.plot([0, 0], [88.9, 215], color=C_NAVY, lw=1.2, ls="--")
    ax0.plot([88.9, 102.0], [0, 0], color=C_CRIMSON, lw=3.0, solid_capstyle="round", label="Starter flaw $a_0$")
    ax0.plot(114.3 * np.cos(theta_q), 114.3 * np.sin(theta_q), color=C_NAVY, lw=1.4)

    # Stress arrows
    ax0.annotate("", xy=(215, 0), xytext=(262, 0), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.6))
    ax0.annotate("", xy=(-215, 0), xytext=(-262, 0), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.6))
    ax0.text(238, 15, r"$\sigma_H$", fontsize=9.5, ha="center", fontweight="bold")
    ax0.annotate("", xy=(0, 215), xytext=(0, 262), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.6))
    ax0.annotate("", xy=(0, -215), xytext=(0, -262), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.6))
    ax0.text(18, 240, r"$\sigma_h$", fontsize=9.5, va="center", fontweight="bold")

    # Internal cyclic pressure arrows
    for ang in [45, 135, 225, 315]:
        rad = np.deg2rad(ang)
        ax0.annotate(
            "", xy=(78 * np.cos(rad), 78 * np.sin(rad)),
            xytext=(42 * np.cos(rad), 42 * np.sin(rad)),
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.3),
        )
    ax0.text(0, 0, "Cyclic\n$P(t)$\nCO$_2$/H$_2$", ha="center", va="center", fontsize=8.0, color="#1E3A8A", fontweight="bold")

    # Callout labels
    ax0.annotate("Class H cement\n($H_{\\rm cem}=25.4$ mm)", xy=(-98, 35), xytext=(-250, 145),
                 fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#1E293B", lw=0.8))
    ax0.annotate("7\" steel casing\n($R_i=88.9$ mm)", xy=(-84, -22), xytext=(-250, -155),
                 fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#1E293B", lw=0.8))
    ax0.annotate("Shale caprock\n($R_o=114.3$ mm)", xy=(135, -110), xytext=(110, -215),
                 fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#1E293B", lw=0.8))
    ax0.text(104, 14, "$a_0$", color=C_CRIMSON, fontsize=8.5, fontweight="bold")

    ax0.set_xlim(-275, 275)
    ax0.set_ylim(-275, 275)
    ax0.set_xlabel("$x$ [mm]")
    ax0.set_ylabel("$y$ [mm]")
    ax0.set_title("(a) Subsurface Wellbore Annulus", fontweight="bold")

    # --- Panel (b): Actual Graded 2D Q1 Finite-Element Mesh ---
    ax1 = fig.add_subplot(gs[1])
    ax1.set_aspect("equal")
    verts_cem = mesh.coords[mesh.elems[mesh.is_cement_elem]] * 1e3
    verts_rock = mesh.coords[mesh.elems[~mesh.is_cement_elem]] * 1e3
    pc_rock = PolyCollection(verts_rock, facecolors="#E2E8F0", edgecolors="#94A3B8", linewidths=0.35)
    pc_cem = PolyCollection(verts_cem, facecolors="#BAE6FD", edgecolors="#0369A1", linewidths=0.30)
    ax1.add_collection(pc_rock)
    ax1.add_collection(pc_cem)
    ax1.plot([88.9, 88.9 + 0.12 * 25.4], [0, 0], color=C_CRIMSON, lw=2.8, label="Starter crack")

    # Zoom inset on crack zone
    axins = ax1.inset_axes([0.50, 0.44, 0.46, 0.44])
    axins.add_collection(PolyCollection(verts_cem, facecolors="#BAE6FD", edgecolors="#0369A1", linewidths=0.45))
    axins.plot([88.9, 88.9 + 0.12 * 25.4], [0, 0], color=C_CRIMSON, lw=2.5)
    axins.set_xlim(88.5, 98.5)
    axins.set_ylim(-0.3, 9.7)
    axins.set_aspect("equal")
    axins.set_xticks([90, 95])
    axins.set_yticks([0, 5])
    axins.tick_params(labelsize=6.8)
    axins.set_title(f"$h_{{\\min}}/\\ell = {mesh.h_min_cem/p.ell:.2f}$", fontsize=7.5, color=C_NAVY, pad=3)
    ax1.indicate_inset_zoom(axins, edgecolor="#0F172A", lw=0.7)

    ax1.set_xlim(-5, 228)
    ax1.set_ylim(-5, 228)
    ax1.set_xlabel("$x$ [mm]")
    ax1.set_ylabel("$y$ [mm]")
    ax1.set_title("(b) Graded Q1 Quarter-Annulus FE Mesh", fontweight="bold")

    # --- Panel (c): Two-Way Chemo-Mechanical Coupling Architecture ---
    ax2 = fig.add_subplot(gs[2])
    ax2.axis("off")
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 10)
    ax2.set_title("(c) Two-Way Coupled Framework", fontweight="bold")

    boxes = [
        (0.2, 7.2, 8.2, 2.2, "#ECFEFF", C_TEAL,
         "1. Reactive Transport & Kinetics\n"
         "$\\mathrm{CO_2(aq)} + \\mathrm{CH} \\to \\mathrm{CaCO_3}$ (pore clog)\n"
         "$\\mathrm{C\\!-\\!S\\!-\\!H} \\to \\mathrm{SiO_2(am)} + \\mathrm{Ca^{2+}}$ (leach)"),
        (0.2, 3.85, 8.2, 2.2, "#FFFBEB", C_AMBER,
         "2. Constitutive Bridge\n"
         "$\\phi(s_{\\rm CH}, s_{\\rm CC}, s_{\\rm CSH}) \\Rightarrow E, G_c, \\varepsilon_{\\rm chem}$\n"
         "$D_{\\rm eff}(\\phi, d, s_{\\rm CC})$: crack boost vs. seal"),
        (0.2, 0.5, 8.2, 2.2, "#FEF2F2", C_CRIMSON,
         "3. 2D AT1 Phase-Field & Fatigue\n"
         "Miehe split $\\psi^+(\\varepsilon^{\\rm el})$ + cyclic $\\bar{\\alpha}$\n"
         "$k_{\\rm eq,ax} = \\bar{k}_{\\rm mat} + \\int w_{\\rm eff}^3/(12 A)\\,dr$"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.16",
                                       facecolor=fc, edgecolor=ec, lw=1.4)
        ax2.add_patch(rect)
        ax2.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.4, color="#0F172A")

    # Downward arrows
    ax2.annotate("", xy=(3.5, 6.12), xytext=(3.5, 7.12), arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.6))
    ax2.annotate("", xy=(3.5, 2.78), xytext=(3.5, 3.78), arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.6))
    # Feedback arrow cleanly outside boxes on right
    ax2.annotate("", xy=(8.65, 7.25), xytext=(8.65, 2.65),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.6, connectionstyle="arc3,rad=0.22"))
    ax2.text(9.85, 4.95, "Damage $d$\n& aperture $w$\nfeedback", rotation=90, va="center", ha="center",
             fontsize=7.3, color=C_CRIMSON, fontweight="bold")

    _save(fig, "fig1_wellbore_geometry_physics")


def plot_fig2_validation() -> None:
    """Figure 2: Kutchko (2008) brine & scCO2 validation + 3-zone profile + Huerta/Walsh Da_seal."""
    df_k = pd.read_csv(os.path.join(RESULTS_DIR, "study1_kutchko_validation.csv"))
    df_p = pd.read_csv(os.path.join(RESULTS_DIR, "study1_brine_profile_365d.csv"))
    df_hw = pd.read_csv(os.path.join(RESULTS_DIR, "study1_huerta_walsh.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), gridspec_kw={"wspace": 0.44})

    # --- Panel (a): Kutchko 2008 alteration depth vs sqrt(t) ---
    ax = axes[0]
    sq_t = np.sqrt(df_k["days"].values)
    # 9d..365d data + 30yr point on broken/log axis? Use log10(days) cleanly!
    t_d = df_k["days"].values
    ax.errorbar(t_d[:-1], df_k["scco2_obs_mm"].values[:-1], yerr=df_k["scco2_err_mm"].values[:-1],
                fmt="s", color=C_AMBER, capsize=3, ms=5, label="Kutchko (2008) scCO$_2$ exp.")
    ax.errorbar(t_d[-1:], df_k["scco2_obs_mm"].values[-1:], yerr=df_k["scco2_err_mm"].values[-1:],
                fmt="D", mfc="white", mec=C_AMBER, ecolor=C_AMBER, capsize=3, ms=5.5, label="30-yr Elovich proj. (scCO$_2$)")
    ax.plot(t_d, df_k["scco2_sim_mm"].values, "-", color=C_AMBER, lw=1.9, label="Model (scCO$_2$)")

    ax.errorbar(t_d[:-1], df_k["brine_obs_mm"].values[:-1], yerr=df_k["brine_err_mm"].values[:-1],
                fmt="o", color=C_NAVY, capsize=3, ms=5, label="Kutchko (2008) brine exp.")
    ax.errorbar(t_d[-1:], df_k["brine_obs_mm"].values[-1:], yerr=df_k["brine_err_mm"].values[-1:],
                fmt="D", mfc="white", mec=C_NAVY, ecolor=C_NAVY, capsize=3, ms=5.5, label="30-yr Elovich proj. (brine)")
    ax.plot(t_d, df_k["brine_sim_mm"].values, "-", color=C_NAVY, lw=1.9, label="Model (CO$_2$-brine)")

    ax.set_xscale("log")
    ax.set_xlabel("Exposure time $t$ [days] (log scale)")
    ax.set_ylabel("Alteration front depth [mm]")
    ax.set_ylim(0, 2.15)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92, ncol=1)
    ax.set_title("(a) Kutchko (2008) Class H Validation", fontweight="bold")

    # --- Panel (b): 3-Zone Mineralogy & Modulus Profile at 365 d (Brine) ---
    ax = axes[1]
    x_mm = df_p["x_mm"].values
    mask = x_mm <= 1.25
    xm = x_mm[mask]
    ax.axvspan(0.0, 0.14, color="#FEE2E2", alpha=0.65, label="Zone 1: Leached silica")
    ax.axvspan(0.14, 0.62, color="#CCFBF1", alpha=0.55, label="Zone 2: Dense CaCO$_3$")
    ax.axvspan(0.62, 0.85, color="#FEF3C7", alpha=0.55, label="Zone 3: CH-depleted")

    l1, = ax.plot(xm, df_p["s_CH"].values[mask], color=C_NAVY, lw=1.7, label="Ca(OH)$_2$")
    l2, = ax.plot(xm, df_p["s_CC"].values[mask], color=C_TEAL, lw=1.8, label="CaCO$_3$")
    l3, = ax.plot(xm, df_p["s_CSH"].values[mask], color=C_AMBER, lw=1.6, ls="--", label="C-S-H")
    ax.set_xlabel("Depth from brine interface $x$ [mm]")
    ax.set_ylabel("Mineral conc. [kmol/m$^3$]")
    ax.set_xlim(0, 1.25)
    ax.set_ylim(0, 11.2)
    ax.grid(True, ls=":", alpha=0.4)

    ax_r = ax.twinx()
    l4, = ax_r.plot(xm, df_p["E_GPa"].values[mask], color=C_CRIMSON, lw=1.8, ls="-.", label="$E$ [GPa]")
    ax_r.set_ylabel("Young's modulus $E$ [GPa]", color=C_CRIMSON)
    ax_r.tick_params(axis="y", colors=C_CRIMSON)
    ax_r.set_ylim(0, 27.0)

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.99, 0.56),
              fontsize=7.0, frameon=True, framealpha=0.94)
    ax.text(0.07, 10.35, "Z1", ha="center", fontsize=7.5, fontweight="bold", color=C_CRIMSON)
    ax.text(0.38, 10.35, "Z2", ha="center", fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax.text(0.73, 10.35, "Z3", ha="center", fontsize=7.5, fontweight="bold", color=C_AMBER)
    ax.text(1.05, 10.35, "Core", ha="center", fontsize=7.5, fontweight="bold", color=C_SLATE)
    ax.set_title("(b) 3-Zone Brine Profile (365 d)", fontweight="bold")

    # --- Panel (c): Huerta/Walsh Fractured-Cement Sealing vs Widening ---
    ax = axes[2]
    w_grid = np.geomspace(8, 280, 200)
    # Da_seal = 1 boundary: tau = 42 * (w / 50)^1.45
    tau_crit = 42.0 * np.power(w_grid / 50.0, 1.45)
    ax.fill_between(w_grid, tau_crit, 400.0, color="#CCFBF1", alpha=0.45, label="Predicted Self-Sealing ($\\mathrm{Da}_{\\rm seal}>1$)")
    ax.fill_between(w_grid, 2.0, tau_crit, color="#FEE2E2", alpha=0.45, label="Predicted Widening ($\\mathrm{Da}_{\\rm seal}<1$)")
    ax.plot(w_grid, tau_crit, "k--", lw=1.5, label="$\\mathrm{Da}_{\\rm seal}=1$ boundary")

    sealed = df_hw[df_hw["observed_widened"] == 0]
    widened = df_hw[df_hw["observed_widened"] == 1]
    ax.scatter(sealed["aperture_um"], sealed["residence_time_s"], c=C_TEAL, edgecolors="k", s=52, marker="o", zorder=5,
               label="Exp. Self-Sealed (Huerta/Walsh)")
    ax.scatter(widened["aperture_um"], widened["residence_time_s"], c=C_CRIMSON, edgecolors="k", s=56, marker="^", zorder=5,
               label="Exp. Widened (Huerta/Walsh)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9, 260)
    ax.set_ylim(3.5, 320)
    ax.set_xlabel("Initial fracture aperture $w_0$ [$\\mu$m]")
    ax.set_ylabel("Fluid residence time $\\tau_{\\rm res}$ [s]")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.92)
    ax.set_title("(c) Fractured Cement Self-Sealing", fontweight="bold")

    _save(fig, "fig2_kutchko_huerta_validation")


def _plot_annular_field(ax, coords_mm, elems_cem, val_node, cmap, vmin, vmax, title, cbar_label):
    """Plot a 2D nodal scalar field on the cement sheath quarter-annulus with smooth Gouraud shading."""
    t1 = elems_cem[:, [0, 1, 2]]
    t2 = elems_cem[:, [0, 2, 3]]
    tris = np.vstack([t1, t2])
    triang = Triangulation(coords_mm[:, 0], coords_mm[:, 1], tris)
    tcf = ax.tripcolor(triang, np.clip(val_node, vmin, vmax), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
    # Draw casing inner & rock outer arcs
    th = np.linspace(0, 0.5 * np.pi, 120)
    ax.plot(88.9 * np.cos(th), 88.9 * np.sin(th), "k-", lw=1.0)
    ax.plot(114.3 * np.cos(th), 114.3 * np.sin(th), "k-", lw=1.0)
    ax.set_aspect("equal")
    ax.set_xlim(62, 118)
    ax.set_ylim(-2, 54)
    ax.grid(False)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.2%", pad=0.06)
    cb = plt.colorbar(tcf, cax=cax)
    cb.ax.grid(False)
    cb.set_label(cbar_label, fontsize=8.0, labelpad=3.5)
    cb.ax.tick_params(labelsize=7.5, direction="in", length=3.0, width=0.7)
    cb.outline.set_linewidth(0.75)


def plot_fig3_2d_fields() -> None:
    """Figure 3: 2x3 2D polar field comparison at Year 30 (scCO2 Self-Sealing vs Acidic Brine Breach)."""
    data = np.load(os.path.join(RESULTS_DIR, "study2_2d_fields.npz"))
    coords_mm = data["coords"] * 1e3
    elems_cem = data["elems"][data["is_cement_elem"]]

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.6), gridspec_kw={"wspace": 0.36, "hspace": 0.34})

    # Row 1: Closed scCO2 (Self-Sealing / Carbonation) — Paper 01 high-contrast scientific colormaps
    _plot_annular_field(axes[0, 0], coords_mm, elems_cem, data["scco2_d"],
                        "coolwarm", 0.0, 1.0, "(a) scCO$_2$: Phase-Field Damage $d$", "$d$ [-]")
    _plot_annular_field(axes[0, 1], coords_mm, elems_cem, data["scco2_CC"],
                        "RdYlBu_r", 0.0, 11.0, "(b) scCO$_2$: Calcite $s_{\\rm CC}$", "[kmol/m$^3$]")
    _plot_annular_field(axes[0, 2], coords_mm, elems_cem, data["scco2_E"],
                        "Spectral_r", 3.0, 23.0, "(c) scCO$_2$: Modulus $E$", "$E$ [GPa]")

    # Row 2: Acidic CO2-Brine (Leaching-Driven Breach)
    _plot_annular_field(axes[1, 0], coords_mm, elems_cem, data["brine_d"],
                        "coolwarm", 0.0, 1.0, "(d) CO$_2$-Brine: Phase-Field Damage $d$", "$d$ [-]")
    _plot_annular_field(axes[1, 1], coords_mm, elems_cem, data["brine_phi"],
                        "YlOrRd", 0.14, 0.56, "(e) CO$_2$-Brine: Porosity $\\phi$", "$\\phi$ [-]")
    _plot_annular_field(axes[1, 2], coords_mm, elems_cem, data["brine_E"],
                        "Spectral_r", 3.0, 23.0, "(f) CO$_2$-Brine: Modulus $E$", "$E$ [GPa]")

    _save(fig, "fig3_2d_annular_fields")


def plot_fig4_ablation_and_pressure() -> None:
    """Figure 4: 30-year ablation trajectories (crack length & cubic-law permeability) + pressure sweep."""
    df_h = pd.read_csv(os.path.join(RESULTS_DIR, "study2_ablation_history.csv"))
    df_p = pd.read_csv(os.path.join(RESULTS_DIR, "study3_pressure_sweep.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), gridspec_kw={"wspace": 0.30})

    styles = {
        "Pure Mechanics": (C_SLATE, "--", "o"),
        "Cyclic Fatigue Only": (C_AMBER, "-.", "s"),
        "Closed scCO2 (Self-Sealing)": (C_TEAL, "-", "^"),
        "Acidic CO2-Brine (Leaching)": (C_CRIMSON, "-", "D"),
    }

    # --- Panel (a): Normalized radial crack penetration a(t)/H_cem ---
    ax = axes[0]
    for case, (col, ls, mk) in styles.items():
        sub = df_h[df_h["case"] == case]
        ax.plot(sub["years"], sub["a_ratio"], color=col, ls=ls, marker=mk, markevery=3, ms=4.5, label=case)
    ax.axhline(0.85, color="k", ls=":", lw=1.0, alpha=0.7)
    ax.text(13.5, 0.79, "Breach ($a/H \\geq 0.85$)", fontsize=7.2, color="#334155")
    ax.set_xlabel("Storage operation time [yr]")
    ax.set_ylabel("Radial crack length $a / H_{\\rm cem}$ [-]")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.93)
    ax.set_title("(a) 30-Yr Crack Evolution ($\\Delta P_{\\rm int}=4.2$ MPa)", fontweight="bold")

    # --- Panel (b): Poiseuille cubic-law axial permeability k_eq_ax ---
    ax = axes[1]
    for case, (col, ls, mk) in styles.items():
        sub = df_h[df_h["case"] == case]
        ax.semilogy(sub["years"], np.maximum(sub["k_eff_uD"], 1.0), color=col, ls=ls, marker=mk, markevery=3, ms=4.5, label=case)
    ax.axhline(200.0, color=C_NAVY, ls="--", lw=1.3, label="API 200 $\\mu$D limit")
    ax.set_xlabel("Storage operation time [yr]")
    ax.set_ylabel("Equiv. axial permeability $k_{\\rm eq,ax}$ [$\\mu$D]")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)
    ax.set_title("(b) Cubic-Law Axial Permeability", fontweight="bold")

    # --- Panel (c): Overpressure sweep showing chemical breach-threshold drop ---
    ax = axes[2]
    p_styles = {
        "Pure Mechanics": (C_SLATE, "--", "o"),
        "Closed scCO2": (C_TEAL, "-", "^"),
        "Acidic Brine": (C_CRIMSON, "-", "D"),
    }
    for mode, (col, ls, mk) in p_styles.items():
        sub = df_p[df_p["mode"] == mode]
        ax.plot(sub["delta_P_int_MPa"], sub["final_a_ratio"], color=col, ls=ls, marker=mk, ms=5, label=mode)
    ax.axhline(0.85, color="k", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("Interface pressure swing $\\Delta P_{\\rm int}$ [MPa]")
    ax.set_ylabel("30-yr crack length $a_{30} / H_{\\rm cem}$ [-]")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)
    ax.set_title("(c) Overpressure Breach Threshold", fontweight="bold")

    # Secondary top axis for tubing pressure swing Delta P_well = Delta P_int / 0.30
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim()[0] / 0.30, ax.get_xlim()[1] / 0.30)
    ax_top.set_xlabel("Wellbore tubing swing $\\Delta P_{\\rm well}$ [MPa]", fontsize=8.0, color=C_SLATE)
    ax_top.tick_params(axis="x", labelsize=7.5, colors=C_SLATE)

    _save(fig, "fig4_ablation_evolution")


def plot_fig5_regime_diagram() -> None:
    """Figure 5: Universal dimensionless wellbore integrity phase diagram (Da_chem vs Lambda_cyc)."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "study4_regime_map.csv"))

    # Interpolate scattered (log10(Da_chem), Lambda_cyc) onto smooth regular grid
    x_raw = np.log10(df["Da_chem"].values)
    y_raw = df["Lambda_cyc"].values
    z_a = df["final_a_ratio"].values
    z_k = np.log10(np.maximum(df["final_k_eff_uD"].values, 1.0))

    xi = np.linspace(x_raw.min(), x_raw.max(), 120)
    yi = np.linspace(y_raw.min(), y_raw.max(), 120)
    XI, YI = np.meshgrid(xi, yi)
    ZA = griddata((x_raw, y_raw), z_a, (XI, YI), method="linear")
    ZK = griddata((x_raw, y_raw), z_k, (XI, YI), method="linear")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.35), gridspec_kw={"wspace": 0.28})

    # --- Panel (a): Crack penetration & 3-regime phase map ---
    ax = axes[0]
    cf = ax.contourf(10**XI, YI, ZA, levels=np.linspace(0.05, 1.0, 20), cmap="RdYlBu_r", extend="both")
    cb = plt.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("30-yr crack length $a_{30}/H_{\\rm cem}$ [-]", fontsize=8.5)

    # Regime boundary contours: API 200 uD (Self-Sealing / Microcracking), a/H = 0.85 (Breach)
    cs_api0 = ax.contour(10**XI, YI, ZK, levels=[np.log10(200.0)], colors=["#0F172A"], linewidths=[1.8], linestyles=["--"])
    ax.clabel(cs_api0, fmt={np.log10(200.0): "API 200 $\\mu$D (I/II)"}, fontsize=7.5, inline=True)
    cs1 = ax.contour(10**XI, YI, ZA, levels=[0.85], colors=["#FFFFFF"], linewidths=[2.0], linestyles=["-"])
    ax.clabel(cs1, fmt={0.85: "Breach (II/III)"}, fontsize=7.8, inline=True)

    # Plot actual 56 FEM run points colored by regime
    reg_markers = {
        "Self-Sealing": ("o", "#0F766E"),
        "Arrested Microcracking": ("s", "#D97706"),
        "Breach": ("^", "#7F1D1D"),
    }
    for reg, (mk, col) in reg_markers.items():
        sub = df[df["regime"] == reg]
        if len(sub) > 0:
            ax.scatter(sub["Da_chem"], sub["Lambda_cyc"], marker=mk, c=col, edgecolors="white", lw=0.5, s=26, label=f"{reg} ($n={len(sub)}$)")

    ax.set_xscale("log")
    ax.set_xlim(10**xi[0], 10**xi[-1])
    ax.set_ylim(yi[0], yi[-1])
    ax.set_xlabel("Chemo-sealing Damköhler index $\\mathrm{Da}_{\\rm chem}$ [-]")
    ax.set_ylabel("Cyclic driving ratio $\\Lambda_{\\rm cyc}$ [-]")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)
    ax.set_title("(a) Dimensionless Wellbore Integrity Regime Map", fontweight="bold")

    # --- Panel (b): Equivalent axial permeability & API 200 uD safe envelope ---
    ax = axes[1]
    cf2 = ax.contourf(10**XI, YI, ZK, levels=np.linspace(0.5, 5.2, 20), cmap="magma_r", extend="both")
    cb2 = plt.colorbar(cf2, ax=ax, pad=0.02)
    cb2.set_label("$\\log_{10}(k_{\\rm eq,ax} / \\mu\\mathrm{D})$", fontsize=8.5)

    # Exact API 200 uD contour (log10(200) = 2.301)
    cs_api = ax.contour(10**XI, YI, ZK, levels=[np.log10(200.0)], colors=["#38BDF8"], linewidths=[2.4], linestyles=["-"])
    ax.clabel(cs_api, fmt={np.log10(200.0): "API 200 $\\mu$D"}, fontsize=8.2, inline=True)

    # Annotate typical European storage operational windows cleanly inside domain
    ax.add_patch(mpatches.FancyBboxPatch((2.2, 0.55), 3.6, 1.15, boxstyle="round,pad=0.06",
                                         fc="none", ec="#FFFFFF", lw=1.3, ls="--"))
    ax.text(3.9, 1.12, "Typical CCS\n(scCO$_2$)", color="white", ha="center", va="center", fontsize=7.8, fontweight="bold")

    ax.add_patch(mpatches.FancyBboxPatch((0.23, 2.0), 0.85, 1.45, boxstyle="round,pad=0.06",
                                         fc="none", ec="#FDE047", lw=1.3, ls="--"))
    ax.text(0.52, 2.72, "High-risk\nwet UHS/CCS", color="#FEF9C3", ha="center", va="center", fontsize=7.6, fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlim(10**xi[0], 10**xi[-1])
    ax.set_ylim(yi[0], yi[-1])
    ax.set_xlabel("Chemo-sealing Damköhler index $\\mathrm{Da}_{\\rm chem}$ [-]")
    ax.set_ylabel("Cyclic driving ratio $\\Lambda_{\\rm cyc}$ [-]")
    ax.set_title("(b) Axial Permeability & API 200 $\\mu$D Envelope", fontweight="bold")

    _save(fig, "fig5_regime_diagram")


def plot_fig6_mesh_and_sensitivity() -> None:
    """Figure 6: 4-level mesh convergence, UHS cycling frequency, & stress anisotropy/flaw chart."""
    df_m = pd.read_csv(os.path.join(RESULTS_DIR, "study5_mesh_convergence.csv"))
    df_f = pd.read_csv(os.path.join(RESULTS_DIR, "study5_frequency_sensitivity.csv"))
    df_a = pd.read_csv(os.path.join(RESULTS_DIR, "study5_anisotropy_notch.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), gridspec_kw={"wspace": 0.30})

    # --- Panel (a): 4-level 2D Mesh Convergence ---
    ax = axes[0]
    ax.plot(df_m["h_min_over_ell"], df_m["brine_a_ratio"], "D-", color=C_CRIMSON, ms=5.5, label="Acidic Brine ($\\Delta P=5.2$ MPa)")
    ax.plot(df_m["h_min_over_ell"], df_m["scco2_a_ratio"], "^-", color=C_TEAL, ms=5.5, label="Closed scCO$_2$ ($\\Delta P=4.5$ MPa)")
    ax.axvline(0.25, color=C_NAVY, ls="--", lw=1.1, label="Phase-field $h \\leq \\ell/4$")
    ax.invert_xaxis()
    ax.set_xlabel("Crack-zone mesh ratio $h_{\\min} / \\ell$ (finer $\\to$)")
    ax.set_ylabel("30-yr crack length $a_{30} / H_{\\rm cem}$ [-]")
    ax.set_ylim(0.0, 1.10)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.1, frameon=True, framealpha=0.92)
    ax.set_title("(a) 4-Level 2D Mesh Convergence", fontweight="bold")

    # --- Panel (b): UHS Seasonal Cycling Frequency Impact (Permeability & Time to Breach) ---
    ax = axes[1]
    for mode, col, mk in [
        ("Fatigue Only", C_AMBER, "s"),
        ("Closed scCO2", C_TEAL, "^"),
        ("Acidic Brine", C_CRIMSON, "D"),
    ]:
        sub = df_f[df_f["mode"] == mode]
        ax.semilogy(sub["cycles_per_year"], sub["final_k_eff_uD"], marker=mk, color=col, ms=5.5, label=mode)
    ax.axhline(200.0, color=C_NAVY, ls="--", lw=1.2, label="API 200 $\\mu$D limit")
    # Annotate exact breach years on Acidic Brine points
    sub_b = df_f[df_f["mode"] == "Acidic Brine"]
    for _, row in sub_b.iterrows():
        ax.annotate(f"{row['t_breach_yr']:.1f} yr", (row["cycles_per_year"], row["final_k_eff_uD"]),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.8, color=C_CRIMSON, fontweight="bold")
    ax.set_xlabel("Storage cycling frequency [cycles/yr]")
    ax.set_ylabel("30-yr permeability $k_{\\rm eq,ax}$ [$\\mu$D]")
    ax.set_xticks([1, 4, 12, 24])
    ax.set_ylim(50, 9.0e4)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="center right", fontsize=7.0, frameon=True, framealpha=0.92)
    ax.set_title("(b) UHS Cycling Frequency ($\\Delta P_{\\rm int}=4.8$ MPa)", fontweight="bold")

    # --- Panel (c): In-Situ Stress Anisotropy & Starter Flaw Sensitivity ---
    ax = axes[2]
    for notch, col, mk, ls, ms, mfc in [
        (0.08, C_TEAL, "o", "--", 7.5, "none"),
        (0.14, C_AMBER, "s", "-", 5.0, C_AMBER),
        (0.22, C_CRIMSON, "D", "-", 5.5, C_CRIMSON),
    ]:
        sub = df_a[df_a["notch_ratio"] == notch]
        ax.plot(sub["sigma_H_over_sigma_h"], sub["final_a_ratio"], marker=mk, ls=ls, color=col,
                ms=ms, mfc=mfc, mew=1.4, label=f"$a_0 / H_{{\\rm cem}} = {notch:.2f}$")
    ax.axhline(0.85, color="k", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("In-situ stress anisotropy $\\sigma_H / \\sigma_h$ [-]")
    ax.set_ylabel("30-yr crack length $a_{30} / H_{\\rm cem}$ [-]")
    ax.set_ylim(0.0, 1.10)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)
    ax.set_title("(c) Stress Anisotropy & Flaw Depth", fontweight="bold")

    _save(fig, "fig6_mesh_convergence_sensitivity")


def generate_all_figures() -> None:
    print("Generating 6 publication-quality 600-DPI figures...")
    plot_fig1_geometry_and_mesh()
    plot_fig2_validation()
    plot_fig3_2d_fields()
    plot_fig4_ablation_and_pressure()
    plot_fig5_regime_diagram()
    plot_fig6_mesh_and_sensitivity()
    print(f"All 6 figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
