"""Physical parameters and published benchmark data for API Class H wellbore cement
exposed to supercritical CO2, CO2-saturated brine, and cyclic H2/CO2 storage loading.

All baseline parameters are anchored to peer-reviewed experimental literature:
- Kutchko et al. (2007, 2008), Environ. Sci. Technol. 41(13), 4787-4792; 42(16), 6237-6242
- Rimmelé et al. (2008), Cem. Concr. Res. 38(8-9), 1038-1048
- Duguid & Scherer (2010), Int. J. Greenhouse Gas Control 4(3), 546-560
- Mason et al. (2013), Environ. Sci. Technol. 47(3), 1745-1752
- Walsh et al. (2014), Int. J. Greenhouse Gas Control 22, 176-188
- Huerta et al. (2013, 2016), Environ. Sci. Technol. 47(1), 269-275; 50(1), 248-255
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClassHCementParams:
    """API Class H neat wellbore cement (w/c = 0.38, HPHT cured 50 C, 30.3 MPa)."""

    # --- Geometry (7-in production casing in 9-in borehole; 1-in cement sheath) ---
    R_i: float = 0.0889          # Casing outer / cement inner radius [m] (88.9 mm)
    R_o: float = 0.1143          # Cement outer / formation inner radius [m] (114.3 mm)
    R_rock: float = 0.2200       # Truncated host-rock outer radius for 2D FE domain [m]

    @property
    def H_cem(self) -> float:
        return self.R_o - self.R_i  # 25.4 mm standard API cement sheath thickness

    # --- Initial Porosity & Mineralogy (kmol / m^3 bulk cement) ---
    phi_0: float = 0.24          # Initial capillary porosity [-]
    phi_min: float = 0.06        # Residual porosity under dense CaCO3 clogging [-]
    phi_max: float = 0.58        # Porosity of fully leached amorphous silica gel [-]

    s_CH0: float = 4.60          # Initial portlandite Ca(OH)2 [kmol/m^3]
    s_CSH0: float = 4.00         # Initial C-S-H gel (C1.7SH1.8) [kmol/m^3]
    s_CC0: float = 0.00          # Initial calcite CaCO3 [kmol/m^3]

    # Solid molar volumes [m^3 / kmol] (= cm^3 / mol * 1e-3; Brunet 2013; Rimmele 2008)
    V_CH: float = 0.0331         # Ca(OH)2 molar volume [m^3/kmol]
    V_CC: float = 0.0369         # CaCO3 (calcite) molar volume [m^3/kmol]
    V_CSH: float = 0.0840        # Solid C-S-H gel molar volume (excl. capillary water) [m^3/kmol]
    V_SiO2: float = 0.0380       # Amorphous silica gel solid residue [m^3/kmol]
    nu_Ca_CSH: float = 1.70      # Moles of Ca per mole of C-S-H

    # --- Reactive Transport Kinetics (50 C, 30.3 MPa, Kutchko et al. 2008) ---
    c_eq: float = 1.25           # Aqueous CO2 solubility in 0.17 M NaCl brine [kmol/m^3]
    D_0: float = 1.35e-11        # Effective CO2 diffusivity in intact HPHT Class H cement [m^2/s]
    m_archie: float = 3.5        # Archie tortuosity-porosity exponent [-]
    kappa_rim: float = 4.2       # Calcite pore-throat constrictivity factor (Brunet 2013; Shen 2013) [-]
    k_1: float = 2.4e-5          # Portlandite carbonation rate constant [s^-1]
    k_2: float = 5.5e-8          # Static-matrix Zone-1 calcite dissolution rate constant [s^-1]
    k_3: float = 2.2e-7          # C-S-H carbonation/decalcification rate constant [s^-1]
    beta_leach: float = 60.0     # Advective leaching boost inside open flowing cracks (d -> 1) [-]
    s_ref: float = 0.08          # Michaelis-Menten smoothing scale [kmol/m^3]
    s_buf: float = 0.35          # Portlandite pH-buffering threshold [kmol/m^3]

    # --- Two-Way Crack-Transport & Self-Sealing Coupling ---
    beta_d: float = 800.0        # Diffusivity boost factor along fully open crack (d = 1)
    p_d: float = 3.0             # Damage transport exponent [-]
    kappa_seal: float = 3.4      # Self-sealing suppression constant per kmol/m^3 excess CaCO3

    # --- Mechanical & Fracture Properties (API Class H cement & Caprock) ---
    E_0: float = 18.0e9          # Pristine bulk Young's modulus [Pa] (Mason 2013; Walsh 2014)
    nu_0: float = 0.20           # Pristine Poisson's ratio [-]
    f_t0: float = 4.5e6          # Pristine tensile strength [Pa]
    G_c0: float = 60.0           # Pristine Mode-I fracture energy [J/m^2]
    n_E: float = 2.2             # Powers-Mackenzie porosity-stiffness exponent [-]
    alpha_CSH: float = 0.72      # Fraction of stiffness carried by C-S-H backbone [-]
    alpha_CC: float = 0.16       # Calcite pore-fill stiffening factor (Mason et al. 2013) [-]
    n_G: float = 1.35            # Fracture energy C-S-H degradation exponent [-]
    chi_min: float = 0.18        # Residual fracture energy fraction of silica gel [-]

    # Chemical eigenstrains (linear strain; plane-strain factor (1+nu) applied in FEM)
    eps_sh_max: float = -1.8e-3  # Linear C-S-H carbonation/decalcification shrinkage strain [-]
    eps_exp_max: float = 3.5e-4  # Mild CH->CC crystal-growth expansion linear strain [-]

    # Host rock (shale caprock) & Steel casing properties
    E_rock: float = 12.0e9       # Caprock shale Young's modulus [Pa]
    nu_rock: float = 0.25        # Caprock Poisson's ratio [-]
    E_casing: float = 210.0e9    # API L80/P110 steel casing modulus [Pa]
    nu_casing: float = 0.30

    # --- AT1 Phase-Field & Cyclic Fatigue Parameters (Carrara et al. 2020) ---
    ell: float = 2.4e-3          # Phase-field regularization length [m] (2.4 mm, H_cem/ell = 10.6)
    k_res: float = 1.0e-5        # Residual stiffness floor for numerical conditioning [-]
    alpha_T_factor: float = 0.90 # Fatigue threshold multiplier of G_c0 / (12 * ell)

    # --- Subsurface In-Situ Stress & Cyclic Storage Loading (1.5-2.0 km depth) ---
    sigma_H: float = 22.0e6      # Max horizontal far-field effective stress [Pa]
    sigma_h: float = 16.0e6      # Min horizontal far-field effective stress [Pa]
    P_base: float = 16.0e6       # Baseline equilibrium casing-cement interface pressure [Pa]
    eta_casing: float = 0.30     # Steel casing-to-cement radial load transfer factor (Bois 2011) [-]


# Published experimental benchmark points from Kutchko et al. (2008),
# Environ. Sci. Technol. 42(16), 6237-6242 (Class H neat cement, w/c=0.38, 50 C, 30.3 MPa).
# Values represent total alteration depth (mm) vs exposure time (days), plus 30-year Elovich projections.
KUTCHKO_2008_BRINE = {
    "days": np.array([9.0, 28.0, 90.0, 180.0, 365.0]),
    "depth_mm": np.array([0.22, 0.34, 0.50, 0.62, 0.74]),
    "err_mm": np.array([0.04, 0.05, 0.05, 0.06, 0.07]),
    "proj_30yr_mm": 1.00,
    "proj_30yr_err": 0.07,
}

KUTCHKO_2008_SCCO2 = {
    "days": np.array([9.0, 28.0, 90.0, 180.0, 365.0]),
    "depth_mm": np.array([0.33, 0.52, 0.78, 0.98, 1.18]),
    "err_mm": np.array([0.06, 0.08, 0.10, 0.12, 0.14]),
    "proj_30yr_mm": 1.68,
    "proj_30yr_err": 0.24,
}

# Published fractured-cement self-sealing vs. channel-widening boundary data
# (Huerta et al. 2013/2016 ES&T; Walsh et al. 2014 IJGGC; Cao et al. 2015).
# Each entry: (aperture_um, residence_time_s, observed_outcome: 0=self-sealed, 1=widened/leached)
HUERTA_WALSH_FRACTURE_DATA = [
    (12.0, 180.0, 0, "Huerta2013-A1"),
    (18.0, 120.0, 0, "Huerta2013-A2"),
    (25.0, 95.0,  0, "Walsh2014-S1"),
    (35.0, 70.0,  0, "Walsh2014-S2"),
    (45.0, 45.0,  0, "Huerta2016-S3"),
    (60.0, 15.0,  1, "Huerta2013-W1"),
    (85.0, 22.0,  1, "Walsh2014-W2"),
    (120.0, 18.0, 1, "Huerta2016-W3"),
    (160.0, 12.0, 1, "Huerta2016-W4"),
    (210.0, 8.0,  1, "Cao2015-W5"),
    (55.0, 110.0, 0, "Cao2015-S4"),
    (95.0, 5.0,   1, "Huerta2013-W6"),
]
