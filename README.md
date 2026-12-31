> **Paper under revision.** The paper is being revised. Its main crack result changes on finer meshes, so the crack depth and permeability values below should not be used yet. The text below describes the earlier version. The earlier paper is kept in the [archive-old-version](https://github.com/kingsleynwoke/wellbore-cement-phasefield/tree/archive-old-version) branch.

# Coupled Chemo-Mechanical Phase-Field Modeling of Subsurface CO₂ and H₂ Storage Wellbore Cement

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/wellbore-cement-phasefield/blob/main/notebooks/colab_runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Vectorized 2D finite-element coupled chemo-mechanical phase-field framework for **API Class H wellbore cement sheath integrity** under geological **CO₂ sequestration (CCS)** and **cyclic underground H₂ storage (UHS)** conditions.

## Scientific Highlights
- **3-Zone Geochemical Kinetics & Validation:** Reproduces Kutchko et al. (2008) HPHT Class H wellbore cement alteration depths ($50\,^\circ\mathrm{C}$, $30.3\text{ MPa}$) with **0.038 mm RMSE** ($\mathrm{CO_2}$-saturated brine) and **0.078 mm RMSE** (supercritical $\mathrm{CO_2}$), captures the three-zone mineralogical and Young's modulus profile ($+21.9\%$ carbonated Zone 2 stiffening vs. $-75.7\%$ leached Zone 1 softening), and achieves **100% (12/12)** classification accuracy on Huerta/Walsh fractured-cement self-sealing vs. channel-widening benchmarks.
- **2D Annular Miehe-Split AT1 Phase-Field + Cyclic Fatigue:** Graded Q1 finite-element wellbore annulus (7-in steel casing, 25.4 mm Class H cement sheath, shale caprock; $h_{\min}/\ell = 0.235 \le 1/4$) combining exact 2D spectral tension–compression splitting, AT1 irreversibility, Carrara et al. (2020) cyclic fatigue degradation, and direct Poiseuille cubic-law axial permeability integrated from FEM crack opening displacements.
- **Quantitative Operational Insights:**
  - Acidic $\mathrm{CO_2}$-brine leaching cuts the critical overpressure for full-sheath breach by **2.5×** compared to closed $\mathrm{scCO_2}$ (**3.0 vs. 7.5 MPa** interface pressure swing) and by **>2.8×** vs. purely mechanical models.
  - Under $\Delta P_{\rm int} = 4.2\text{ MPa}$ ($14.0\text{ MPa}$ tubing swing), closed $\mathrm{scCO_2}$ narrows hydraulic aperture to **$8.7\,\mu\mathrm{m}$** and arrests fracture at $a/H_{\rm cem} = 0.44$ ($227\,\mu\mathrm{D}$), while acidic brine drives full-sheath breach ($a/H_{\rm cem} = 1.00$, $2{,}980\,\mu\mathrm{D}$ — **13× higher**).
  - Universal 56-simulation dimensionless integrity phase diagram in $(\mathrm{Da}_{\rm chem}, \Lambda_{\rm cyc})$ delineating the **API 200 μD** self-sealing envelope, plus UHS cycling frequency (1–24 cycles/yr: **36% shorter breach life**) and tectonic stress anisotropy ($\sigma_H/\sigma_h$) screening charts.

## Repository Structure
```text
wellbore-cement-phasefield/
├── src/
│   ├── params.py               # API Class H cement, Kutchko (2008), Mason (2013), Huerta/Walsh data
│   ├── reactive_transport.py   # 1D/2D 3-zone CO2-CH-CC-CSH kinetics, porosity & constitutive bridge
│   ├── fem_annulus.py          # Vectorized 2D Q1 annular FEM, Miehe split, AT1 primal-dual active-set
│   ├── coupled_wellbore.py     # Staggered chemo-mechanical driver + exact Poiseuille cubic-law permeability
│   ├── experiments.py          # Reproduces all 5 verification & 2D annular studies -> results/
│   └── plotting.py             # Generates all 6 publication-quality 600-DPI vector PDF & PNG figures
├── tests/
│   └── test_wellbore_solver.py # 5 automated physics & numerical verification unit tests (~5 s)
├── notebooks/
│   └── colab_runner.ipynb      # One-click Google Colab runner with Drive export & inline figure previews
├── results/                    # Verified CSV/JSON tables from all 5 studies
├── figures/                    # 6 publication-ready 600-DPI figures (PDF + PNG)
└── manuscript/                 # LaTeX source, BibTeX, and compiled manuscript PDF
```

## Quick Start
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v   # 5/5 automated physics tests (~5 s)
python -m src.experiments                 # Reproduces all 5 studies (~7 min on CPU)
python -m src.plotting                    # Generates all 6 600-DPI figures (~15 s)
```

## Citation
If you use this solver or dataset, please cite:
> Nwokebirinwa, K.C., Peschka, D. (2026). *Coupled chemo-mechanical phase-field modeling of carbonation self-sealing, leaching degradation, and cyclic fracture in subsurface $\mathrm{CO_2}$ and $\mathrm{H_2}$ storage wellbore cement.* Target journal: *Cement and Concrete Research*.
