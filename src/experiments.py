"""Master experiment driver for Paper 06 (Wellbore Cement Chemo-Mechanical Phase-Field).

Runs all 5 verification & scientific studies and writes reproducible CSV/JSON artifacts to results/:
  Study 1: Quantitative validation against Kutchko et al. (2008) brine & scCO2 + Huerta/Walsh (2013-2016)
  Study 2: 30-year 2D high-resolution ablation (Pure Mech, Fatigue, scCO2 Self-Sealing, Acidic Brine Breach)
  Study 3: Casing-cement pressure sweep (Delta P_int = 2.5 - 9.0 MPa) quantifying leaching-induced threshold drop
  Study 4: Universal 2D dimensionless regime map (56 coupled 30-yr 2D FEM runs across Da_chem x Lambda_cyc)
  Study 5: 4-level 2D mesh convergence audit + UHS cycling frequency & stress-anisotropy sensitivity
"""
from __future__ import annotations
import json
import os
import time
import numpy as np
import pandas as pd

from src.params import (
    ClassHCementParams,
    KUTCHKO_2008_BRINE,
    KUTCHKO_2008_SCCO2,
    HUERTA_WALSH_FRACTURE_DATA,
)
from src.reactive_transport import (
    simulate_1d_kutchko_benchmark,
    predict_fracture_sealing_map,
)
from src.fem_annulus import build_annular_mesh
from src.coupled_wellbore import run_coupled_wellbore_simulation


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def run_study_1_validation(p: ClassHCementParams) -> dict:
    """Study 1: Kutchko (2008) 1D brine & scCO2 benchmark + Huerta/Walsh fracture sealing."""
    t_eval = np.append(KUTCHKO_2008_BRINE["days"], 30.0 * 365.25)
    rb = simulate_1d_kutchko_benchmark(t_eval, mode="brine", p=p)
    rs = simulate_1d_kutchko_benchmark(t_eval, mode="scco2", p=p)

    rmse_b = float(np.sqrt(np.mean((rb["depths_mm"][:-1] - KUTCHKO_2008_BRINE["depth_mm"]) ** 2)))
    rmse_s = float(np.sqrt(np.mean((rs["depths_mm"][:-1] - KUTCHKO_2008_SCCO2["depth_mm"]) ** 2)))

    df_k = pd.DataFrame({
        "days": t_eval,
        "brine_sim_mm": rb["depths_mm"],
        "brine_obs_mm": np.append(KUTCHKO_2008_BRINE["depth_mm"], KUTCHKO_2008_BRINE["proj_30yr_mm"]),
        "brine_err_mm": np.append(KUTCHKO_2008_BRINE["err_mm"], KUTCHKO_2008_BRINE["proj_30yr_err"]),
        "scco2_sim_mm": rs["depths_mm"],
        "scco2_obs_mm": np.append(KUTCHKO_2008_SCCO2["depth_mm"], KUTCHKO_2008_SCCO2["proj_30yr_mm"]),
        "scco2_err_mm": np.append(KUTCHKO_2008_SCCO2["err_mm"], KUTCHKO_2008_SCCO2["proj_30yr_err"]),
    })
    df_k.to_csv(os.path.join(RESULTS_DIR, "study1_kutchko_validation.csv"), index=False)

    # Save 365-day 3-zone brine profile
    prof365 = rb["profiles"][365.0]
    pd.DataFrame(prof365).to_csv(os.path.join(RESULTS_DIR, "study1_brine_profile_365d.csv"), index=False)

    # Huerta / Walsh classification
    w = np.array([row[0] for row in HUERTA_WALSH_FRACTURE_DATA])
    tau = np.array([row[1] for row in HUERTA_WALSH_FRACTURE_DATA])
    y = np.array([row[2] for row in HUERTA_WALSH_FRACTURE_DATA])
    labels = [row[3] for row in HUERTA_WALSH_FRACTURE_DATA]
    Da_seal, prob_widen = predict_fracture_sealing_map(w, tau, p)
    pred = (prob_widen >= 0.5).astype(int)
    acc = float(np.mean(pred == y))
    df_hw = pd.DataFrame({
        "sample": labels,
        "aperture_um": w,
        "residence_time_s": tau,
        "observed_widened": y,
        "Da_seal": Da_seal,
        "prob_widened": prob_widen,
        "pred_widened": pred,
    })
    df_hw.to_csv(os.path.join(RESULTS_DIR, "study1_huerta_walsh.csv"), index=False)

    return {
        "kutchko_brine_rmse_mm": rmse_b,
        "kutchko_scco2_rmse_mm": rmse_s,
        "brine_30yr_sim_mm": float(rb["depths_mm"][-1]),
        "scco2_30yr_sim_mm": float(rs["depths_mm"][-1]),
        "brine_365d_min_phi": float(np.min(prof365["phi"])),
        "brine_365d_max_phi": float(np.max(prof365["phi"])),
        "brine_365d_max_E_GPa": float(np.max(prof365["E_GPa"])),
        "brine_365d_min_E_GPa": float(np.min(prof365["E_GPa"])),
        "huerta_walsh_accuracy": acc,
        "huerta_walsh_n": len(y),
    }


def run_study_2_ablation_and_fields(p: ClassHCementParams) -> tuple[dict, dict]:
    """Study 2: High-resolution 2D annular 30-year ablation (h_min/ell <= 0.25) at Delta P_int = 4.2 MPa."""
    mesh_hr = build_annular_mesh(p, nr_cem=36, nr_rock=8, nt=34)
    dP_ref = 4.2  # Casing-cement interface pressure swing (~14.0 MPa tubing swing with eta=0.30)

    configs = [
        ("Pure Mechanics", dict(delta_P_MPa=dP_ref, cycles_per_year=6.0, gamma_leach=0.85,
                                notch_ratio=0.12, crack_open_scale=1.0, include_chemistry=False, include_fatigue=False)),
        ("Cyclic Fatigue Only", dict(delta_P_MPa=dP_ref, cycles_per_year=6.0, gamma_leach=0.85,
                                     notch_ratio=0.12, crack_open_scale=1.0, include_chemistry=False, include_fatigue=True)),
        ("Closed scCO2 (Self-Sealing)", dict(delta_P_MPa=dP_ref, cycles_per_year=6.0, gamma_leach=0.05,
                                             notch_ratio=0.12, crack_open_scale=0.85, include_chemistry=True, include_fatigue=True)),
        ("Acidic CO2-Brine (Leaching)", dict(delta_P_MPa=dP_ref, cycles_per_year=6.0, gamma_leach=0.85,
                                             notch_ratio=0.12, crack_open_scale=1.15, include_chemistry=True, include_fatigue=True)),
    ]

    summary_rows = []
    hist_frames = []
    field_dumps = {}
    for label, kw in configs:
        res = run_coupled_wellbore_simulation(p=p, mesh=mesh_hr, years=30.0, n_steps=18, **kw)
        summary_rows.append({
            "case": label,
            "delta_P_int_MPa": dP_ref,
            "delta_P_well_MPa": round(dP_ref / p.eta_casing, 1),
            "regime": res["regime"],
            "final_a_ratio": res["final_a_ratio"],
            "final_w_mech_um": res["final_w_mech_um"],
            "final_w_eff_um": res["final_w_eff_um"],
            "final_k_eff_uD": res["final_k_eff_uD"],
            "peak_sigma_theta_MPa": float(np.max(res["history"]["sigma_theta_max_MPa"])),
            "min_CSH_frac": res["history"]["min_CSH_frac"][-1],
            "max_CC_kmol": res["history"]["max_CC_kmol"][-1],
        })
        df_h = pd.DataFrame(res["history"])
        df_h["case"] = label
        hist_frames.append(df_h)
        if label in ("Closed scCO2 (Self-Sealing)", "Acidic CO2-Brine (Leaching)"):
            field_dumps[label] = res["fields"]

    pd.DataFrame(summary_rows).to_csv(os.path.join(RESULTS_DIR, "study2_ablation_summary.csv"), index=False)
    pd.concat(hist_frames, ignore_index=True).to_csv(os.path.join(RESULTS_DIR, "study2_ablation_history.csv"), index=False)

    # Save 2D nodal fields for Figure 3 plotting
    np.savez_compressed(
        os.path.join(RESULTS_DIR, "study2_2d_fields.npz"),
        coords=mesh_hr.coords,
        elems=mesh_hr.elems,
        is_cement_elem=mesh_hr.is_cement_elem,
        is_cement_node=mesh_hr.is_cement_node,
        r=mesh_hr.r,
        theta=mesh_hr.theta,
        scco2_d=field_dumps["Closed scCO2 (Self-Sealing)"]["d"],
        scco2_CC=field_dumps["Closed scCO2 (Self-Sealing)"]["s_CC"],
        scco2_phi=field_dumps["Closed scCO2 (Self-Sealing)"]["phi"],
        scco2_E=field_dumps["Closed scCO2 (Self-Sealing)"]["E_GPa"],
        brine_d=field_dumps["Acidic CO2-Brine (Leaching)"]["d"],
        brine_CC=field_dumps["Acidic CO2-Brine (Leaching)"]["s_CC"],
        brine_phi=field_dumps["Acidic CO2-Brine (Leaching)"]["phi"],
        brine_E=field_dumps["Acidic CO2-Brine (Leaching)"]["E_GPa"],
        brine_CSH=field_dumps["Acidic CO2-Brine (Leaching)"]["s_CSH"],
    )

    return {
        "h_min_over_ell": float(mesh_hr.h_min_cem / p.ell),
        "n_nodes_hr": int(len(mesh_hr.coords)),
        "n_elems_hr": int(len(mesh_hr.elems)),
        "cases": summary_rows,
    }, field_dumps


def run_study_3_pressure_sweep(p: ClassHCementParams) -> list[dict]:
    """Study 3: Pressure-amplitude sweep (Delta P_int = 2.0 - 9.0 MPa) across Pure Mech, scCO2, and Brine."""
    mesh = build_annular_mesh(p, nr_cem=24, nr_rock=6, nt=24)
    dP_vals = [2.0, 3.0, 4.0, 4.8, 5.5, 6.5, 7.5, 8.5]
    rows = []
    for dP in dP_vals:
        for mode_name, kw in [
            ("Pure Mechanics", dict(gamma_leach=0.85, crack_open_scale=1.0, include_chemistry=False, include_fatigue=False)),
            ("Closed scCO2", dict(gamma_leach=0.05, crack_open_scale=0.85, include_chemistry=True, include_fatigue=True)),
            ("Acidic Brine", dict(gamma_leach=0.85, crack_open_scale=1.15, include_chemistry=True, include_fatigue=True)),
        ]:
            r = run_coupled_wellbore_simulation(
                p=p, mesh=mesh, years=30.0, n_steps=14,
                delta_P_MPa=dP, cycles_per_year=6.0, notch_ratio=0.12, **kw,
            )
            rows.append({
                "mode": mode_name,
                "delta_P_int_MPa": dP,
                "delta_P_well_MPa": round(dP / p.eta_casing, 1),
                "Lambda_cyc": r["Lambda_cyc"],
                "regime": r["regime"],
                "final_a_ratio": r["final_a_ratio"],
                "final_w_mech_um": r["final_w_mech_um"],
                "final_w_eff_um": r["final_w_eff_um"],
                "final_k_eff_uD": r["final_k_eff_uD"],
                "min_CSH_frac": r["history"]["min_CSH_frac"][-1],
            })
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "study3_pressure_sweep.csv"), index=False)
    return rows


def run_study_4_regime_map(p: ClassHCementParams) -> dict:
    """Study 4: 2D dimensionless regime map (7 x 8 = 56 full 30-year 2D FEM runs)."""
    mesh = build_annular_mesh(p, nr_cem=20, nr_rock=6, nt=20)
    # Sweep chemical leaching aggressiveness (maps monotonically to Da_chem) & cyclic pressure (Lambda_cyc)
    chem_grid = [
        # (gamma_leach, crack_open_scale, rate_scale) -> spans Da_chem from ~0.15 (severe brine) to ~5.0 (strong sealing)
        (0.95, 1.50, 0.70),
        (0.88, 1.25, 0.85),
        (0.75, 1.05, 1.00),
        (0.55, 0.90, 1.15),
        (0.35, 0.80, 1.30),
        (0.15, 0.70, 1.55),
        (0.03, 0.55, 1.90),
    ]
    dP_grid = [2.0, 3.0, 3.8, 4.6, 5.4, 6.2, 7.2, 8.5]

    rows = []
    for gamma_l, c_open, r_scale in chem_grid:
        for dP in dP_grid:
            res = run_coupled_wellbore_simulation(
                p=p, mesh=mesh, years=30.0, n_steps=12,
                delta_P_MPa=dP, cycles_per_year=6.0,
                gamma_leach=gamma_l, rate_scale=r_scale,
                notch_ratio=0.12, crack_open_scale=c_open,
                include_chemistry=True, include_fatigue=True,
            )
            rows.append({
                "gamma_leach": gamma_l,
                "crack_open_scale": c_open,
                "rate_scale": r_scale,
                "delta_P_int_MPa": dP,
                "Da_chem": res["Da_chem"],
                "Lambda_cyc": res["Lambda_cyc"],
                "regime": res["regime"],
                "final_a_ratio": res["final_a_ratio"],
                "final_k_eff_uD": res["final_k_eff_uD"],
                "final_w_eff_um": res["final_w_eff_um"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "study4_regime_map.csv"), index=False)
    counts = df["regime"].value_counts().to_dict()
    return {"n_runs": len(rows), "regime_counts": counts}


def run_study_5_mesh_and_sensitivity(p: ClassHCementParams) -> dict:
    """Study 5: 4-level 2D mesh convergence audit + cycling frequency & stress-anisotropy sensitivity."""
    # 5a) 4-level mesh convergence at representative coupled case (Delta P_int = 5.0 MPa, Acidic Brine & scCO2)
    mesh_specs = [
        ("Coarse", 18, 6, 18),
        ("Medium", 26, 7, 26),
        ("Fine (Baseline)", 36, 8, 34),
        ("Ultra-Fine", 46, 10, 42),
    ]
    mesh_rows = []
    for label, nr_c, nr_r, nt in mesh_specs:
        m = build_annular_mesh(p, nr_cem=nr_c, nr_rock=nr_r, nt=nt)
        t0 = time.perf_counter()
        r_seal = run_coupled_wellbore_simulation(
            p=p, mesh=m, years=30.0, n_steps=14, delta_P_MPa=4.5, cycles_per_year=6.0,
            gamma_leach=0.05, notch_ratio=0.12, crack_open_scale=0.85,
        )
        r_brine = run_coupled_wellbore_simulation(
            p=p, mesh=m, years=30.0, n_steps=14, delta_P_MPa=5.2, cycles_per_year=6.0,
            gamma_leach=0.85, notch_ratio=0.12, crack_open_scale=1.15,
        )
        elapsed = time.perf_counter() - t0
        mesh_rows.append({
            "mesh_level": label,
            "nr_cem": nr_c,
            "nt": nt,
            "n_nodes": len(m.coords),
            "h_min_mm": m.h_min_cem * 1e3,
            "h_min_over_ell": m.h_min_cem / p.ell,
            "scco2_a_ratio": r_seal["final_a_ratio"],
            "scco2_k_uD": r_seal["final_k_eff_uD"],
            "brine_a_ratio": r_brine["final_a_ratio"],
            "brine_k_uD": r_brine["final_k_eff_uD"],
            "wall_time_s": elapsed,
        })
    pd.DataFrame(mesh_rows).to_csv(os.path.join(RESULTS_DIR, "study5_mesh_convergence.csv"), index=False)

    # 5b) UHS cycling frequency sweep (1, 4, 12, 24 cycles/yr)
    m_s = build_annular_mesh(p, nr_cem=24, nr_rock=6, nt=24)
    freq_rows = []
    for f_cyc in [1.0, 4.0, 12.0, 24.0]:
        for mode_name, incl_chem, gamma_l in [
            ("Fatigue Only", False, 0.85),
            ("Closed scCO2", True, 0.05),
            ("Acidic Brine", True, 0.85),
        ]:
            r = run_coupled_wellbore_simulation(
                p=p, mesh=m_s, years=30.0, n_steps=18, delta_P_MPa=4.8,
                cycles_per_year=f_cyc, gamma_leach=gamma_l, notch_ratio=0.12,
                include_chemistry=incl_chem, include_fatigue=True,
            )
            # Find time to breach (a/H >= 0.85), or >30 yr if intact
            yrs = np.array(r["history"]["years"])
            ar = np.array(r["history"]["a_ratio"])
            idx_b = np.where(ar >= 0.85)[0]
            t_breach = float(yrs[idx_b[0]]) if len(idx_b) > 0 else 30.0
            freq_rows.append({
                "cycles_per_year": f_cyc,
                "mode": mode_name,
                "final_a_ratio": r["final_a_ratio"],
                "final_k_eff_uD": r["final_k_eff_uD"],
                "t_breach_yr": t_breach,
                "breached": len(idx_b) > 0,
            })
    pd.DataFrame(freq_rows).to_csv(os.path.join(RESULTS_DIR, "study5_frequency_sensitivity.csv"), index=False)

    # 5c) In-situ stress anisotropy (sigma_H / sigma_h) & starter flaw depth sensitivity
    aniso_rows = []
    for ratio_sh in [1.0, 1.2, 1.375, 1.55]:
        p_mod = ClassHCementParams(sigma_H=p.sigma_h * ratio_sh)
        for notch in [0.08, 0.14, 0.22]:
            r = run_coupled_wellbore_simulation(
                p=p_mod, mesh=m_s, years=30.0, n_steps=14, delta_P_MPa=4.5,
                cycles_per_year=6.0, gamma_leach=0.85, notch_ratio=notch,
            )
            aniso_rows.append({
                "sigma_H_over_sigma_h": ratio_sh,
                "notch_ratio": notch,
                "final_a_ratio": r["final_a_ratio"],
                "final_k_eff_uD": r["final_k_eff_uD"],
                "regime": r["regime"],
            })
    pd.DataFrame(aniso_rows).to_csv(os.path.join(RESULTS_DIR, "study5_anisotropy_notch.csv"), index=False)

    return {"mesh_convergence": mesh_rows, "n_freq": len(freq_rows), "n_aniso": len(aniso_rows)}


def run_all() -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    p = ClassHCementParams()
    t_start = time.perf_counter()

    print("[1/5] Running Study 1: Kutchko (2008) & Huerta/Walsh experimental benchmarks...")
    s1 = run_study_1_validation(p)
    print(f"      Brine RMSE={s1['kutchko_brine_rmse_mm']:.3f} mm (30y={s1['brine_30yr_sim_mm']:.2f} mm), "
          f"scCO2 RMSE={s1['kutchko_scco2_rmse_mm']:.3f} mm (30y={s1['scco2_30yr_sim_mm']:.2f} mm), "
          f"Huerta/Walsh acc={s1['huerta_walsh_accuracy']*100:.1f}%")

    print("[2/5] Running Study 2: High-res 2D annular 30-year ablation...")
    s2, _ = run_study_2_ablation_and_fields(p)
    for row in s2["cases"]:
        print(f"      {row['case']:30s}: {row['regime']:22s} a/H={row['final_a_ratio']:.3f} "
              f"w_m={row['final_w_mech_um']:.1f}um w_eff={row['final_w_eff_um']:.1f}um k={row['final_k_eff_uD']:.1f}uD")

    print("[3/5] Running Study 3: Casing-cement overpressure sweep...")
    s3 = run_study_3_pressure_sweep(p)
    print(f"      Completed {len(s3)} pressure-sweep simulations.")

    print("[4/5] Running Study 4: 56-point 2D dimensionless regime map...")
    s4 = run_study_4_regime_map(p)
    print(f"      Regime counts across 56 runs: {s4['regime_counts']}")

    print("[5/5] Running Study 5: 4-level mesh convergence + frequency & stress-anisotropy audits...")
    s5 = run_study_5_mesh_and_sensitivity(p)
    for mrow in s5["mesh_convergence"]:
        print(f"      {mrow['mesh_level']:16s}: h/ell={mrow['h_min_over_ell']:.3f} "
              f"scCO2 a/H={mrow['scco2_a_ratio']:.3f} Brine a/H={mrow['brine_a_ratio']:.3f}")

    total_s = time.perf_counter() - t_start
    summary = {
        "total_runtime_s": round(total_s, 1),
        "study1_validation": s1,
        "study2_ablation": s2,
        "study4_regime_map": s4,
        "study5_mesh": s5["mesh_convergence"],
    }
    with open(os.path.join(RESULTS_DIR, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL 5 STUDIES COMPLETED IN {total_s:.1f} s -> {RESULTS_DIR}")
    return summary


if __name__ == "__main__":
    run_all()
