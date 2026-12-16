"""Unit tests verifying physics, stoichiometry, Miehe spectral split, Kutchko (2008)
and Huerta/Walsh (2013-2016) benchmarks, and 2D annular coupled phase-field fracture."""
import unittest
import numpy as np
from src.params import (
    ClassHCementParams,
    KUTCHKO_2008_BRINE,
    KUTCHKO_2008_SCCO2,
    HUERTA_WALSH_FRACTURE_DATA,
)
from src.reactive_transport import (
    compute_porosity,
    compute_mechanical_fields,
    simulate_1d_kutchko_benchmark,
    predict_fracture_sealing_map,
)
from src.fem_annulus import (
    build_annular_mesh,
    miehe_spectral_split_2d,
    solve_mechanics_step,
)
from src.coupled_wellbore import run_coupled_wellbore_simulation


class TestWellborePhysics(unittest.TestCase):
    def setUp(self):
        self.p = ClassHCementParams()

    def test_porosity_and_modulus_limits(self):
        """Carbonation lowers porosity & stiffens E; full C-S-H leaching raises porosity & cuts E."""
        p = self.p
        # Pristine
        phi0 = compute_porosity(np.array([p.s_CH0]), np.array([0.0]), np.array([p.s_CSH0]), p)[0]
        E0, Gc0, ec0 = compute_mechanical_fields(np.array([phi0]), np.array([p.s_CSH0]), np.array([0.0]), p)
        self.assertAlmostEqual(phi0, p.phi_0, places=6)
        self.assertAlmostEqual(E0[0], p.E_0, places=2)
        self.assertAlmostEqual(Gc0[0], p.G_c0, places=6)
        self.assertAlmostEqual(ec0[0], 0.0, places=9)

        # Pure portlandite carbonation (self-sealing densification)
        phi_carb = compute_porosity(np.array([0.0]), np.array([p.s_CH0 + 1.5]), np.array([p.s_CSH0 - 0.5]), p)[0]
        E_carb, _, _ = compute_mechanical_fields(np.array([phi_carb]), np.array([p.s_CSH0 - 0.5]), np.array([p.s_CH0 + 1.5]), p)
        self.assertLess(phi_carb, p.phi_0)
        self.assertGreater(E_carb[0], p.E_0 * 1.05)

        # Severe acid-brine leaching (matches Mason et al. 2013 -75% to -84% modulus drop)
        phi_leach = compute_porosity(np.array([0.0]), np.array([0.0]), np.array([0.0]), p)[0]
        E_leach, Gc_leach, ec_leach = compute_mechanical_fields(np.array([phi_leach]), np.array([0.0]), np.array([0.0]), p)
        self.assertGreater(phi_leach, 0.45)
        self.assertLess(E_leach[0] / p.E_0, 0.25)
        self.assertAlmostEqual(Gc_leach[0] / p.G_c0, p.chi_min, places=4)
        self.assertLess(ec_leach[0], -1.5e-3)

    def test_miehe_spectral_split_identities(self):
        """Verify C_plus + C_minus == C_full, pure tension degrades 100%, pure compression degrades 0%."""
        lam = np.array([[6.0e9, 6.0e9]])
        mu = np.array([[7.5e9, 7.5e9]])

        # Mixed shear + tension
        exx = np.array([[2e-4, -3e-4]])
        eyy = np.array([[1e-4, -2e-4]])
        exy = np.array([[1.5e-4, 0.0]])
        psi_p, psi_m, Cp, Cm, Cf = miehe_spectral_split_2d(exx, eyy, exy, lam, mu)
        np.testing.assert_allclose(Cp + Cm, Cf, rtol=1e-10, atol=1e-3)

        # Element 1 is purely compressive: psi_plus must be zero, C_plus must be zero
        self.assertAlmostEqual(float(psi_p[0, 1]), 0.0, places=8)
        self.assertGreater(float(psi_m[0, 1]), 0.0)
        np.testing.assert_allclose(Cp[0, 1], np.zeros((3, 3)), atol=1e-6)

        # Purely tensile biaxial strain: psi_minus must be zero, C_plus == C_full
        psi_pt, psi_mt, Cpt, _, Cft = miehe_spectral_split_2d(
            np.array([[3e-4]]), np.array([[2e-4]]), np.array([[0.5e-4]]),
            np.array([[6.0e9]]), np.array([[7.5e9]])
        )
        self.assertAlmostEqual(float(psi_mt[0, 0]), 0.0, places=8)
        np.testing.assert_allclose(Cpt[0, 0], Cft[0, 0], rtol=1e-10, atol=1e-3)

    def test_kutchko_2008_benchmark(self):
        """Verify 1D reactive-transport solver reproduces Kutchko (2008) brine & scCO2 trends."""
        t_eval = np.append(KUTCHKO_2008_BRINE["days"], 30.0 * 365.25)
        res_b = simulate_1d_kutchko_benchmark(t_eval, mode="brine", p=self.p)
        res_s = simulate_1d_kutchko_benchmark(t_eval, mode="scco2", p=self.p)

        # scCO2 penetrates deeper than CO2-saturated brine (Kutchko 2008 key finding)
        self.assertGreater(res_s["depths_mm"][-1], res_b["depths_mm"][-1])
        # 30-year predictions within realistic experimental band around 1.00 mm (brine) & 1.68 mm (scCO2)
        self.assertTrue(0.75 <= res_b["depths_mm"][-1] <= 1.35, f"Brine 30yr={res_b['depths_mm'][-1]:.3f} mm")
        self.assertTrue(1.25 <= res_s["depths_mm"][-1] <= 2.20, f"scCO2 30yr={res_s['depths_mm'][-1]:.3f} mm")

        # Verify 3-zone structure in brine at 365 days: leached rim has lower CC than carbonated peak
        prof = res_b["profiles"][365.0]
        self.assertGreater(np.max(prof["s_CC"]), 2.5)
        self.assertLess(prof["s_CC"][0], np.max(prof["s_CC"]))

    def test_huerta_walsh_fracture_classification(self):
        """Verify Da_seal classifies >=90% of Huerta/Walsh fractured-cement outcomes."""
        w = np.array([row[0] for row in HUERTA_WALSH_FRACTURE_DATA])
        tau = np.array([row[1] for row in HUERTA_WALSH_FRACTURE_DATA])
        y = np.array([row[2] for row in HUERTA_WALSH_FRACTURE_DATA])
        Da, prob = predict_fracture_sealing_map(w, tau, self.p)
        pred = (prob >= 0.5).astype(int)
        acc = float(np.mean(pred == y))
        self.assertGreaterEqual(acc, 0.90, f"Accuracy={acc:.2f}, Da={Da}")

    def test_2d_annular_self_sealing_vs_breach(self):
        """Verify 2D coupled annular solver distinguishes safe self-sealing from breach."""
        mesh = build_annular_mesh(self.p, nr_cem=18, nr_rock=6, nt=20)
        # Low cyclic pressure + closed scCO2 carbonation -> safe/self-sealing
        res_safe = run_coupled_wellbore_simulation(
            p=self.p, mesh=mesh, years=30.0, n_steps=12,
            delta_P_MPa=4.0, cycles_per_year=2.0, gamma_leach=0.05,
            notch_ratio=0.10, crack_open_scale=0.5,
        )
        # High cyclic pressure + aggressive acid-brine leaching -> deeper crack & higher permeability
        res_sev = run_coupled_wellbore_simulation(
            p=self.p, mesh=mesh, years=30.0, n_steps=12,
            delta_P_MPa=24.0, cycles_per_year=12.0, gamma_leach=0.95,
            notch_ratio=0.16, crack_open_scale=1.5,
        )
        self.assertGreater(res_sev["final_a_ratio"], res_safe["final_a_ratio"])
        self.assertGreater(res_sev["final_k_eff_uD"], res_safe["final_k_eff_uD"])


if __name__ == "__main__":
    unittest.main()
