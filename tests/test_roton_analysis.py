"""
Unit tests for 2D roton activation gap analysis, frequency calibration, and bulk matching.
"""

import unittest
import numpy as np

from kt_analysis.roton_analysis import (
    A_ROT_THEO,
    calibrate_f01_0_bulk,
    optimize_f02_0_for_roton_gap,
    roton_2d_density,
    roton_channel_density,
    scan_roton_gaps,
)
from kt_analysis.superfluid_density import ReferenceThermodynamics


class TestRotonAnalysis(unittest.TestCase):
    """Test roton analysis algorithms and closed-form optimizations."""

    def test_roton_model_physics(self):
        """Verify theoretical roton density values and scaling."""
        # At T = 1.5 K, gap = 5.0 K:
        T = 1.5
        gap = 5.0
        rhon_2d = roton_2d_density(T, gap, prefactor=1.0)
        self.assertGreater(rhon_2d, 0.0)

        # Volumetric conversion for 10 nm channel:
        rhon_10nm = roton_channel_density(T, gap, Dc_nm=10.0, prefactor=1.0)
        self.assertAlmostEqual(rhon_10nm, rhon_2d / 1e-8, delta=1e-5)

        # Check Arrhenius slope d(ln(rhon * sqrt(T))) / d(1/T) = -gap
        T1, T2 = 1.4, 1.6
        y1 = np.log(roton_2d_density(T1, gap) * np.sqrt(T1))
        y2 = np.log(roton_2d_density(T2, gap) * np.sqrt(T2))
        slope = (y2 - y1) / (1.0 / T2 - 1.0 / T1)
        self.assertAlmostEqual(slope, -gap, delta=0.01)

    def test_calibrate_f01_0_bulk_synthetic(self):
        """Verify calibrate_f01_0_bulk recovers exact known f01_0."""
        ref = ReferenceThermodynamics.get_instance()
        T = np.linspace(1.3, 1.8, 50)
        rho = ref.total_density(T)
        rhos_ref = ref.superfluid_density(T)

        true_f01_0 = 740.0
        # Perfect synthetic data
        f01 = true_f01_0 * np.sqrt(rhos_ref / rho)

        f01_0_fit, rmse, rel_err = calibrate_f01_0_bulk(T, f01, T_min=1.3, T_max=1.8)
        self.assertAlmostEqual(f01_0_fit, true_f01_0, delta=1e-3)
        self.assertAlmostEqual(rmse, 0.0, delta=1e-4)
        self.assertAlmostEqual(rel_err, 0.0, delta=1e-5)

    def test_optimize_f02_0_exact_recovery(self):
        """Verify optimize_f02_0_for_roton_gap recovers exact f02_0 from synthetic 2D rotons."""
        ref = ReferenceThermodynamics.get_instance()
        T = np.linspace(1.35, 1.65, 40)
        rho = ref.total_density(T)
        rhos_ref = ref.superfluid_density(T)

        f01_0 = 740.0
        f02_0 = 990.0
        gap = 5.4
        Dc_nm = 10.0

        f01 = f01_0 * np.sqrt(rhos_ref / rho)
        rhosb = rho * (f01**2) / (f01_0**2)

        # Synthetic excess normal fluid from 2D roton model
        drhos = roton_channel_density(T, gap, Dc_nm=Dc_nm, prefactor=1.0)
        rhosc = rhosb - drhos

        # Synthesize f02: rhosc = lambda * rho * (f02^2 - f01^2)
        lambda_true = 1.0 / (f02_0**2 - f01_0**2)
        f02 = np.sqrt(f01**2 + rhosc / (lambda_true * rho))

        res = optimize_f02_0_for_roton_gap(
            T, f01, f02, f01_0, Dc_nm, gap_K=gap, fit_prefactor=False
        )
        self.assertAlmostEqual(res.f02_0, f02_0, delta=0.01)
        self.assertAlmostEqual(res.rmse_linear, 0.0, delta=1e-3)
        self.assertAlmostEqual(res.r2_linear, 1.0, delta=1e-3)

    def test_scan_roton_gaps(self):
        """Verify scan_roton_gaps returns expected result list and gap progression."""
        ref = ReferenceThermodynamics.get_instance()
        T = np.linspace(1.35, 1.65, 20)
        rho = ref.total_density(T)
        rhos_ref = ref.superfluid_density(T)

        f01_0 = 740.0
        f02_0 = 990.0
        f01 = f01_0 * np.sqrt(rhos_ref / rho)
        f02 = f02_0 * np.sqrt(rhos_ref / rho)

        gaps = np.array([5.0, 5.5, 6.0, 6.5])
        results = scan_roton_gaps(T, f01, f02, f01_0, Dc_nm=10.0, gaps=gaps)
        self.assertEqual(len(results), 4)
        for i, g in enumerate(gaps):
            self.assertAlmostEqual(results[i].gap_K, g)
            self.assertTrue(np.isfinite(results[i].f02_0))

    def test_self_consistent_calibration_all_channels(self):
        """Verify self-consistent calibration succeeds on 10nm, 15nm, and 20nm with <1% median error."""
        from kt_analysis.roton_analysis import optimize_self_consistent_calibration

        expected_f01_ranges = {
            "10nm": (730.0, 770.0),
            "15nm": (1030.0, 1080.0),
            "20nm": (1120.0, 1170.0),
        }

        for ch, (f_min, f_max) in expected_f01_ranges.items():
            cal = optimize_self_consistent_calibration(ch)
            self.assertGreaterEqual(cal.f01_0, f_min)
            self.assertLessEqual(cal.f01_0, f_max)
            # Median relative error against bulk reference must be < 1.0%
            self.assertLess(cal.rel_err_bulk, 0.01)
            # Exponent must be physically consistent with 3D XY universality (~0.67)
            self.assertGreater(cal.critical_exponent, 0.65)
            self.assertLess(cal.critical_exponent, 0.70)

    def test_roton_gap_multi_channel_consistency(self):
        """Verify 2D roton activation gap minimum is consistent around ~5.0 K across 10nm, 15nm, 20nm."""
        from kt_analysis.roton_analysis import (
            align_channel_runs,
            optimize_self_consistent_calibration,
            scan_roton_gaps,
        )

        dc_map = {"10nm": 10.0, "15nm": 15.0, "20nm": 20.0}
        gaps = np.linspace(4.8, 5.5, 15)

        for ch in ["10nm", "15nm", "20nm"]:
            cal = optimize_self_consistent_calibration(ch)
            comb, _ = align_channel_runs(ch, cal)
            res = scan_roton_gaps(
                comb["T"], comb["f01"], comb["f02"], cal.f01_0, dc_map[ch],
                gaps=gaps, fit_prefactor=False, T_min=1.35, T_max=1.70,
            )
            best = min(res, key=lambda x: x.rmse_linear)
            self.assertGreaterEqual(best.gap_K, 4.8)
            self.assertLessEqual(best.gap_K, 5.3)
            self.assertGreater(best.r2_linear, 0.95)


if __name__ == "__main__":
    unittest.main()
