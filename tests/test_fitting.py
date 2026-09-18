"""Unit tests for unified resonance fitting and mode selection."""

import unittest
import numpy as np
from lmfit import Model

from kt_analysis.fitting import (
    FitResult,
    discover_and_sort_sweeps,
    evaluate_mode_selection,
    joint_double_lorentzFit_bg,
    joint_single_lorentzFit_bg,
    lorentzFit_nobg,
)


class TestFitting(unittest.TestCase):
    def test_discover_and_sort_sweeps(self):
        """Verify sweeps are discovered and sorted monotonically in temperature."""
        files, Ts = discover_and_sort_sweeps("10nm_cooldown", recalT=True, ascending=True)
        self.assertGreater(len(files), 0)
        self.assertEqual(len(Ts), len(files))
        self.assertTrue(np.all(np.diff(Ts) >= 0))
        self.assertLess(Ts[0], 1.3)
        self.assertGreater(Ts[-1], 2.15)

    def test_joint_models_evaluation(self):
        """Verify joint 4-channel models return expected 4 outputs with equal shapes."""
        f = np.linspace(50, 1500, 500)
        Xd, Yd, Xc, Yc = joint_double_lorentzFit_bg(
            f=f,
            f01=600.0,
            f02=800.0,
            gamma1=20.0,
            gamma2=30.0,
            A1_d=0.01,
            A2_d=0.02,
            phi1_d=0.0,
            phi2_d=0.0,
            A3_d=0.01,
            A4_d=0.02,
            phi3_d=0.0,
            phi4_d=0.0,
            a1_d=0.0,
            b1_d=0.0,
            c1_d=0.0,
            a2_d=0.0,
            b2_d=0.0,
            c2_d=0.0,
            a3_d=0.0,
            b3_d=0.0,
            c3_d=0.0,
            a4_d=0.0,
            b4_d=0.0,
            c4_d=0.0,
            A1_c=0.03,
            A2_c=0.02,
            phi1_c=0.0,
            phi2_c=0.0,
            A3_c=0.02,
            A4_c=-0.02,
            phi3_c=0.0,
            phi4_c=0.0,
            a1_c=0.0,
            b1_c=0.0,
            c1_c=0.0,
            a2_c=0.0,
            b2_c=0.0,
            c2_c=0.0,
            a3_c=0.0,
            b3_c=0.0,
            c3_c=0.0,
            a4_c=0.0,
            b4_c=0.0,
            c4_c=0.0,
        )
        self.assertEqual(len(Xd), len(f))
        self.assertEqual(len(Yd), len(f))
        self.assertEqual(len(Xc), len(f))
        self.assertEqual(len(Yc), len(f))

    def test_mode_selection_criteria(self):
        """Verify evaluate_mode_selection selects 2 modes when warranted and 1 mode otherwise."""
        f = np.linspace(50, 1500, 300)
        m_double = Model(joint_double_lorentzFit_bg, independent_vars=["f"])
        m_single = Model(joint_single_lorentzFit_bg, independent_vars=["f"])

        Xd_true, Yd_true, Xc_true, Yc_true = joint_double_lorentzFit_bg(
            f=f,
            f01=400.0,
            f02=600.0,
            gamma1=15.0,
            gamma2=20.0,
            A1_d=0.02,
            A2_d=0.02,
            phi1_d=0.0,
            phi2_d=0.0,
            A3_d=0.02,
            A4_d=0.02,
            phi3_d=0.0,
            phi4_d=0.0,
            a1_d=0.0,
            b1_d=0.0,
            c1_d=0.0,
            a2_d=0.0,
            b2_d=0.0,
            c2_d=0.0,
            a3_d=0.0,
            b3_d=0.0,
            c3_d=0.0,
            a4_d=0.0,
            b4_d=0.0,
            c4_d=0.0,
            A1_c=0.03,
            A2_c=0.03,
            phi1_c=0.0,
            phi2_c=0.0,
            A3_c=0.03,
            A4_c=-0.03,
            phi3_c=0.0,
            phi4_c=0.0,
            a1_c=0.0,
            b1_c=0.0,
            c1_c=0.0,
            a2_c=0.0,
            b2_c=0.0,
            c2_c=0.0,
            a3_c=0.0,
            b3_c=0.0,
            c3_c=0.0,
            a4_c=0.0,
            b4_c=0.0,
            c4_c=0.0,
        )
        np.random.seed(42)
        noise = 1e-4 * (np.random.randn(len(f)) + 1j * np.random.randn(len(f)))
        data = (Xd_true + noise, Yd_true + noise, Xc_true + noise, Yc_true + noise)

        p_d = m_double.make_params(
            f01=390.0,
            f02=610.0,
            gamma1=15.0,
            gamma2=20.0,
            A1_d=0.02,
            A2_d=0.02,
            phi1_d=0.0,
            phi2_d=0.0,
            A3_d=0.02,
            A4_d=0.02,
            phi3_d=0.0,
            phi4_d=0.0,
            a1_d=0.0,
            b1_d=0.0,
            c1_d=0.0,
            a2_d=0.0,
            b2_d=0.0,
            c2_d=0.0,
            a3_d=0.0,
            b3_d=0.0,
            c3_d=0.0,
            a4_d=0.0,
            b4_d=0.0,
            c4_d=0.0,
            A1_c=0.03,
            A2_c=0.03,
            phi1_c=0.0,
            phi2_c=0.0,
            A3_c=0.03,
            A4_c=-0.03,
            phi3_c=0.0,
            phi4_c=0.0,
            a1_c=0.0,
            b1_c=0.0,
            c1_c=0.0,
            a2_c=0.0,
            b2_c=0.0,
            c2_c=0.0,
            a3_c=0.0,
            b3_c=0.0,
            c3_c=0.0,
            a4_c=0.0,
            b4_c=0.0,
            c4_c=0.0,
        )
        res_d = m_double.fit(data, p_d, f=f)

        p_s = m_single.make_params(
            f01=400.0,
            gamma1=20.0,
            A1_d=0.02,
            phi1_d=0.0,
            a1_d=0.0,
            b1_d=0.0,
            c1_d=0.0,
            a2_d=0.0,
            b2_d=0.0,
            c2_d=0.0,
            A3_d=0.02,
            phi3_d=0.0,
            a3_d=0.0,
            b3_d=0.0,
            c3_d=0.0,
            a4_d=0.0,
            b4_d=0.0,
            c4_d=0.0,
            A1_c=0.03,
            phi1_c=0.0,
            a1_c=0.0,
            b1_c=0.0,
            c1_c=0.0,
            a2_c=0.0,
            b2_c=0.0,
            c2_c=0.0,
            A3_c=0.03,
            phi3_c=0.0,
            a3_c=0.0,
            b3_c=0.0,
            c3_c=0.0,
            a4_c=0.0,
            b4_c=0.0,
            c4_c=0.0,
        )
        res_s = m_single.fit(data, p_s, f=f)

        n_modes, best_res = evaluate_mode_selection(res_d, res_s, fcut=1500)
        self.assertEqual(n_modes, 2)
        self.assertAlmostEqual(best_res.params["f01"].value, 400.0, delta=5.0)
        self.assertAlmostEqual(best_res.params["f02"].value, 600.0, delta=5.0)

    def test_fitresult_nan_handling(self):
        """Verify FitResult handles np.nan for single-mode steps and serializes properly."""
        res = FitResult(
            T=np.array([1.5, 2.16, 2.17]),
            P=np.array([0.0, 0.0, 0.0]),
            f01_dir=np.array([1000.0, 350.0, 250.0]),
            f02_dir=np.array([1200.0, 420.0, np.nan]),
            f01_cr=np.array([1000.0, 350.0, 250.0]),
            f02_cr=np.array([1200.0, 420.0, np.nan]),
            Q1_dir=np.array([500.0, 20.0, 10.0]),
            Q2_dir=np.array([600.0, 15.0, np.nan]),
            Q1_cr=np.array([500.0, 20.0, 10.0]),
            Q2_cr=np.array([600.0, 15.0, np.nan]),
        )
        d = res.to_dict()
        self.assertTrue(np.isnan(d["f02_dir (Hz)"][2]))
        self.assertTrue(np.isnan(d["Q2_dir"][2]))
        res_loaded = FitResult.from_dict(d)
        self.assertTrue(np.isnan(res_loaded.f02_dir[2]))


if __name__ == "__main__":
    unittest.main()
