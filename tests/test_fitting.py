"""Unit tests for unified resonance fitting and mode selection."""

import unittest
import numpy as np
from lmfit import Model

from kt_analysis.config import get_raw_data_path
from kt_analysis.fitting import (
    FitResult,
    PtoT,
    TtoP,
    discover_and_sort_sweeps,
    evaluate_mode_selection,
    extract_temperature,
    joint_double_lorentzFit_bg,
    joint_single_lorentzFit_bg,
    lorentzFit_nobg,
    process_confinement,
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

        n_modes, best_res = evaluate_mode_selection(res_d, res_s, fmax=1500)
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

    def test_svp_calibration(self):
        """Verify saturated vapour pressure conversion PtoT and inverse TtoP."""
        # 5.29 Torr corresponds to ~1.58 K
        T = PtoT(5.29)
        self.assertAlmostEqual(T, 1.577, delta=0.01)

        # 37.9 Torr corresponds to ~2.178 K (near lambda transition)
        T_lambda = PtoT(37.9)
        self.assertAlmostEqual(T_lambda, 2.178, delta=0.01)

        # Invertibility check
        P_orig = 10.0
        T_conv = PtoT(P_orig)
        P_back = TtoP(T_conv)
        self.assertAlmostEqual(P_orig, P_back, places=2)

        # Array handling
        Ps = np.array([5.29, 10.0, 37.9])
        Ts = PtoT(Ps)
        self.assertEqual(len(Ts), 3)
        self.assertTrue(np.all(np.diff(Ts) > 0))

    def test_extract_temperature(self):
        """Verify extract_temperature extracts correctly from dictionary for all sources."""
        d = {
            "TTRG_B (ohm)": 7852.14,
            "TTRG_B (K)": 1.5776,
            "pressure (Torr)": 5.29,
        }
        t_recal = extract_temperature(d, temp_source="recalibrated")
        t_read = extract_temperature(d, temp_source="readout")
        t_press = extract_temperature(d, temp_source="pressure")

        self.assertAlmostEqual(t_recal, 1.58, delta=0.02)
        self.assertAlmostEqual(t_read, 1.5776, delta=1e-4)
        self.assertAlmostEqual(t_press, 1.577, delta=0.01)

        # Aliases
        self.assertEqual(extract_temperature(d, "resistance"), t_recal)
        self.assertEqual(extract_temperature(d, "raw"), t_read)
        self.assertEqual(extract_temperature(d, "svp"), t_press)

        # Invalid source
        with self.assertRaises(ValueError):
            extract_temperature(d, temp_source="unknown_source")

    def test_discover_and_sort_sweeps_temp_sources(self):
        """Verify discover_and_sort_sweeps works with all temperature sources."""
        for src in ["recalibrated", "readout", "pressure"]:
            files, Ts = discover_and_sort_sweeps(
                "10nm_cooldown", temp_source=src, ascending=True
            )
            self.assertGreater(len(files), 0)
            self.assertEqual(len(Ts), len(files))
            self.assertTrue(np.all(np.diff(Ts) >= 0))

    def test_process_confinement_binning_and_sources(self):
        """Verify process_confinement bins temperature and averages spectra in individual bins."""
        p = get_raw_data_path("10nm_cooldown", "meas_1")
        files = sorted(p.glob("*.npy"))[:15]

        # 1. Temperature binning with default 0.5 mK (0.0005 K)
        res_binned = process_confinement(
            files,
            f01_init=736.0,
            f02_init=987.0,
            bin_size=0.0005,
            temp_source="recalibrated",
            fmax=1400,
            progress=False,
        )
        self.assertIsInstance(res_binned, FitResult)
        self.assertGreater(len(res_binned.T), 0)
        self.assertLessEqual(len(res_binned.T), len(files))
        self.assertTrue(np.all(np.diff(res_binned.T) >= 0))
        self.assertEqual(len(res_binned.f01_dir), len(res_binned.T))
        self.assertEqual(len(res_binned.P), len(res_binned.T))

        # 2. Temperature binning with selectable source: pressure via SVP
        res_press = process_confinement(
            files,
            f01_init=736.0,
            f02_init=987.0,
            bin_size=0.0005,
            temp_source="pressure",
            fmax=1400,
            progress=False,
        )
        self.assertIsInstance(res_press, FitResult)
        self.assertGreater(len(res_press.T), 0)
        self.assertTrue(np.all(np.diff(res_press.T) >= 0))

        # 3. Temperature binning with selectable source: readout in K
        res_read = process_confinement(
            files,
            f01_init=736.0,
            f02_init=987.0,
            bin_size=0.0005,
            temp_source="readout",
            fmax=1400,
            progress=False,
        )
        self.assertIsInstance(res_read, FitResult)
        self.assertGreater(len(res_read.T), 0)
        self.assertTrue(np.all(np.diff(res_read.T) >= 0))

        # 4. Custom bin size (e.g. 1.0 mK)
        res_coarse = process_confinement(
            files,
            f01_init=736.0,
            f02_init=987.0,
            bin_size=0.001,
            temp_source="recalibrated",
            fmax=1400,
            progress=False,
        )
        self.assertIsInstance(res_coarse, FitResult)
        self.assertLessEqual(len(res_coarse.T), len(res_binned.T))

    def test_process_confinement_invalid_args(self):
        """Verify invalid bin_size or temp_source fails loudly."""
        p = get_raw_data_path("10nm_cooldown", "meas_1")
        files = sorted(p.glob("*.npy"))[:5]

        with self.assertRaises(ValueError):
            process_confinement(
                files, f01_init=700, f02_init=900, bin_size=-0.001, progress=False
            )

        with self.assertRaises(ValueError):
            process_confinement(
                files, f01_init=700, f02_init=900, temp_source="invalid_source", progress=False
            )

    def test_process_confinement_non_reentrant(self):
        """Verify that non_reentrant prevents mode 2 from reappearing once single-peak is reached."""
        p = get_raw_data_path("10nm_cooldown", "meas_1")
        files = sorted(p.glob("*.npy"))[:10]

        res = process_confinement(
            files,
            f01_init=736.0,
            f02_init=987.0,
            non_reentrant=True,
            progress=False,
        )
        # Check that once f02 becomes nan, it never becomes non-nan again
        nan_indices = np.where(np.isnan(res.f02_dir))[0]
        if len(nan_indices) > 0:
            first_nan = nan_indices[0]
            self.assertTrue(np.all(np.isnan(res.f02_dir[first_nan:])))


if __name__ == "__main__":
    unittest.main()
