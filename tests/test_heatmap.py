"""Unit tests for heatmap generation, caching, and resonance frequency overlay across channels."""

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kt_analysis.config import get_figure_path, get_processed_data_path
from kt_analysis.fitting import FitResult
from kt_analysis.heatmap import (
    generate_all_heatmaps,
    generate_heatmap,
    load_heatmap_data,
    normalize_channel,
)


class TestHeatmap(unittest.TestCase):
    def setUp(self):
        self.mock_fit = FitResult(
            T=np.array([1.3, 1.6, 1.9, 2.15]),
            P=np.array([0.0, 0.0, 0.0, 0.0]),
            f01_dir=np.array([1030.0, 950.0, 800.0, 300.0]),
            f02_dir=np.array([1220.0, 1150.0, 980.0, 450.0]),
            f01_cr=np.array([1030.0, 950.0, 800.0, 300.0]),
            f02_cr=np.array([1220.0, 1150.0, 980.0, 450.0]),
            Q1_dir=np.array([500.0, 300.0, 100.0, 10.0]),
            Q2_dir=np.array([600.0, 350.0, 120.0, 15.0]),
            Q1_cr=np.array([500.0, 300.0, 100.0, 10.0]),
            Q2_cr=np.array([600.0, 350.0, 120.0, 15.0]),
        )

    def test_normalize_channel(self):
        """Test channel identifier normalization."""
        self.assertEqual(normalize_channel("10nm"), "10nm")
        self.assertEqual(normalize_channel("10"), "10nm")
        self.assertEqual(normalize_channel(folder="10nm_cooldown"), "10nm")
        self.assertEqual(normalize_channel("15nm"), "15nm")
        self.assertEqual(normalize_channel(folder="15nm_cooldown"), "15nm")
        self.assertEqual(normalize_channel("20nm"), "20nm")
        self.assertEqual(normalize_channel("20"), "20nm")
        self.assertEqual(normalize_channel(folder="20nm_cooldown"), "20nm")

    def test_generate_heatmap_with_mock_fit(self):
        """Test heatmap generation with explicitly passed mock FitResult."""
        test_out = "test_heatmap_output.png"
        out_file = get_figure_path(test_out)
        if out_file.exists():
            out_file.unlink()

        fig = generate_heatmap(
            fit_data=self.mock_fit,
            overlay_fits=True,
            save_fig=True,
            show_plots=False,
            output_filename=test_out,
            save_data=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(out_file.exists())
        out_file.unlink()
        plt.close(fig)

    def test_generate_heatmap_overlay_false(self):
        """Test heatmap generation with overlay_fits=False."""
        fig = generate_heatmap(
            overlay_fits=False,
            save_fig=False,
            save_data=False,
            show_plots=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_generate_heatmap_dict_fit_data(self):
        """Test heatmap generation accepting dict fit data."""
        fig = generate_heatmap(
            fit_data=self.mock_fit.to_dict(),
            overlay_fits=True,
            save_fig=False,
            save_data=False,
            show_plots=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_generate_heatmap_10nm(self):
        """Test heatmap generation for 10 nm channel."""
        fig = generate_heatmap(
            channel="10nm",
            overlay_fits=True,
            save_fig=False,
            save_data=False,
            show_plots=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_generate_heatmap_20nm(self):
        """Test heatmap generation for 20 nm channel."""
        fig = generate_heatmap(
            channel="20nm",
            overlay_fits=True,
            save_fig=False,
            save_data=False,
            show_plots=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_load_heatmap_data(self):
        """Test loading processed .npy heatmap datasets."""
        for ch in ["10nm", "15nm", "20nm"]:
            data = load_heatmap_data(ch)
            self.assertIsInstance(data, dict)
            self.assertIn("T", data)
            self.assertIn("f", data)
            self.assertIn("direct", data)
            self.assertIn("cross", data)
            self.assertEqual(len(data["T"]), data["direct"].shape[0])
            self.assertEqual(len(data["f"]), data["direct"].shape[1])

    def test_generate_heatmap_cached(self):
        """Test generating heatmap using cached .npy data."""
        fig = generate_heatmap(
            channel="15nm",
            use_cached_data=True,
            overlay_fits=True,
            save_fig=False,
            save_data=False,
            show_plots=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_generate_all_heatmaps(self):
        """Test generate_all_heatmaps convenience function."""
        figs = generate_all_heatmaps(
            channels=["10nm"],
            save_fig=False,
            save_data=False,
            show_plots=False,
            progress=False,
            use_cached_data=True,
        )
        self.assertIn("10nm", figs)
        self.assertIsInstance(figs["10nm"], plt.Figure)
        plt.close(figs["10nm"])


if __name__ == "__main__":
    unittest.main()
