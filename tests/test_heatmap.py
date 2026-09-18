"""Unit tests for heatmap generation and resonance frequency overlay."""

import unittest
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from kt_analysis.config import get_figure_path, get_processed_data_path
from kt_analysis.fitting import FitResult
from kt_analysis.heatmap import generate_heatmap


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
            show_plots=False,
            progress=False,
        )
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()

