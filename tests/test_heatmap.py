"""Tests for heatmap generation, caching, and resonance frequency overlay across channels using pytest."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from kt_analysis.config import get_figure_path, get_processed_data_path
from kt_analysis.fitting import FitResult
from kt_analysis.heatmap import (
    generate_all_heatmaps,
    generate_heatmap,
    load_heatmap_data,
    normalize_channel,
)


@pytest.fixture
def mock_fit() -> FitResult:
    """Fixture providing a mock FitResult for testing heatmap overlays."""
    return FitResult(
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


def test_normalize_channel():
    """Test channel identifier normalization."""
    assert normalize_channel("10nm") == "10nm"
    assert normalize_channel("10") == "10nm"
    assert normalize_channel(folder="10nm_cooldown") == "10nm"
    assert normalize_channel("15nm") == "15nm"
    assert normalize_channel(folder="15nm_cooldown") == "15nm"
    assert normalize_channel("20nm") == "20nm"
    assert normalize_channel("20") == "20nm"
    assert normalize_channel(folder="20nm_cooldown") == "20nm"

    with pytest.raises(ValueError):
        normalize_channel()
    with pytest.raises(ValueError):
        normalize_channel("unknown_channel")


def test_generate_heatmap_with_mock_fit(mock_fit):
    """Test heatmap generation with explicitly passed mock FitResult."""
    test_out = "test_heatmap_output.png"
    out_file = get_figure_path(test_out)
    if out_file.exists():
        out_file.unlink()

    fig = generate_heatmap(
        channel="15nm",
        fit_data=mock_fit,
        overlay_fits=True,
        save_fig=True,
        show_plots=False,
        output_filename=test_out,
        save_data=False,
        progress=False,
    )
    assert isinstance(fig, plt.Figure)
    assert out_file.exists()
    out_file.unlink()
    plt.close(fig)


def test_generate_heatmap_overlay_false():
    """Test heatmap generation with overlay_fits=False."""
    fig = generate_heatmap(
        channel="15nm",
        overlay_fits=False,
        save_fig=False,
        save_data=False,
        show_plots=False,
        progress=False,
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_generate_heatmap_dict_fit_data(mock_fit):
    """Test heatmap generation accepting dict fit data."""
    fig = generate_heatmap(
        channel="15nm",
        fit_data=mock_fit.to_dict(),
        overlay_fits=True,
        save_fig=False,
        save_data=False,
        show_plots=False,
        progress=False,
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.mark.parametrize("ch", ["10nm", "20nm"])
def test_generate_heatmap_channels(ch):
    """Test heatmap generation for 10 nm and 20 nm channels."""
    fig = generate_heatmap(
        channel=ch,
        overlay_fits=True,
        save_fig=False,
        save_data=False,
        show_plots=False,
        progress=False,
    )
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.mark.parametrize("ch", ["10nm", "15nm", "20nm"])
def test_load_heatmap_data(ch):
    """Test loading simplified processed .npy heatmap datasets."""
    data = load_heatmap_data(ch)
    assert isinstance(data, dict)

    expected_keys = {"T (K)", "P (Torr)", "f (Hz)", "direct (V)", "cross (V)", "channel"}
    assert set(data.keys()) == expected_keys
    assert data["channel"] == ch

    assert np.iscomplexobj(data["direct (V)"])
    assert np.iscomplexobj(data["cross (V)"])
    assert len(data["T (K)"]) == data["direct (V)"].shape[0]
    assert len(data["f (Hz)"]) == data["direct (V)"].shape[1]
    assert len(data["P (Torr)"]) == len(data["T (K)"])


def test_generate_heatmap_cached():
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
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_generate_all_heatmaps():
    """Test generate_all_heatmaps convenience function."""
    figs = generate_all_heatmaps(
        channels=["10nm"],
        save_fig=False,
        save_data=False,
        show_plots=False,
        progress=False,
        use_cached_data=True,
    )
    assert "10nm" in figs
    assert isinstance(figs["10nm"], plt.Figure)
    plt.close(figs["10nm"])


def test_save_complex_data():
    """Test that generated heatmap data saves simplified complex direct and cross data."""
    test_file = "test_heatmap_complex.npy"
    out_path = get_processed_data_path(test_file)
    if out_path.exists():
        out_path.unlink()

    try:
        fig = generate_heatmap(
            channel="10nm",
            save_fig=False,
            save_data=True,
            data_filename=test_file,
            use_cached_data=False,
            progress=False,
        )
        plt.close(fig)

        assert out_path.exists()
        data = np.load(out_path, allow_pickle=True).item()

        expected_keys = {"T (K)", "P (Torr)", "f (Hz)", "direct (V)", "cross (V)", "channel"}
        assert set(data.keys()) == expected_keys

        assert np.iscomplexobj(data["direct (V)"])
        assert np.iscomplexobj(data["cross (V)"])
        assert data["channel"] == "10nm"
        assert len(data["T (K)"]) == data["direct (V)"].shape[0]
        assert len(data["f (Hz)"]) == data["direct (V)"].shape[1]
    finally:
        if out_path.exists():
            out_path.unlink()
