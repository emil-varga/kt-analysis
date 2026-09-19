"""Unit tests for AHNS dynamic scaling and KT transition calculations."""

import numpy as np
import pytest

from kt_analysis.ahns import (
    TKT_cal,
    ahns_2,
    interpolate_roton_2d,
    power_law,
    rhon_ch,
    subtract_background_dissipation,
)


def test_rhon_ch():
    """Verify 2D roton density increases with temperature."""
    T = np.array([1.5, 1.8, 2.0, 2.1])
    rhon = rhon_ch(T, gap=5.0)
    assert np.all(rhon > 0)
    # Roton excitation increases exponentially with temperature
    assert np.all(np.diff(rhon) > 0)


def test_tkt_cal_crossing():
    """Verify universal jump crossing calculation."""
    T = np.linspace(2.10, 2.18, 1000)
    # Line starting above universal line and ending below
    rhosb = np.linspace(25.0, 0.0, 1000)
    Dc_nm = 10.0

    tkt, rhos_tkt = TKT_cal(Dc_nm, rhosb, T, corr=False)
    assert not np.isnan(tkt)
    assert 2.10 < tkt < 2.18
    assert rhos_tkt > 0


def test_tkt_cal_no_crossing():
    """Verify TKT_cal returns NaN when no crossing exists."""
    T = np.linspace(2.10, 2.18, 100)
    rhosb = np.full_like(T, 1e6)  # Way above threshold

    tkt, rhos_tkt = TKT_cal(10.0, rhosb, T, corr=False)
    assert np.isnan(tkt)
    assert np.isnan(rhos_tkt)


def test_subtract_background_dissipation():
    """Verify background dissipation subtraction removes background and isolates peak."""
    T = np.linspace(2.0, 2.18, 100)
    # Synthetic 1/Q with background power law + peak at 2.16
    bg = 0.01 * np.abs(T - 2.1768) ** (-0.67) + 0.02
    peak = 0.1 * np.exp(-((T - 2.16) ** 2) / (0.005**2))
    raw_invQ = bg + peak

    Q1d = 1.0 / bg
    Q2c = 1.0 / raw_invQ
    f01d = np.full_like(T, 1000.0)
    f02c = np.full_like(T, 1000.0)

    invQdiff, invQ1d_final, popt = subtract_background_dissipation(
        T, f01d, f02c, Q1d, Q2c, T_cut_low=2.15, T_cut_high=2.17
    )

    assert len(invQdiff) == len(T)
    # Net dissipation should be near zero away from peak
    assert abs(invQdiff[0]) < 0.01
    # Near the peak at 2.16, invQdiff should be significant
    peak_idx = np.argmin(np.abs(T - 2.16))
    assert invQdiff[peak_idx] > 0.05


def test_ahns_2_shapes():
    """Verify ahns_2 returns expected array shape and positive dissipation."""
    T = np.array([2.14, 2.15, 2.16])
    rhosc2D = np.array([1e-7, 5e-8, 1e-8])
    omega = 2 * np.pi * 300

    q_inv = ahns_2(
        T,
        rhosc2D,
        omega=omega,
        D=1e-12,
        a0=1.5e-8,
        y0=0.05,
        scale_factor=0.1,
        return_full=False,
    )
    assert len(q_inv) == len(T)
    assert np.all(q_inv >= 0)

