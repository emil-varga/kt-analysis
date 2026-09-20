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


def test_calculate_dielectric_constant_synthetic():
    """Verify dielectric constant calculation from synthetic channel data."""
    from kt_analysis.ahns import calculate_dielectric_constant

    T = np.linspace(2.14, 2.175, 50)
    Tc = 2.1768
    rhosb = np.full_like(T, 20.0)
    rhosc = np.full_like(T, 18.0)
    invQdiff = 0.1 * np.exp(-((T - 2.16) ** 2) / (0.003**2))

    data = {
        "channel": "test_10nm",
        "Dc_nm": 10.0,
        "T (K)": T,
        "T_lambda (K)": Tc,
        "rhosb": rhosb,
        "rhosc": rhosc,
        "invQdiff": invQdiff,
    }

    dres = calculate_dielectric_constant(data, Dc_nm=10.0)
    assert dres.channel == "test_10nm"
    assert len(dres.T) == len(T)
    assert len(dres.re_eps) == len(T)
    assert len(dres.im_eps) == len(T)
    # Check that rhosc0 is rhosb reduced by rotons
    assert np.all(dres.rhosc0 < dres.rhosb)
    # re_eps should be positive in the low-temperature region
    assert np.all(dres.re_eps[:20] > 0)
    # im_eps should match invQdiff
    assert np.allclose(dres.im_eps, invQdiff)
    # Complex representation properties
    assert len(dres.eps_inv) == len(T)
    assert len(dres.eps) == len(T)


def test_calculate_dielectric_constant_real_channels():
    """Verify dielectric calculation on real processed channel datasets."""
    from kt_analysis.ahns import calculate_dielectric_constant

    for ch in ["10nm", "15nm", "20nm"]:
        dres = calculate_dielectric_constant(ch)
        assert dres.channel == ch
        assert len(dres.T) > 100
        assert 2.15 < dres.Tc < 2.185

        # Check physical superfluid region
        mask = (dres.rhosc0 > 0) & (dres.rhosc > 0) & (dres.T < dres.Tc - 0.005)
        assert np.all(dres.re_eps[mask] > 0.0)

        # At low temperature (T < 1.8 K), ratio rhosc / rhosc0 should be close to 1.0
        low_t_mask = mask & (dres.T < 1.8)
        if np.any(low_t_mask):
            assert np.all(dres.re_eps[low_t_mask] > 0.8)
            assert np.all(dres.re_eps[low_t_mask] < 1.2)

        # Dissipation should peak near transition
        assert np.nanmax(dres.im_eps) > 0.1


def test_fit_ahns_joint_and_save(tmp_path):
    """Verify AHNS joint fit on 10nm data, parameter extraction, and serialization."""
    from kt_analysis.ahns import calculate_dielectric_constant, fit_ahns, AHNSFitResult

    dres = calculate_dielectric_constant("10nm")
    # Quick fit with limited iterations for unit test speed
    fit_res = fit_ahns(
        dres,
        mode="joint",
        T_min=2.156,
        T_max=2.161,
        max_nfev=30,
    )

    assert fit_res.channel == "10nm"
    assert fit_res.mode == "joint"
    # D is only asserted to stay inside the search bounds. The fit drives it to
    # ~1e-17 m^2/s, i.e. l_omega ~ 1, many orders below any plausible vortex
    # diffusivity (~hbar/m ~ 1e-8 m^2/s): the homogeneous AHNS peak is far too
    # narrow at physical D, so D is absorbing the observed width. That is a
    # property of the data, not of the optimizer - do not narrow this bound to
    # a "physical" range to make it look otherwise.
    assert 1e-18 <= fit_res.D <= 1e-6
    assert 0.001 <= fit_res.y0 <= 1.0
    assert 0.001 <= fit_res.scale_factor <= 5.0
    assert 2.14 <= fit_res.TKT_fit <= 2.17
    assert len(fit_res.q_inv_theo) == len(fit_res.T)
    assert len(fit_res.eps_re_theo) == len(fit_res.T)
    assert "AHNS Dynamic Scaling Fit Results" in fit_res.summary()

    # Test serialization and loading
    save_file = tmp_path / "test_fit.sav"
    fit_res.save(save_file)
    assert save_file.exists()

    loaded = AHNSFitResult.load(save_file)
    assert loaded.channel == fit_res.channel
    assert loaded.D == fit_res.D
    assert loaded.y0 == fit_res.y0
    assert loaded.TKT_fit == fit_res.TKT_fit


