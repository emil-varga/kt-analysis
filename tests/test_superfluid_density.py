"""Unit tests for superfluid density calculations and theoretical models."""

import numpy as np
import pytest

from kt_analysis.superfluid_density import (
    ReferenceThermodynamics,
    calculate_superfluid_density,
    den_func,
    extrapolate_zero_k_frequencies,
    f0_theo,
    f1_theo,
    fit_t_lambda,
    process_channel_density,
)


def test_reference_thermodynamics():
    """Verify reference thermodynamics loader returns expected bulk values."""
    ref = ReferenceThermodynamics.get_instance()
    # At 1.5 K, total density of He4 should be around 145 kg/m^3
    rho_15 = ref.total_density(1.5)
    assert 140.0 < rho_15 < 150.0

    # Bulk superfluid density should be positive below T_lambda
    rhos_15 = ref.superfluid_density(1.5)
    assert 100.0 < rhos_15 < 145.0

    # Compressibility should be positive
    comp_15 = ref.compressibility(1.5)
    assert comp_15 > 0


def test_f0_and_f1_theo():
    """Verify acoustic resonance mode models produce positive frequencies."""
    T = np.array([1.2, 1.4, 1.6, 1.8, 2.0])
    w02 = f0_theo(T, alpha=1.02, beta=-1.91)
    w12 = f1_theo(T, alpha=1.96, beta=-0.34, Dc=20e-9)

    assert len(w02) == len(T)
    assert len(w12) == len(T)
    assert np.all(w02 > 0)
    assert np.all(w12 > 0)
    # Higher acoustic mode w1 should have higher frequency than w0
    assert np.all(w12 > w02)


def test_calculate_superfluid_density():
    """Verify superfluid density formulas with synthetic frequencies."""
    T = np.linspace(1.2, 2.1, 50)
    rho = np.full_like(T, 145.0)

    f01_0 = 1000.0
    f02_0 = 1300.0

    # Test at T -> 0 where f -> f0
    f01 = np.full_like(T, 1000.0)
    f02 = np.full_like(T, 1300.0)

    rhosb, rhosc, drhos = calculate_superfluid_density(T, f01, f02, f01_0, f02_0, rho=rho)
    assert np.allclose(rhosb, 145.0)
    assert np.allclose(rhosc, 145.0)
    assert np.allclose(drhos, 0.0)

    # Test with decreasing frequency
    f01_lower = np.full_like(T, 500.0)
    rhosb_lower, _, _ = calculate_superfluid_density(T, f01_lower, f02, f01_0, f02_0, rho=rho)
    # (500/1000)^2 * 145 = 0.25 * 145 = 36.25
    assert np.allclose(rhosb_lower, 36.25)


def test_den_func():
    """Verify empirical scaling function den_func."""
    T = np.array([2.15, 2.16, 2.17])
    Tc = 2.1768
    vals = den_func(T, Tc, k0=2.403, k1=-1.14, D=0.33)
    assert np.all(vals >= 0)
    # rhos fraction decreases as T approaches Tc
    assert vals[0] > vals[1] > vals[2]


def test_process_channel_density_manual():
    """Verify process_channel_density with explicit manual 0K frequencies."""
    res = process_channel_density(
        "10nm",
        zero_k_method="manual",
        f01_0=747.0,
        f02_0=1004.0,
    )
    assert res.channel == "10nm"
    assert res.Dc_nm == 10.0
    assert len(res.T) > 100
    assert 2.15 < res.Tc < 2.18
    assert res.f01_0 == 747.0
    assert res.f02_0 == 1004.0
    assert res.direct.f01_0 == 747.0
    assert res.cross.f02_0 == 1004.0
    assert len(res.rhosb) == len(res.T)
    assert len(res.rhosc) == len(res.T)
    assert len(res.direct.rhosb) == len(res.T)
    assert len(res.cross.rhosc) == len(res.T)


