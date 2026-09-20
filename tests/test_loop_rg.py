"""Validation tests for the Williams vortex-loop RG and the 3D -> 2D crossover.

These are physics validation tests, not just smoke tests: with a0, C and theta
fixed to Williams' published values and a single calibrated bare-coupling
amplitude, the theory must reproduce the 3D universal-jump constant, the
superfluid-density exponent and the measured rho_s amplitudes.
"""

import numpy as np
import pytest

from kt_analysis.loop_rg import (
    A_CORE,
    KAPPA_DEFAULT,
    THETA,
    TWO_OVER_PI,
    T_LAMBDA_BULK,
    TKT_crossover,
    bare_coupling,
    bulk_flow,
    bulk_superfluid_density,
    confined_coupling,
    confinement_enhancement,
    correlation_length,
    is_superfluid,
    lambda_temperature,
    loop_fixed_point,
    loop_flow,
    reduced_TKT_curve,
    rho_s_from_K,
)


def test_fixed_point_matches_williams():
    """pi^2 D (1 - theta ln D) = 6 must give Williams' D_o = 0.39."""
    assert loop_fixed_point(THETA) == pytest.approx(0.39, abs=0.005)


def test_fixed_point_depends_on_theta():
    """A larger Flory exponent lowers the fixed point."""
    assert loop_fixed_point(0.50) > loop_fixed_point(0.70)


def test_default_kappa_reproduces_t_lambda():
    """The shipped bare-coupling amplitude must give the bulk lambda point."""
    assert lambda_temperature(KAPPA_DEFAULT) == pytest.approx(T_LAMBDA_BULK, abs=1e-4)


def test_bare_coupling_near_total_density():
    """K_o(T_lambda) should be close to hbar^2 rho_total a0 / (m^2 kB T)."""
    from kt_analysis.ahns import HBAR, KB, M_HE4

    rho_total = 145.1  # kg/m^3 near T_lambda
    expected = HBAR**2 * rho_total * A_CORE / (M_HE4**2 * KB * T_LAMBDA_BULK)
    assert float(bare_coupling(T_LAMBDA_BULK)) == pytest.approx(expected, rel=0.05)


def test_superfluid_density_exponent():
    """rho_s ~ t^nu with nu close to the accepted 0.6705."""
    TL = lambda_temperature()
    t = np.logspace(-4.3, -0.8, 16)
    rho = np.array([bulk_superfluid_density(TL * (1 - ti)) for ti in t])
    assert np.all(np.isfinite(rho)) and np.all(rho > 0)
    nu = float(np.polyfit(np.log(t), np.log(rho), 1)[0])
    assert nu == pytest.approx(0.67, abs=0.02)


def test_superfluid_density_amplitude():
    """Parameter-free rho_s amplitudes must land near the measured values."""
    TL = lambda_temperature()
    assert bulk_superfluid_density(TL * (1 - 1e-2)) == pytest.approx(15.0, rel=0.20)
    assert bulk_superfluid_density(TL * (1 - 1e-3)) == pytest.approx(3.2, rel=0.20)


def test_running_coupling_sits_on_fixed_point_at_tc():
    """Just below T_lambda, K_r a/a0 should hover at D_o over a wide range of scales."""
    TL = lambda_temperature()
    flow = bulk_flow(TL - 1e-7)
    D_o = loop_fixed_point()
    for l_query in (4.0, 6.0, 8.0):
        assert flow.l_final >= l_query
        running = float(np.interp(l_query, flow.l, flow.K_running))
        assert running == pytest.approx(D_o, rel=0.05)


def test_normal_above_t_lambda():
    TL = lambda_temperature()
    assert is_superfluid(TL - 0.01)
    assert not is_superfluid(TL + 0.01)
    assert np.isnan(bulk_superfluid_density(TL + 0.01))
    assert np.isnan(correlation_length(TL + 0.01))


def test_correlation_length_grows_towards_t_lambda():
    TL = lambda_temperature()
    xi = np.array([correlation_length(TL - dT) for dT in (0.100, 0.030, 0.010)])
    assert np.all(np.diff(xi) > 0)
    # xi ~ 12 nm at 10 mK below T_lambda
    assert xi[-1] * 1e9 == pytest.approx(12.0, rel=0.25)


def test_deep_superfluid_has_no_critical_renormalization():
    """At low T the bare coupling exceeds 1: xi < a0, flow is trivial."""
    flow = bulk_flow(0.5)
    assert flow.reached_xi and flow.l.size == 1
    assert flow.K_r[0] == pytest.approx(float(bare_coupling(0.5)))


def test_loop_flow_reduces_coupling():
    """1/K_r only ever grows along the flow, so K_r must be non-increasing."""
    flow = loop_flow(float(bare_coupling(2.16)))
    assert np.all(np.diff(flow.K_r) <= 1e-12)


def test_rho_s_from_K_roundtrip():
    TL = lambda_temperature()
    flow = bulk_flow(TL - 0.02)
    rho = rho_s_from_K(flow.K_r[-1], TL - 0.02)
    assert rho == pytest.approx(bulk_superfluid_density(TL - 0.02), rel=1e-9)


@pytest.mark.parametrize("Dc_nm", [10.0, 15.0, 20.0])
def test_confinement_irrelevant_far_from_t_lambda(Dc_nm):
    """While xi << Dc the channel is bulk-like to better than 0.5%."""
    TL = lambda_temperature()
    for dT in (0.300, 0.100, 0.030, 0.020):
        assert confinement_enhancement(TL - dT, Dc_nm) == pytest.approx(1.0, abs=5e-3)


def test_confinement_enhancement_turns_on_near_t_lambda():
    """Cutting the flow at Dc retains superfluid density once xi >~ Dc."""
    TL = lambda_temperature()
    assert confinement_enhancement(TL - 0.006, 10.0) > 1.05
    # the effect is strongest for the tightest confinement
    e10 = confinement_enhancement(TL - 0.006, 10.0)
    e15 = confinement_enhancement(TL - 0.006, 15.0)
    e20 = confinement_enhancement(TL - 0.006, 20.0)
    assert e10 > e15 >= e20


def test_confined_coupling_crosses_universal_jump():
    """K_2D must fall through 2/pi between T_KT and T_lambda."""
    TL = lambda_temperature()
    Tkt = TKT_crossover(15.0, roton_gap=None)
    assert confined_coupling(Tkt - 0.002, 15.0) > TWO_OVER_PI
    assert confined_coupling(Tkt + 0.002, 15.0) < TWO_OVER_PI


@pytest.mark.parametrize("Dc_nm", [10.0, 15.0, 20.0])
def test_tkt_below_t_lambda(Dc_nm):
    TL = lambda_temperature()
    assert 0.0 < TL - TKT_crossover(Dc_nm, roton_gap=None) < 0.5


def test_tkt_deepens_with_tighter_confinement():
    TL = lambda_temperature()
    depths = [TL - TKT_crossover(d) for d in (10.0, 15.0, 20.0)]
    assert depths[0] > depths[1] > depths[2]


def test_rotons_deepen_tkt():
    """Surface rotons must push T_KT further below T_lambda than loops alone."""
    TL = lambda_temperature()
    for Dc in (10.0, 15.0, 20.0):
        assert (TL - TKT_crossover(Dc, roton_gap=5.0)) > (TL - TKT_crossover(Dc, roton_gap=None))


def test_tkt_with_rotons_near_measured_values():
    """Loop RG + rotons should land within ~40% of the measured T_KT depths."""
    TL = lambda_temperature()
    measured_mK = {10.0: 25.5, 15.0: 13.8, 20.0: 11.5}
    for Dc, meas in measured_mK.items():
        pred = (TL - TKT_crossover(Dc, roton_gap=5.0)) * 1e3
        assert pred == pytest.approx(meas, rel=0.45), f"Dc={Dc}: predicted {pred:.1f} mK"


def test_reduced_tkt_curve_monotonic():
    """t = (T_lambda - T_KT)/T_lambda must decrease with increasing confinement."""
    t, TKT = reduced_TKT_curve(np.array([8.0, 12.0, 20.0, 40.0]))
    assert np.all(np.diff(t) < 0)
    assert np.all(np.diff(TKT) > 0)
    assert t.shape == TKT.shape == (4,)
