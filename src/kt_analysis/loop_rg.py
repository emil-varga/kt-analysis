"""
Williams 3D vortex-loop renormalization group, with a 3D -> 2D dimensional
crossover at the channel height.

Background
----------
Near T_lambda the bulk superfluid density of 4He is renormalized by thermally
excited vortex loops. Williams' loop theory [1]_ writes this as a pair of coupled
recursion relations over the loop diameter ``a``, with ``l = ln(a/a0)``:

    d(1/K_r)/dl   = A0 * exp(7l) * y,              A0 = 4 pi^3 / 3
    y             = exp(-U(a) / kB T)
    d(U/kB T)/dl  = pi^2 * K_r * (ln(a/a_c) + 1) * exp(l)
    a_c / a       = (K_r * a/a0)^theta
    U(a0)/kB T    = pi^2 * K_o * C

where ``K_r = hbar^2 rho_s a0 / (m^2 kB T)`` is the dimensionless 3D superfluid
coupling, ``a0`` the smallest ring diameter, ``C`` a non-universal core constant
and ``theta`` a Flory-type exponent. The correlation length is ``xi = a0 / K_r``,
i.e. the flow is stopped where ``K_r exp(l) = 1``.

At T_lambda the running coupling approaches a fixed point, the 3D analogue of the
2D universal jump:

    pi^2 * D_o * (1 - theta ln D_o) = 6   =>   D_o = 0.390 for theta = 0.594

Dimensional crossover
---------------------
In a channel of height ``Dc`` loops larger than ``Dc`` intercept the walls and
become 2D vortex pairs, so the 3D flow runs only to ``l_D = ln(Dc/a0)`` and hands
the areal coupling

    K_2D = hbar^2 rho_s(Dc) Dc / (m^2 kB T) = K_r(l_D) * exp(l_D)

to the Kosterlitz pair equations. The confined transition follows from the 2D
universal jump ``K_2D = 2/pi``, optionally after subtracting the 2D roton normal
fluid (see :func:`kt_analysis.ahns.rhon_ch`).

Because ``xi(T)`` only reaches 10-20 nm within ~5-15 mK of T_lambda, the
confinement cutoff leaves ``rho_s`` unchanged to better than 0.1% for
``T_lambda - T > 20 mK``; its effect on T_KT, however, is not small.

References
----------
.. [1] G. A. Williams, "Vortex Loop Phase Transitions in Liquid Helium, Cosmic
       Strings, and High-Tc Superconductors", Phys. Rev. Lett. 82, 1201 (1999);
       arXiv:cond-mat/9807338. See also G. A. Williams, Phys. Rev. Lett. 59, 1926
       (1987) and S. R. Shenoy, Phys. Rev. B 40, 5056 (1989).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from kt_analysis.ahns import rhon_ch
from kt_analysis.config import HBAR, KB, M_HE4

# Loop-theory constants (Williams, arXiv:cond-mat/9807338)
A0_LOOP = 4.0 * np.pi**3 / 3.0   # prefactor of the loop integral
A_CORE = 2.5e-10                 # a0, smallest ring diameter (m)
C_CORE = 1.03                    # non-universal core-energy constant
THETA = 0.594                    # Flory-type exponent (yields nu = 0.6705)

TWO_OVER_PI = 2.0 / np.pi        # 2D Nelson-Kosterlitz universal jump
T_LAMBDA_BULK = 2.172            # bulk transition used to calibrate the theory

# Bare-coupling amplitude: K_o(T) = KAPPA_DEFAULT / T. Obtained from
# calibrate_kappa() so that the loop theory reproduces T_LAMBDA_BULK with the
# published a0, C and theta. Note that the resulting K_o(T_lambda) = 0.310 is
# within 2% of hbar^2 rho_total a0 / (m^2 kB T_lambda), i.e. the bare density is
# essentially the total density, as Williams' calibration implies.
KAPPA_DEFAULT = 0.673772


@dataclass
class LoopFlow:
    """
    Result of integrating the vortex-loop recursion relations.

    Attributes
    ----------
    l : np.ndarray
        Scale variable ln(a / a0) at which the flow was sampled.
    K_r : np.ndarray
        Dimensionless 3D superfluid coupling along the flow.
    reached_xi : bool
        Whether the flow reached the correlation length (K_r exp(l) = 1),
        i.e. whether the system is superfluid at this temperature.
    diverged : bool
        Whether 1/K_r blew up, i.e. the normal state.
    """

    l: np.ndarray
    K_r: np.ndarray
    reached_xi: bool
    diverged: bool

    @property
    def K_running(self) -> np.ndarray:
        """Running 'areal' coupling K_r(l) * exp(l); equals D_o at T_lambda."""
        return self.K_r * np.exp(self.l)

    @property
    def l_final(self) -> float:
        """Scale at which the integration stopped."""
        return float(self.l[-1])


def loop_fixed_point(theta: float = THETA) -> float:
    """
    Solve pi^2 * D * (1 - theta ln D) = 6 for the 3D universal-jump constant D_o.

    Parameters
    ----------
    theta : float
        Flory-type exponent in the effective core size a_c / a = (K_r a/a0)^theta.

    Returns
    -------
    float
        D_o, the 3D analogue of the 2D universal jump (0.390 for theta = 0.594).

    Notes
    -----
    The left-hand side is non-monotonic and has two roots; the bracket below
    isolates the physical (smaller) one, which is the attractive fixed point.
    """
    return float(brentq(lambda D: np.pi**2 * D * (1.0 - theta * np.log(D)) - 6.0, 0.05, 2.0))


def bare_coupling(T: float | np.ndarray, kappa: float = KAPPA_DEFAULT) -> float | np.ndarray:
    """
    Bare (spin-wave) dimensionless coupling K_o(T) = kappa / T.

    The bare superfluid density is taken temperature independent, so K_o varies
    only through the explicit 1/T in K_r = hbar^2 rho_s a0 / (m^2 kB T).

    Parameters
    ----------
    T : float or np.ndarray
        Temperature in Kelvin.
    kappa : float
        Bare-coupling amplitude (see :data:`KAPPA_DEFAULT`).

    Returns
    -------
    float or np.ndarray
        K_o.
    """
    return kappa / T


def rho_s_from_K(K_r: float | np.ndarray, T: float | np.ndarray) -> float | np.ndarray:
    """
    Convert the dimensionless 3D coupling to a superfluid density in kg/m^3.

    Parameters
    ----------
    K_r : float or np.ndarray
        Dimensionless coupling hbar^2 rho_s a0 / (m^2 kB T).
    T : float or np.ndarray
        Temperature in Kelvin.

    Returns
    -------
    float or np.ndarray
        rho_s in kg/m^3.
    """
    return K_r * (M_HE4**2) * KB * T / ((HBAR**2) * A_CORE)


def loop_flow(
    K_o: float,
    l_max: float = 30.0,
    theta: float = THETA,
    C: float = C_CORE,
    n_points: int = 3000,
    rtol: float = 1e-10,
    atol: float = 1e-16,
) -> LoopFlow:
    """
    Integrate the vortex-loop recursion relations from the core scale outwards.

    Integration is carried out in (1/K_r, ln y) and terminated either at the
    correlation length (K_r exp(l) = 1, superfluid) or when 1/K_r blows up
    (normal). Note that the effective-core expression a_c/a = (K_r a/a0)^theta is
    only meaningful in the critical region; stopping at xi keeps the flow inside
    its domain of validity.

    Parameters
    ----------
    K_o : float
        Bare coupling at the core scale.
    l_max : float
        Largest scale ln(a/a0) to integrate to.
    theta : float
        Flory-type exponent.
    C : float
        Core-energy constant entering U(a0)/kB T = pi^2 K_o C.
    n_points : int
        Number of output samples.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    LoopFlow
    """
    def rhs(l, state, th):
        s, w = state
        K = 1.0 / max(s, 1e-300)
        ln_a_over_ac = -th * np.log(max(K * np.exp(l), 1e-300))
        return [
            A0_LOOP * np.exp(min(7.0 * l + w, 700.0)),
            -(np.pi**2) * K * (ln_a_over_ac + 1.0) * np.exp(l),
        ]

    def hit_xi(l, state, *args):
        return (1.0 / max(state[0], 1e-300)) * np.exp(l) - 1.0
    hit_xi.terminal, hit_xi.direction = True, 1

    def blow_up(l, state, *args):
        return state[0] - 1e12
    blow_up.terminal, blow_up.direction = True, 1

    sol = solve_ivp(
        rhs,
        (0.0, l_max),
        [1.0 / K_o, -(np.pi**2) * K_o * C],
        method="LSODA",
        args=(theta,),
        rtol=rtol,
        atol=atol,
        t_eval=np.linspace(0.0, l_max, n_points),
        events=(hit_xi, blow_up),
    )
    return LoopFlow(
        l=sol.t,
        K_r=1.0 / sol.y[0],
        reached_xi=len(sol.t_events[0]) > 0,
        diverged=len(sol.t_events[1]) > 0,
    )


def bulk_flow(T: float, kappa: float = KAPPA_DEFAULT, **kwargs) -> LoopFlow:
    """
    Loop flow for bulk 4He at temperature T.

    Deep in the superfluid phase (K_o >= 1) the correlation length falls below the
    core size and there is no critical renormalization; a trivial single-point
    flow is returned in that case.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    kappa : float
        Bare-coupling amplitude.
    **kwargs
        Forwarded to :func:`loop_flow`.

    Returns
    -------
    LoopFlow
    """
    K_o = float(bare_coupling(T, kappa))
    if K_o >= 1.0:
        return LoopFlow(l=np.array([0.0]), K_r=np.array([K_o]), reached_xi=True, diverged=False)
    return loop_flow(K_o, **kwargs)


def is_superfluid(T: float, kappa: float = KAPPA_DEFAULT) -> bool:
    """Whether bulk 4He is superfluid at T according to the loop theory."""
    return bulk_flow(T, kappa).reached_xi


def correlation_length(T: float, kappa: float = KAPPA_DEFAULT) -> float:
    """
    Loop-theory correlation length xi = a0 / K_r, in meters.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    kappa : float
        Bare-coupling amplitude.

    Returns
    -------
    float
        xi in meters, or np.nan above T_lambda.
    """
    flow = bulk_flow(T, kappa)
    if not flow.reached_xi:
        return np.nan
    return float(A_CORE * np.exp(flow.l_final))


def bulk_superfluid_density(T: float, kappa: float = KAPPA_DEFAULT) -> float:
    """
    Renormalized bulk superfluid density from the loop theory, in kg/m^3.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    kappa : float
        Bare-coupling amplitude.

    Returns
    -------
    float
        rho_s in kg/m^3, or np.nan above T_lambda.
    """
    flow = bulk_flow(T, kappa)
    if not flow.reached_xi:
        return np.nan
    return float(rho_s_from_K(flow.K_r[-1], T))


def confined_coupling(T: float, Dc_nm: float, kappa: float = KAPPA_DEFAULT) -> float:
    """
    2D areal coupling at the crossover scale, K_2D = K_r(l_D) exp(l_D).

    The 3D loop flow is stopped at the channel height. If xi < Dc the flow has
    already stopped renormalizing before reaching the wall, so K_r is frozen at
    its bulk value and the channel is bulk-like.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    Dc_nm : float
        Channel height in nanometers.
    kappa : float
        Bare-coupling amplitude.

    Returns
    -------
    float
        K_2D, to be compared with the 2D universal jump 2/pi. Zero if normal.
    """
    l_D = np.log(Dc_nm * 1e-9 / A_CORE)
    K_o = float(bare_coupling(T, kappa))
    if K_o >= 1.0:
        return float(K_o * np.exp(l_D))

    flow = loop_flow(K_o, l_max=l_D)
    if flow.l_final >= l_D - 1e-9:
        return float(flow.K_r[-1] * np.exp(flow.l_final))   # still renormalizing at Dc
    if flow.reached_xi:
        return float(flow.K_r[-1] * np.exp(l_D))            # xi < Dc: frozen bulk value
    return 0.0


def confinement_enhancement(T: float, Dc_nm: float, kappa: float = KAPPA_DEFAULT) -> float:
    """
    Ratio rho_s(Dc) / rho_s(bulk): how much superfluid density the channel retains
    because the loop flow is cut off at the wall.

    Equals 1 whenever xi < Dc, and exceeds 1 only within a few mK of T_lambda.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    Dc_nm : float
        Channel height in nanometers.
    kappa : float
        Bare-coupling amplitude.

    Returns
    -------
    float
        Enhancement factor (>= 1), or np.nan above T_lambda.
    """
    rho_bulk = bulk_superfluid_density(T, kappa)
    if not np.isfinite(rho_bulk) or rho_bulk <= 0:
        return np.nan
    l_D = np.log(Dc_nm * 1e-9 / A_CORE)
    K2 = confined_coupling(T, Dc_nm, kappa)
    if K2 <= 0:
        return np.nan
    return float(rho_s_from_K(K2 / np.exp(l_D), T) / rho_bulk)


def _bisect(predicate, lo: float, hi: float, n_iter: int = 60) -> float:
    """Bisect for the largest T where ``predicate(T)`` is True."""
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if predicate(mid) else (lo, mid)
    return 0.5 * (lo + hi)


@lru_cache(maxsize=32)
def lambda_temperature(kappa: float = KAPPA_DEFAULT) -> float:
    """
    Bulk transition temperature predicted by the loop theory, in Kelvin.

    Parameters
    ----------
    kappa : float
        Bare-coupling amplitude.

    Returns
    -------
    float
        T_lambda in Kelvin.
    """
    return _bisect(lambda T: is_superfluid(T, kappa), 1.0, 4.0)


def calibrate_kappa(Tc_target: float = T_LAMBDA_BULK) -> float:
    """
    Choose the bare-coupling amplitude so the loop theory reproduces T_lambda.

    Slow (order 10 s): each step runs a full bisection over temperature. The
    result for the default target is cached as :data:`KAPPA_DEFAULT`.

    Parameters
    ----------
    Tc_target : float
        Target bulk transition temperature in Kelvin.

    Returns
    -------
    float
        kappa such that ``lambda_temperature(kappa) == Tc_target``.
    """
    return _bisect(lambda k: lambda_temperature(k) < Tc_target, 0.05, 10.0, n_iter=45)


def TKT_crossover(
    Dc_nm: float,
    kappa: float = KAPPA_DEFAULT,
    roton_gap: Optional[float] = 5.0,
    T_lambda: Optional[float] = None,
    search_depth: float = 0.5,
) -> float:
    """
    Kosterlitz-Thouless temperature from the 3D -> 2D crossover criterion.

    T_KT is where the loop-renormalized areal superfluid density at the channel
    height meets the 2D universal jump:

        hbar^2 (rho_s(Dc) Dc - rho_n,2D) / (m^2 kB T) = 2/pi

    Setting ``roton_gap=None`` drops the surface-roton term, which is the pure
    vortex-loop prediction; including it is necessary to get within ~30% of the
    measured T_KT.

    Parameters
    ----------
    Dc_nm : float
        Channel height in nanometers.
    kappa : float
        Bare-coupling amplitude.
    roton_gap : float or None
        Roton gap in Kelvin for the 2D surface normal fluid, or None to omit it.
    T_lambda : float, optional
        Bulk transition temperature; defaults to the loop-theory value.
    search_depth : float
        Width of the temperature bracket below T_lambda, in Kelvin.

    Returns
    -------
    float
        T_KT in Kelvin.
    """
    TL = lambda_temperature(kappa) if T_lambda is None else T_lambda
    Dc = Dc_nm * 1e-9
    l_D = np.log(Dc / A_CORE)

    def above_jump(T: float) -> bool:
        K2 = confined_coupling(T, Dc_nm, kappa)
        if K2 <= 0:
            return False
        if roton_gap is None:
            return K2 > TWO_OVER_PI
        sigma = rho_s_from_K(K2 / np.exp(l_D), T) * Dc - rhon_ch(T, roton_gap)
        return (HBAR**2) * sigma / ((M_HE4**2) * KB * T) > TWO_OVER_PI

    return _bisect(above_jump, TL - search_depth, TL - 1e-7, n_iter=65)


def reduced_TKT_curve(
    Dc_nm: np.ndarray,
    kappa: float = KAPPA_DEFAULT,
    roton_gap: Optional[float] = 5.0,
    T_lambda: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reduced transition temperature t = (T_lambda - T_KT) / T_lambda vs confinement.

    Convenience wrapper for the confinement-scaling figure.

    Parameters
    ----------
    Dc_nm : np.ndarray
        Channel heights in nanometers.
    kappa : float
        Bare-coupling amplitude.
    roton_gap : float or None
        Roton gap in Kelvin, or None for the pure vortex-loop prediction.
    T_lambda : float, optional
        Bulk transition temperature; defaults to the loop-theory value.

    Returns
    -------
    t : np.ndarray
        Reduced transition temperature.
    TKT : np.ndarray
        T_KT in Kelvin.
    """
    TL = lambda_temperature(kappa) if T_lambda is None else T_lambda
    TKT = np.array([TKT_crossover(d, kappa, roton_gap, TL) for d in np.asarray(Dc_nm, dtype=float)])
    return (TL - TKT) / TL, TKT
