# -*- coding: utf-8 -*-
"""
Created on Thu Jan 22 14:06:28 2026

@author: sflab
"""

import os
from pathlib import Path
import numpy as np
from scipy.special import i0, i1, i0e, i1e
import matplotlib

if os.environ.get("DISPLAY") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from glob import glob

try:
    from lmfit import Model, Parameters, Minimizer
    from lmfit.model import save_modelresult, load_modelresult
except ImportError:
    Model = Parameters = Minimizer = save_modelresult = load_modelresult = None

from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp

from kt_analysis.config import get_figure_path, get_processed_data_path, get_reference_data_path

plt.close("all")


def f0_theo(T, alpha, beta):
    w = 100e-6
    D = 460e-9
    l = 2e-3
    R = 2e-3
    kp = 1e7
    A = np.pi * R**2

    chi = np.interp(T, Tcom, com)
    rhos_int = np.interp(T, Trhos, rhos)
    rho_int = np.interp(T, Trho, rho)
    w02 = alpha * 2 * w * D * kp / (2 * A**2 + beta * A * D * chi * kp) / l * rhos_int / rho_int**2

    return w02


def f1_theo(T, alpha, beta):
    w = 100e-6
    D = 460e-9
    l = 2e-3
    R = 2e-3
    kp = 1e7
    A = np.pi * R**2
    wc = 0.5e-3
    lc = 1e-3
    Dc = 20e-9

    chi = np.interp(T, Tcom, com)
    rhos_int = np.interp(T, Trhos, rhos)
    rho_int = np.interp(T, Trho, rho)
    w12 = (
        alpha
        * 2
        * w
        * D
        * kp
        / (2 * A**2 + beta * A * D * chi * kp)
        / l
        * rhos_int
        / rho_int**2
        * (1 + wc / w * Dc / D * l / lc)
    )
    return w12


def bootstrap(data_x, data_y, N):
    x = data_x
    y = data_y

    M = x.shape[0]
    i = 0
    ress = []
    pars0 = []
    pars1 = []
    while i <= N:
        indices = np.random.choice(M, size=M, replace=True)
        x_boot = x[indices]
        y_boot = y[indices]

        par, res = curve_fit(linfunc, x_boot, y_boot)
        pars0.append(par[0])
        pars1.append(par[1])
        ress.append(np.sqrt(np.diag(res))[0])

        i += 1

    return pars0, pars1, ress


def linfunc(x, a, b):
    return a * x + b


def den_func(T, Tc, k0, k1, D):
    ksi = 0.6717
    delta = 0.5
    t = 1 - T / Tc
    den = k0 * (1 + k1 * abs(t)) * abs(t) ** (ksi) * (1 + D * abs(t) ** delta)
    return den


def power(T, T0, A, B):
    nu = -0.67
    # nu = -0.5
    y = A * abs(T - T0) ** nu + B
    return y


def rhon_ch(T, gap):
    h = 6.62607e-34
    kB = 1.3806e-23
    k0 = 1.8 * 1e10

    m = 6.65e-27
    mstar = 0.2 * m
    hbar = h / (2 * np.pi)
    rhon = (hbar * k0**3 * mstar ** (1 / 2)) / (2 * np.sqrt(2 * np.pi * kB * T)) * np.exp(-gap / T)
    return rhon


def ahns_2(T, rhosc2D, omega, D, a0, y0, scale_factor, v=0, C=0.1, return_full=False, jacobian=True):

    TKTs = []
    K_finals = []

    h = 6.62607e-34
    kB = 1.3806e-23
    m = 6.65e-27

    def recursion_derivs(l, state, K0=0, v=0):
        # print(l)
        K, y = state
        z = 2 * np.pi * K0 * np.exp(l) * v
        dK_dl = -4 * np.pi**3 * K**2 * y**2
        dy_dl = y * (2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z)))
        return [dK_dl, dy_dl]

    if jacobian:

        def recursion_jac(l, state, K0=0, v=0):
            K, y = state
            z = v * np.exp(l * np.log(2 * np.pi * K0))
            J00 = -8 * np.pi**3 * K * y**2
            J01 = -8 * np.pi**3 * K**2 * y
            J10 = -np.pi * y
            J11 = 2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z))
            return [[J00, J01], [J10, J11]]

    Q_inv_list = []
    eps_re = []

    for temp in T:
        rho2D = rhosc2D[T == temp][0]

        K_start = 1 / (4 * np.pi**2) / kB * (h / m) ** 2 * rho2D / temp
        y_start = y0 * np.exp(-C * K_start / 2)

        r_D = np.sqrt(14 * D / omega)

        if r_D <= a0:
            l_max = 0
        else:
            l_max = np.log(r_D / a0)

        if l_max > 0:
            if jacobian:
                sol = solve_ivp(
                    recursion_derivs,
                    t_span=(0, l_max),
                    y0=[K_start, y_start],
                    method="BDF",
                    args=(K_start, v),
                    jac=recursion_jac,
                    max_step=0.01,
                )
            else:
                sol = solve_ivp(
                    recursion_derivs, t_span=(0, l_max), y0=[K_start, y_start], method="BDF", args=(K_start, v)
                )

            K_final = sol.y[0, -1]
            y_final = sol.y[1, -1]
        else:
            K_final = K_start
            y_final = y_start

        Re_epsilon = K_start / K_final
        Im_epsilon = (np.pi**4) * K_start * (y_final**2)

        epsilon = Re_epsilon + 1j * Im_epsilon

        dissipation_term = epsilon.imag / abs(epsilon) ** 2

        Q_inv = scale_factor * abs(dissipation_term)
        Q_inv_list.append(Q_inv)
        eps_re.append(Re_epsilon)

        if return_full:
            if 2 / np.pi * 0.90 <= K_final <= 2 / np.pi * 1.1:
                K_finals.append(K_final)
                TKTs.append(temp)
            else:
                pass

    print(D)

    if return_full:
        TKT = TKTs[np.argmin(abs(np.array(K_finals) - 2 / np.pi))] if len(TKTs) > 0 else np.nan
        # print('Tohle je to spravne TKT (K):',TKT)
        return np.array(Q_inv_list), np.array(eps_re), TKT

    return np.array(Q_inv_list)


def TKT_cal(Dc, rhosb, T, corr=False):
    Dc = Dc * 1e-9
    m = 6.65e-27
    h = 6.62607e-34
    kB = 1.3806e-23
    # rhos_con = rhos_a_all*L
    gap = 5
    if corr == False:
        rhos_con_interp = rhosb * Dc
    elif corr == True:
        rhos_con_interp = rhosb * Dc - rhon_ch(T, gap)

    for ix in range(len(T) - 1):
        RS = 8 * np.pi * kB * (m / h) ** 2 * T[ix]
        if rhos_con_interp[ix] >= RS >= rhos_con_interp[ix + 1]:
            # print(rf'corr-DT: {Tc - t[ix]} K')
            TKT_cal = T[ix]
            rhos_TKT = RS / Dc

    return TKT_cal, rhos_TKT


model0 = Model(f0_theo, independent_vars="T")
model1 = Model(f1_theo, independent_vars="T")

p0 = model0.make_params(alpha=1.02, beta=-1.91)
p1 = model1.make_params(alpha=1.96, beta=-0.34)


file_rho = get_reference_data_path("total_density.txt")
data = np.loadtxt(file_rho)
Trho = np.array(data[:, 0])
rho = np.array(data[:, 1])

file_rhos = np.loadtxt(get_reference_data_path("Superfluid_density.txt"))
Trhos = np.array(file_rhos[:, 0])
rhos = np.array(file_rhos[:, 1])

file_com = np.loadtxt(get_reference_data_path("compressibility.txt"))
Tcom = np.array(file_com[:, 0])
com = np.array(file_com[:, 1])

file_ent = np.loadtxt(get_reference_data_path("entropy.txt"))
Tent = np.array(file_ent[:, 0])
s_a = np.array(file_ent[:, 1])

file_rhon = np.loadtxt(get_reference_data_path("normal_fluid_density.txt"))
Trhon = np.array(file_rhon[:, 0])
rhon = np.array(file_rhon[:, 1])

file_vis = np.loadtxt(get_reference_data_path("viscosity.txt"))
Tvis = np.array(file_vis[:, 0])
vis_dyn = np.array(file_vis[:, 1])

cap_file = np.loadtxt(get_reference_data_path("heat_capacity.txt"))
Tcap = np.array(cap_file[:, 0])
cap = np.array(cap_file[:, 1])

h = 6.62607e-34
kB = 1.3806e-23
k0 = 1.8 * 1e10
m = 6.65e-27
mstar = 0.2 * m
hbar = h / (2 * np.pi)

fig_Tl, ax_Tl = plt.subplots(1, 1, figsize=(5.14 / 2, 3), constrained_layout=True)
axTlins = ax_Tl.inset_axes([0.20, 0.1, 0.4, 0.4], xlim=(2.16, 2.180), ylim=(0, 0.125))
axTlins.tick_params(direction="in", top=True, right=True, labelsize=7)

fig_r, ax_r = plt.subplots(1, 2, figsize=(5.14, 3), constrained_layout=True)
# fig_r.subplots_adjust(hspace=0)
axin_r1 = ax_r[0].inset_axes([3.1 / 5, 1 / 30, 0.35, 0.4])
axin_r2 = ax_r[1].inset_axes([3.1 / 5, 1 / 30, 0.35, 0.4])

fig_AHNS, ax_AHNS = plt.subplots(1, 2, figsize=(5.14, 3), constrained_layout=True)  # ,constrained_layout=True)
fig_a, ax_a = plt.subplots(1, 3, figsize=(5.14, 2), constrained_layout=True)

fig_col, ax_col = plt.subplots(1, 1, figsize=(5.14 / 2, 3 / 2), constrained_layout=True)
fig_enh, ax_enh = plt.subplots(1, 1, figsize=(5.14 / 2, 3 / 2), constrained_layout=True)


AHNS_fit = False

Ds = []
bs = []
Dcs = []
TKT_fits = []
ts = []
# %% 10nm nanochannel
Dc = 10
Dcs.append(Dc)

file = get_processed_data_path("10nm_meas31_cool.npy")

d = np.load(file, allow_pickle=True).item()
T = d["T (K)"]
f01d = d["f01_dir (Hz)"]
f02d = d["f02_dir (Hz)"]
f01c = d["f01_cr (Hz)"]
f02c = d["f02_cr (Hz)"]
Q1d = d["Q1_dir"]
Q2d = d["Q2_dir"]
Q1c = d["Q1_cr"]
Q2c = d["Q2_cr"]

Targ = np.argsort(T)
T = np.sort(T)

f01d = np.array(f01d)[Targ]
f02d = np.array(f02d)[Targ]
f01c = np.array(f01c)[Targ]
f02c = np.array(f02c)[Targ]

Q1d = np.array(Q1d)[Targ]
Q2d = np.array(Q2d)[Targ]
Q1c = np.array(Q1c)[Targ]
Q2c = np.array(Q2c)[Targ]

fig10, ax10 = plt.subplots(2, 1, figsize=(5.14 / 2, 3), constrained_layout=True)

ax10[0].plot(T, f01d, "o", ms=4, c="tab:blue", label="$f_0$-mode")
ax10[0].plot(T[T <= 2.1613], f02d[T <= 2.1613], "o", ms=4, c="tab:orange", label="$f_1$-mode")
ax10[1].plot(T[T <= 2.1633], f01c[T <= 2.1633], "o", ms=4, c="tab:blue", label="$f_0$-mode")
ax10[1].plot(T[T <= 2.1633], f02c[T <= 2.1633], "o", ms=4, c="tab:orange", label="$f_1$-mode")


"Extrapolation of f0(T=0)"
f01dfit = f01d[T <= 1.32]
f02dfit = f02d[T <= 1.32]
Tf01dfit = T[T <= 1.32]
Tf02dfit = T[T <= 1.32]

ax10[0].plot(Tf01dfit, f01dfit, "x", ms=4, color="tab:green", label="Fitted data")
ax10[0].plot(Tf02dfit, f02dfit, "x", ms=4, color="tab:red", label="Fitted data")

res0d = model0.fit((f01dfit * 2 * np.pi) ** 2, p0, T=Tf01dfit)
res1d = model1.fit((f02dfit * 2 * np.pi) ** 2, p1, T=Tf02dfit)

f01cfit = f01c[T <= 1.32]
f02cfit = f02c[T <= 1.32]
Tf01cfit = T[T <= 1.32]
Tf02cfit = T[T <= 1.32]

ax10[1].plot(Tf01cfit, f01cfit, "x", ms=4, color="tab:green", label="Fitted data")
ax10[1].plot(Tf02cfit, f02cfit, "x", ms=4, color="tab:red", label="Fitted data")

res0c = model0.fit((f01cfit * 2 * np.pi) ** 2, p0, T=Tf01cfit)
res1c = model1.fit((f02cfit * 2 * np.pi) ** 2, p1, T=Tf02cfit)

a0d = res0d.best_values["alpha"]
b0d = res0d.best_values["beta"]
a1d = res1d.best_values["alpha"]
b1d = res1d.best_values["beta"]

a0c = res0c.best_values["alpha"]
b0c = res0c.best_values["beta"]
a1c = res1c.best_values["alpha"]
b1c = res1c.best_values["beta"]

Tex = np.linspace(0, Tf01dfit[-1], 1000)
ax10[0].plot(Tex, f0_theo(Tex, a0d, b0d) ** 0.5 / (2 * np.pi), "k-", label="Extrapolation fit")
ax10[0].plot(Tex, f1_theo(Tex, a1d, b1d) ** 0.5 / (2 * np.pi), "k-")

f01d0 = f0_theo(0, a0d, b0d) ** 0.5 / (2 * np.pi)
f02d0 = f1_theo(0, a1d, b1d) ** 0.5 / (2 * np.pi)

Tex = np.linspace(0, Tf01cfit[-1], 1000)
ax10[1].plot(Tex, f0_theo(Tex, a0c, b0c) ** 0.5 / (2 * np.pi), "k-", label="Extrapolation fit")
ax10[1].plot(Tex, f1_theo(Tex, a1c, b1c) ** 0.5 / (2 * np.pi), "k-")

f01c0 = f0_theo(0, a0c, b0c) ** 0.5 / (2 * np.pi)
f02c0 = f1_theo(0, a1c, b1c) ** 0.5 / (2 * np.pi)


ax10[0].set_xlim([0, 2.20])
ax10[1].set_xlim([0, 2.20])
ax10[0].set_ylim([0, 1170])
ax10[1].set_ylim([0, 1170])

ax10[0].legend(loc="lower left", framealpha=0, fontsize=7, labelspacing=0.1)
ax10[0].tick_params(direction="in", top=True, right=True, labelsize=7)
ax10[0].set_xlabel("T (K)", fontsize=7)
ax10[0].set_ylabel("f (Hz)", fontsize=7)
ax10[1].legend(loc="lower left", framealpha=0, fontsize=7, labelspacing=0.1)
ax10[1].tick_params(direction="in", top=True, right=True, labelsize=7)
ax10[1].set_xlabel("T (K)", fontsize=7)
ax10[1].set_ylabel("f (Hz)", fontsize=7)
# fig10.savefig(get_figure_path('freq_10nm.pdf'), transparent=True)

"f0(T=0) correction for direct"

f01d0s = np.linspace(f01d0 - 1, f01d0 + 1, 20)
f02d0s = np.linspace(f02d0 - 1, f02d0 + 1, 20)
f01c0s = np.linspace(f01c0 - 1, f01c0 + 1, 20)
f02c0s = np.linspace(f02c0 - 1, f02c0 + 1, 20)

i = 0
gap = 0
for f01d0 in f01d0s:
    for f02d0 in f02d0s:
        i += 1
        rhosb = f01d**2 / f01d0**2 * np.interp(T, Trho, rho)
        rhosc = (f02d**2 - f01d**2) / (f02d0**2 - f01d0**2) * np.interp(T, Trho, rho)

        drhos = rhosb[: len(T)] - rhosc
        try:
            if Dc == 10:
                Tf02d_fit = T[1 / T >= 0.62]
                drhos_fit = drhos[1 / T >= 0.62]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]
            if Dc == 15:
                Tf02d_fit = T[1 / T >= 0.6]
                drhos_fit = drhos[1 / T >= 0.6]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]
            if Dc == 20:
                Tf02d_fit = T[1 / T >= 0.6]
                drhos_fit = drhos[1 / T >= 0.6]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]

            pars0, pars1, ress = bootstrap(1 / Tf02d_fit, np.log(drhos_fit * np.sqrt(Tf02d_fit)), 100)
            gap = np.mean(pars0)

        except:
            pass

        if 4.98 <= abs(gap) <= 5.02:
            # print(gap, f01d0, f02d0)
            rhosb_f = f01d**2 / f01d0**2 * np.interp(T, Trho, rho)
            rhosc_f = (f02d**2 - f01d**2) / (f02d0**2 - f01d0**2) * np.interp(T, Trho, rho)

"estimation of Tlambda"
rhosb_over_rho = f01d**2 / f01d0**2
ax_Tl.plot(T[:-1], rhosb_over_rho[:-1], "o", ms=2, label=rf"{Dc} nm")

model = Model(den_func, independent_vars=["T"], nan_policy="omit")
p0 = model.make_params(Tc=2.165, k0=2.403, k1=-1.14, D=0.33)

mask = (T > 2.072) & np.isfinite(rhosb_over_rho)
rhosb_over_rho_fit = rhosb_over_rho[mask]
Tf01d_fit = T[mask]
result = model.fit(rhosb_over_rho_fit, p0, T=Tf01d_fit)
fit = result.best_fit
par_rhos = result.params

ax_Tl.plot(Tf01d_fit, fit, "k--")

axTlins.plot(T[:-1], rhosb_over_rho[:-1], "o", ms=2)
axTlins.plot(Tf01d_fit, fit, "k--")

Tc = par_rhos["Tc"].value
print(rf"{Dc}nm Tc:", Tc)

ax_Tl.set_xlabel("Temperature (K)", fontsize=7)
ax_Tl.set_ylabel("$\\rho_{sb} / \\rho$ (a.u.)", fontsize=7)
ax_Tl.tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
ax_Tl.legend(loc="lower left", framealpha=0, fontsize=7, markerscale=2)
ax_Tl.set_xlim([1.3, 2.2])
ax_Tl.set_ylim([0, 1])
# save = False
# if Dc == 20 and save:
#    fig1.savefig(get_figure_path('Tl_deter.pdf'), transparent=True)

"f0(T=0) correction for cross"

i = 0
gap = 0
for f01c0 in f01c0s:
    for f02c0 in f02c0s:
        i += 1
        rhosb_c = f01c**2 / f01c0**2 * np.interp(T, Trho, rho)
        rhosc_c = (f02c**2 - f01c**2) / (f02c0**2 - f01c0**2) * np.interp(T, Trho, rho)

        drhos_c = rhosb_c[: len(T)] - rhosc_c
        try:
            if Dc == 10:
                Tf02c_fit = T[1 / T >= 0.62]
                drhos_c_fit = drhos_c[1 / T >= 0.62]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]
            if Dc == 15:
                Tf02c_fit = T[1 / T >= 0.6]
                drhos_c_fit = drhos_c[1 / T >= 0.6]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]
            if Dc == 20:
                Tf02c_fit = T[1 / T >= 0.6]
                drhos_c_fit = drhos_c[1 / T >= 0.6]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]

            pars0, pars1, ress = bootstrap(1 / Tf02c_fit, np.log(drhos_c_fit * np.sqrt(Tf02c_fit)), 100)
            gap = np.mean(pars0)

        except:
            pass

        if 4.98 <= abs(gap) <= 5.02:
            # print(gap, f01d0, f02d0)
            rhosb_c_f = f01c**2 / f01c0**2 * np.interp(T, Trho, rho)
            rhosc_c_f = (f02c**2 - f01c**2) / (f02c0**2 - f01c0**2) * np.interp(T, Trho, rho)

"ploting rhosb, rhosc vs Tc - T"
(l10d,) = ax_r[0].plot((Tc - T)[T <= 2.1613], rhosc[T <= 2.1613], "x", ms=4, color="tab:blue", label=rf"{Dc} nm")
(l10c,) = ax_r[1].plot((Tc - T)[T <= 2.1633], rhosc_c[T <= 2.1633], "x", ms=4, color="tab:blue", label=rf"{Dc} nm")

t = (Tc - T) / Tc

axin_r1.plot(t, rhosb, "o", ms=2, color="tab:blue", label="10 nm", mfc="None")
axin_r1.plot(t[T <= 2.1613], rhosc[T <= 2.1613], "P", ms=2, color="tab:blue")
axin_r2.plot(t[Tc - T >= 0.0190], rhosb_c[Tc - T >= 0.0190], "o", ms=2, color="tab:blue", label="10 nm", mfc="None")
axin_r2.plot(t[T <= 2.1633], rhosc_c[T <= 2.1633], "P", ms=2, color="tab:blue")


"background dissipation subtraction"
Q1dcut = np.concat((Q1d[T <= 2.15], Q1d[T >= 2.17]))
Tf01dcut = np.concat((T[T <= 2.15], T[T >= 2.17]))
f01dcut = np.concat((f01d[T <= 2.15], f01d[T >= 2.17]))
mask_cut = np.isfinite(1 / Q1dcut)
Q1dcut = Q1dcut[mask_cut]
Tf01dcut = Tf01dcut[mask_cut]
f01dcut = f01dcut[mask_cut]

tab20 = plt.get_cmap("tab20")

ax_a[0].plot(T[T <= 2.165], 1 / Q2c[T <= 2.165], "x", label="$Q_{1c}^{-1}$", color="tab:blue")

Q1d_complement = Q1d[(T > 2.15) & (T < 2.17)]
Tf01d_complement = T[(T > 2.15) & (T < 2.17)]

ax_a[0].plot(Tf01dcut, 1 / Q1dcut, "o", color=tab20(6), label="$Q_{0d}^{-1}$")
ax_a[0].plot(Tf01d_complement, 1 / Q1d_complement, "o", mfc="None", color=tab20(7))

par, _ = curve_fit(power, Tf01dcut, 1 / Q1dcut, p0=(2.1768, 1e-2, 0.02))
ax_a[0].plot(T[T <= par[0]], power(T[T <= par[0]], par[0], par[1], par[2]), "b-", label="fit")

invQ1d_fit = power(T[T > 2.15], par[0], par[1], par[2])

invQ1d_final = np.concat((1 / Q1d[T <= 2.15], invQ1d_fit))

invQdiff = 1 / Q2c - invQ1d_final * f01d / f02c

"plotting invQ vs T and AHNS fit"
ax_AHNS[0].plot(Tc - T[:-64], invQdiff[:-64], "o", mfc="none", label=rf"{Dc} nm")

print(Tc)

Ta = np.linspace(1.2, 2.1768, 1_000_000)
roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions fro tabulated temperature
T_shift = Tc - T[::-1]
Ta_shift = 2.1768 - Ta[::-1]
rhon2D_d = np.interp(T_shift, Ta_shift, roton_a)[::-1]  # interpolation of rhon2D to our real measured tempratures

AHNS_fit = False


if AHNS_fit:
    model = Model(ahns_2, independent_vars=["T", "rhosc2D"])
    params = model.make_params(omega=2 * np.pi * 300, D=1e-12, a0=1.5e-8, y0=0.05, scale_factor=0.1, v=0.1, C=0)

    params["omega"].set(vary=False)
    params["v"].set(vary=True)
    params["C"].set(vary=False)
    params["D"].set(vary=True)
    params["a0"].set(vary=False)
    params["y0"].set(vary=True)
    params["scale_factor"].set(vary=True)

    result = model.fit(
        invQdiff[T > 2.1][:-64],
        params,
        T=T[T > 2.1][:-64],
        rhosc2D=rhosb_c[T > 2.1][:-64] * Dc * 1e-9 - rhon2D_d[T > 2.1][:-64],
        verbose=True,
        return_full=False,
        jacobian=False,
    )

    fit = result.best_fit
    param = result.params

    print(param["D"])
    print(param["scale_factor"])
    print(param["y0"])
    print(param["C"])
    print(param["v"])

    ax_AHNS[0].plot(Tc - T[T > 2.1][:-64], fit, "-", color="black")

    save_modelresult(result, str(get_processed_data_path("AHNS_fit_10nm.sav")))
else:
    result = load_modelresult(str(get_processed_data_path("AHNS_fit_10nm.sav")))

    result.best_values["return_full"] = True
    result.best_values["jacobian"] = True
    print(result.best_values)

    invQ_fit, ere, TKT = ahns_2(T[:-64], rhosb_c[:-64] * Dc * 1e-9 - rhon2D_d[:-64], **(result.best_values))

    param = result.params

    print(param["D"])
    print(param["scale_factor"])
    print(param["v"])
    print(param["y0"])
    print(param["C"])

    ax_AHNS[0].plot(Tc - T[:-64], invQ_fit, "-", color="black")

    Ds.append(param["D"].value)

    TKT_fits.append(TKT)
    ts.append((Tc - TKT) / Tc)

    print("-------------------------------------------------------")
    print(rf"Difference between TKTfit and Tlambda {Dc} nm:", Tc - TKT)
    print("-------------------------------------------------------")

    "plotting normal fluid enhancement"
    rhon_d = rhosb_f - rhosc_f
    rhon_c = rhosb_c_f - rhosc_c_f
    rhon_both = np.concat((rhon_d, rhon_c))
    T_both = np.concat((T, T))

    ax_AHNS[1].plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )

    T_both_fit = T_both[1 / T_both >= 0.62]
    rhon_both_fit = rhon_both[1 / T_both >= 0.62]
    rhon_both_fit = rhon_both_fit[1 / T_both_fit <= 0.7]
    T_both_fit = T_both_fit[1 / T_both_fit <= 0.7]

    pars0_tot, pars1_tot, ress_tot = bootstrap(1 / T_both_fit, np.log(rhon_both_fit * np.sqrt(T_both_fit)), 100)
    gap_tot = np.mean(pars0_tot)
    abs_term_tot = np.mean(pars1_tot)
    gap_err_tot = np.std(pars0_tot)
    print("Bootstrap mean A:", gap_tot)
    print("Bootstrap mean Aerr:", gap_err_tot)
    ax_AHNS[1].plot(1 / np.sort(T_both), np.exp(linfunc(1 / np.sort(T_both), gap_tot, abs_term_tot)), "k--", lw=0.75)

    ax_enh.plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )
    ax_enh.plot(1 / np.sort(T_both), np.exp(linfunc(1 / np.sort(T_both), gap_tot, abs_term_tot)), "k--")

    "plotting collapse of enhancement onto one line"
    ax_col.plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]) * (Dc * 1e-9),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )

    ax_AHNS[1].set_yscale("log")

    "comparison between measured and calculated rhosc"
    Ta = np.linspace(1.2, 2.1768, 1_000_000)
    roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions fro tabulated temperature
    T_shift = Tc - T[::-1]
    Ta_shift = 2.1768 - Ta[::-1]
    rhon2D_d = np.interp(T_shift, Ta_shift, roton_a)[::-1]  # interpolation of rhon2D to our real measured tempratures

    rhosc_cal = (rhosb * (Dc * 1e-9) - rhon2D_d) / (Dc * 1e-9)
    rhosc_cal_eps = (rhosb[:-64] * (Dc * 1e-9) - rhon2D_d[:-64]) / (Dc * 1e-9) / ere

    # ax_r[0].plot(Tc - T,rhosc_cal,'-',color = 'tab:orange')

    TKT = 3
    ax_r[0].plot(Tc - T[:-64], rhosc_cal_eps, "-", color="black")

    rhosc_c_cal = (rhosb_c * (Dc * 1e-9) - rhon2D_d) / (Dc * 1e-9)
    rhosc_c_cal_eps = (rhosb_c[:-64] * (Dc * 1e-9) - rhon2D_d[:-64]) / (Dc * 1e-9) / ere

    ax_r[1].plot(Tc - T[:-64], rhosc_c_cal_eps, "-", color="black")

    "calcualtion of TKT from KT theory with and withou correction on surface rotons"

    TKT_noC, rhos_jump_noC = TKT_cal(Dc, rhosb[:-10], T[:-10], corr=False)
    TKT_C, rhos_jump_C = TKT_cal(Dc, rhosb, T, corr=True)
    rhosb10nm = rhosb

    ax_r[0].axvline(Tc - TKT_noC, ls="-", color="grey", zorder=10)
    ax_r[0].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=11)
    ax_r[1].axvline(Tc - TKT_noC, ls="-", color="grey", zorder=10)
    ax_r[1].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=11)

    ax_r[0].hlines(
        rhos_jump_C, xmin=(Tc - TKT_C) - 0.0020, xmax=(Tc - TKT_C) + 0.0020, ls="-", color="deeppink", zorder=10
    )
    ax_r[1].hlines(
        rhos_jump_C, xmin=(Tc - TKT_C) - 0.0020, xmax=(Tc - TKT_C) + 0.0020, ls="-", color="deeppink", zorder=10
    )

    ax_AHNS[0].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=11)

    print("-------------------------------------------------------")
    print(rf"Difference TKT_noC and Tl {Dc} nm:", Tc - TKT_noC)
    print(rf"Difference TKT_C and Tl {Dc} nm:", Tc - TKT_C)
    print("-------------------------------------------------------")

# %% 15nm nanochannel
Dc = 15
Dcs.append(Dc)

file = get_processed_data_path("15nm_meas6_cool.npy")

d = np.load(file, allow_pickle=True).item()
T = d["T (K)"]
f01d = d["f01_dir (Hz)"]
f02d = d["f02_dir (Hz)"]
f01c = d["f01_cr (Hz)"]
f02c = d["f02_cr (Hz)"]
Q1d = d["Q1_dir"]
Q2d = d["Q2_dir"]
Q1c = d["Q1_cr"]
Q2c = d["Q2_cr"]

Targ = np.argsort(T)
T = np.sort(T)

f01d = np.array(f01d)[Targ]
f02d = np.array(f02d)[Targ]
f01c = np.array(f01c)[Targ]
f02c = np.array(f02c)[Targ]

Q1d = np.array(Q1d)[Targ]
Q2d = np.array(Q2d)[Targ]
Q1c = np.array(Q1c)[Targ]
Q2c = np.array(Q2c)[Targ]

fig15, ax15 = plt.subplots(2, 1, figsize=(5.14 / 2, 3), constrained_layout=True)

ax15[0].plot(T[T <= 2.1773], f01d[T <= 2.1773], "o", ms=4, c="tab:blue", label="$f_0$-mode")
ax15[0].plot(T[T <= 2.1666], f02d[T <= 2.1666], "o", ms=4, c="tab:orange", label="$f_1$-mode")
ax15[1].plot(T[T <= 2.167], f01c[T <= 2.167], "o", ms=4, c="tab:blue", label="$f_0$-mode")
ax15[1].plot(T[T <= 2.167], f02c[T <= 2.167], "o", ms=4, c="tab:orange", label="$f_1$-mode")

"Extrapolation of f0(T=0)"
f01dfit = f01d[T <= 1.32]
f02dfit = f02d[T <= 1.32]
Tf01dfit = T[T <= 1.32]
Tf02dfit = T[T <= 1.32]

ax15[0].plot(Tf01dfit, f01dfit, "x", ms=4, color="tab:green", label="Fitted data")
ax15[0].plot(Tf02dfit, f02dfit, "x", ms=4, color="tab:red", label="Fitted data")

p0 = model0.make_params(alpha=1.02, beta=-1.91)
p1 = model1.make_params(alpha=1.96, beta=-0.34)

res0d = model0.fit((f01dfit * 2 * np.pi) ** 2, p0, T=Tf01dfit)
res1d = model1.fit((f02dfit * 2 * np.pi) ** 2, p1, T=Tf02dfit)

f01cfit = f01c[T <= 1.32]
f02cfit = f02c[T <= 1.32]
Tf01cfit = T[T <= 1.32]
Tf02cfit = T[T <= 1.32]

ax15[1].plot(Tf01cfit, f01cfit, "x", ms=4, color="tab:green", label="Fitted data")
ax15[1].plot(Tf02cfit, f02cfit, "x", ms=4, color="tab:red", label="Fitted data")

res0c = model0.fit((f01cfit * 2 * np.pi) ** 2, p0, T=Tf01cfit)
res1c = model1.fit((f02cfit * 2 * np.pi) ** 2, p1, T=Tf02cfit)

a0d = res0d.best_values["alpha"]
b0d = res0d.best_values["beta"]
a1d = res1d.best_values["alpha"]
b1d = res1d.best_values["beta"]

a0c = res0c.best_values["alpha"]
b0c = res0c.best_values["beta"]
a1c = res1c.best_values["alpha"]
b1c = res1c.best_values["beta"]

Tex = np.linspace(0, Tf01dfit[-1], 1000)
ax15[0].plot(Tex, f0_theo(Tex, a0d, b0d) ** 0.5 / (2 * np.pi), "k-", label="Extrapolation fit")
ax15[0].plot(Tex, f1_theo(Tex, a1d, b1d) ** 0.5 / (2 * np.pi), "k-")

f01d0 = f0_theo(0, a0d, b0d) ** 0.5 / (2 * np.pi)
f02d0 = f1_theo(0, a1d, b1d) ** 0.5 / (2 * np.pi)

Tex = np.linspace(0, Tf01cfit[-1], 1000)
ax15[1].plot(Tex, f0_theo(Tex, a0c, b0c) ** 0.5 / (2 * np.pi), "k-", label="Extrapolation fit")
ax15[1].plot(Tex, f1_theo(Tex, a1c, b1c) ** 0.5 / (2 * np.pi), "k-")

f01c0 = f0_theo(0, a0c, b0c) ** 0.5 / (2 * np.pi)
f02c0 = f1_theo(0, a1c, b1c) ** 0.5 / (2 * np.pi)

ax15[0].set_xlim([0, 2.20])
ax15[1].set_xlim([0, 2.20])
ax15[0].set_ylim([0, 1400])
ax15[1].set_ylim([0, 1400])

ax15[0].legend(loc="lower left", framealpha=0, fontsize=7, labelspacing=0.1)
ax15[0].tick_params(direction="in", top=True, right=True, labelsize=7)
ax15[0].set_xlabel("T (K)", fontsize=7)
ax15[0].set_ylabel("f (Hz)", fontsize=7)
ax15[1].legend(loc="lower left", framealpha=0, fontsize=7, labelspacing=0.1)
ax15[1].tick_params(direction="in", top=True, right=True, labelsize=7)
ax15[1].set_xlabel("T (K)", fontsize=7)
ax15[1].set_ylabel("f (Hz)", fontsize=7)
# fig15.savefig(get_figure_path('freq_15nm.pdf'), transparent=True)


"f0(T=0) correction for direct"

f01d0s = np.linspace(f01d0 - 1, f01d0 + 1, 20)
f02d0s = np.linspace(f02d0 - 1, f02d0 + 1, 20)
f01c0s = np.linspace(f01c0 - 1, f01c0 + 1, 20)
f02c0s = np.linspace(f02c0 - 1, f02c0 + 1, 20)

i = 0
gap = 0
for f01d0 in f01d0s:
    for f02d0 in f02d0s:
        i += 1
        rhosb = f01d**2 / f01d0**2 * np.interp(T, Trho, rho)
        rhosc = (f02d**2 - f01d**2) / (f02d0**2 - f01d0**2) * np.interp(T, Trho, rho)

        drhos = rhosb[: len(T)] - rhosc
        try:
            if Dc == 10:
                Tf02d_fit = T[1 / T >= 0.62]
                drhos_fit = drhos[1 / T >= 0.62]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]
            if Dc == 15:
                Tf02d_fit = T[1 / T >= 0.6]
                drhos_fit = drhos[1 / T >= 0.6]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]
            if Dc == 20:
                Tf02d_fit = T[1 / T >= 0.6]
                drhos_fit = drhos[1 / T >= 0.6]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]

            pars0, pars1, ress = bootstrap(1 / Tf02d_fit, np.log(drhos_fit * np.sqrt(Tf02d_fit)), 100)
            gap = np.mean(pars0)

        except:
            pass

        if 4.98 <= abs(gap) <= 5.02:
            # print(gap, f01d0, f02d0)
            rhosb_f = f01d**2 / f01d0**2 * np.interp(T, Trho, rho)
            rhosc_f = (f02d**2 - f01d**2) / (f02d0**2 - f01d0**2) * np.interp(T, Trho, rho)

"estimation of Tlambda"
rhosb_over_rho = f01d**2 / f01d0**2
ax_Tl.plot(T[:-10], rhosb_over_rho[:-10], "o", ms=2, label=rf"{Dc} nm")

model = Model(den_func, independent_vars=["T"], nan_policy="omit")
p0 = model.make_params(Tc=2.165, k0=2.403, k1=-1.14, D=0.33)

mask = (T > 2.072) & np.isfinite(rhosb_over_rho)
rhosb_over_rho_fit = rhosb_over_rho[mask][:-10]
Tf01d_fit = T[mask][:-10]
result = model.fit(rhosb_over_rho_fit, p0, T=Tf01d_fit)
fit = result.best_fit
par_rhos = result.params

ax_Tl.plot(Tf01d_fit, fit, "k--")

axTlins.plot(T[:-10], rhosb_over_rho[:-10], "o", ms=2)
axTlins.plot(Tf01d_fit, fit, "k--")


Tc = par_rhos["Tc"].value
print(rf"{Dc}nm Tc:", Tc)

ax_Tl.set_xlabel("Temperature (K)", fontsize=7)
ax_Tl.set_ylabel("$\\rho_{sb} / \\rho$ (a.u.)", fontsize=7)
ax_Tl.tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
ax_Tl.legend(loc="lower left", framealpha=0, fontsize=7, markerscale=2)
ax_Tl.set_xlim([1.3, 2.2])
ax_Tl.set_ylim([0, 1])
# save = False
# if Dc == 20 and save:
#    fig1.savefig(get_figure_path('Tl_deter.pdf'), transparent=True)

"f0(T=0) correction for cross"

i = 0
gap = 0
for f01c0 in f01c0s:
    for f02c0 in f02c0s:
        i += 1
        rhosb_c = f01c**2 / f01c0**2 * np.interp(T, Trho, rho)
        rhosc_c = (f02c**2 - f01c**2) / (f02c0**2 - f01c0**2) * np.interp(T, Trho, rho)

        drhos_c = rhosb_c[: len(T)] - rhosc_c
        try:
            if Dc == 10:
                Tf02c_fit = T[1 / T >= 0.62]
                drhos_c_fit = drhos_c[1 / T >= 0.62]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]
            if Dc == 15:
                Tf02c_fit = T[1 / T >= 0.6]
                drhos_c_fit = drhos_c[1 / T >= 0.6]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]
            if Dc == 20:
                Tf02c_fit = T[1 / T >= 0.6]
                drhos_c_fit = drhos_c[1 / T >= 0.6]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]

            pars0, pars1, ress = bootstrap(1 / Tf02c_fit, np.log(drhos_c_fit * np.sqrt(Tf02c_fit)), 100)
            gap = np.mean(pars0)

        except:
            pass

        if 4.98 <= abs(gap) <= 5.02:
            # print(gap, f01d0, f02d0)
            rhosb_c_f = f01c**2 / f01c0**2 * np.interp(T, Trho, rho)
            rhosc_c_f = (f02c**2 - f01c**2) / (f02c0**2 - f01c0**2) * np.interp(T, Trho, rho)

"ploting rhosb, rhosc vs Tc - T"
(l15d,) = ax_r[0].plot((Tc - T)[T <= 2.1667], rhosc[T <= 2.1667], "x", ms=4, color="tab:orange", label=rf"{Dc} nm")
(l15c,) = ax_r[1].plot((Tc - T)[T <= 2.167], rhosc_c[T <= 2.167], "x", ms=4, color="tab:orange", label=rf"{Dc} nm")

t = (Tc - T) / Tc

axin_r1.plot(t[t >= 2e-4], rhosb[t >= 2e-4], "o", ms=2, color="tab:orange", label="10 nm", mfc="None", alpha=0.6)
axin_r1.plot(t[T <= 2.1667], rhosc[T <= 2.1667], "P", ms=2, color="tab:orange", alpha=0.6)
axin_r2.plot(
    t[Tc - T >= 0.01], rhosb_c[Tc - T >= 0.01], "o", ms=2, color="tab:orange", label="10 nm", mfc="None", alpha=0.6
)
axin_r2.plot(t[T <= 2.167], rhosc_c[T <= 2.167], "P", ms=2, color="tab:orange", alpha=0.6)

"background dissipation subtraction"
Q1dcut = np.concat((Q1d[T <= 2.162], Q1d[T >= 2.171]))
Tf01dcut = np.concat((T[T <= 2.162], T[T >= 2.171]))
f01dcut = np.concat((f01d[T <= 2.162], f01d[T >= 2.171]))

tab20 = plt.get_cmap("tab20")

ax_a[1].plot(T[T <= 2.168], 1 / Q2c[T <= 2.168], "x", label="$Q_{1c}^{-1}$", color="tab:blue")

Q1d_complement = Q1d[(T > 2.162) & (T < 2.171)]
Tf01d_complement = T[(T > 2.162) & (T < 2.171)]

ax_a[1].plot(Tf01dcut, 1 / Q1dcut, "o", color=tab20(6), label="$Q_{0d}^{-1}$")
ax_a[1].plot(Tf01d_complement, 1 / Q1d_complement, "o", mfc="None", color=tab20(7))

par, _ = curve_fit(power, Tf01dcut[:-11], 1 / Q1dcut[:-11], p0=(2.1768, 1e-2, 0.02))
print(par[0])
ax_a[1].plot(T[T <= par[0]], power(T[T <= par[0]], par[0], par[1], par[2]), "b-", label="fit")

invQ1d_fit = power(T[T > 2.162], par[0], par[1], par[2])

invQ1d_final = np.concat((1 / Q1d[T <= 2.162], invQ1d_fit))

invQdiff = 1 / Q2c - invQ1d_final * f01d / f02c

"plotting invQ vs T and AHNS fit"
ax_AHNS[0].plot(Tc - T[invQdiff <= 0.2][:-12], invQdiff[invQdiff <= 0.2][:-12], "o", mfc="none", label=rf"{Dc} nm")

Ta = np.linspace(1.2, 2.1768, 1_000_000)
roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions fro tabulated temperature
T_shift = Tc - T[::-1]
Ta_shift = 2.1768 - Ta[::-1]
rhon2D_d = np.interp(T_shift, Ta_shift, roton_a)[::-1]  # interpolation of rhon2D to our real measured tempratures

AHNS_fit = False
if AHNS_fit:
    model = Model(ahns_2, independent_vars=["T", "rhosc2D"])
    params = model.make_params(omega=2 * np.pi * 300, D=5e-12, a0=1.5e-8, y0=0.01, scale_factor=0.3, v=0.1, C=0)

    params["omega"].set(vary=False)
    params["v"].set(vary=True)
    params["C"].set(vary=False)
    params["D"].set(vary=True)

    params["a0"].set(vary=False)
    params["y0"].set(vary=True)
    params["scale_factor"].set(vary=True)

    result = model.fit(
        invQdiff[(invQdiff <= 0.2) & (T > 2.0)][:-12],
        params,
        T=T[(invQdiff <= 0.2) & (T > 2.0)][:-12],
        rhosc2D=rhosb_c[(invQdiff <= 0.2) & (T > 2.0)][:-12] * Dc * 1e-9
        - rhon2D_d[(invQdiff <= 0.2) & (T > 2.0)][:-12],
        verbose=True,
        return_full=False,
        jacobian=False,
    )

    fit = result.best_fit
    param = result.params

    print(param["D"])
    print(param["scale_factor"])
    print(param["y0"])
    print(param["C"])
    print(param["v"])

    ax_AHNS[1].plot(Tc - T[(invQdiff <= 0.2) & (T > 2.0)][:-12], fit, "-", color="black")

    save_modelresult(result, str(get_processed_data_path("AHNS_fit_15nm.sav")))

else:
    result = load_modelresult(str(get_processed_data_path("AHNS_fit_15nm.sav")))
    result.best_values["return_full"] = True
    result.best_values["jacobian"] = True
    invQ_fit, ere, TKT = ahns_2(
        T[invQdiff <= 0.2][:-12],
        rhosb_c[invQdiff <= 0.2][:-12] * Dc * 1e-9 - rhon2D_d[invQdiff <= 0.2][:-12],
        **(result.best_values),
    )
    param = result.params

    print(param["D"])
    print(param["scale_factor"])
    print(param["v"])
    print(param["y0"])
    print(param["C"])

    ax_AHNS[0].plot(Tc - T[(invQdiff <= 0.2)][:-12], invQ_fit, "-", color="black")

    Ds.append(param["D"].value)

    TKT_fits.append(TKT)
    ts.append((Tc - TKT) / Tc)

    print("-------------------------------------------------------")
    print(rf"Difference between TKTfit and Tlambda {Dc} nm:", Tc - TKT)
    print("-------------------------------------------------------")

    "plotting normal fluid enhancement"
    rhon_d = rhosb_f - rhosc_f
    rhon_c = rhosb_c_f - rhosc_c_f
    rhon_both = np.concat((rhon_d, rhon_c))
    T_both = np.concat((T, T))

    ax_AHNS[1].plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )

    T_both_fit = T_both[1 / T_both >= 0.6]
    rhon_both_fit = rhon_both[1 / T_both >= 0.6]
    rhon_both_fit = rhon_both_fit[1 / T_both_fit <= 0.7]
    T_both_fit = T_both_fit[1 / T_both_fit <= 0.7]

    pars0_tot, pars1_tot, ress_tot = bootstrap(1 / T_both_fit, np.log(rhon_both_fit * np.sqrt(T_both_fit)), 100)
    gap_tot = np.mean(pars0_tot)
    abs_term_tot = np.mean(pars1_tot)
    gap_err_tot = np.std(pars0_tot)
    print("Bootstrap mean A:", gap_tot)
    print("Bootstrap mean Aerr:", gap_err_tot)
    ax_AHNS[1].plot(1 / np.sort(T_both), np.exp(linfunc(1 / np.sort(T_both), gap_tot, abs_term_tot)), "k--", lw=0.75)

    ax_enh.plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )
    ax_enh.plot(1 / np.sort(T_both), np.exp(linfunc(1 / np.sort(T_both), gap_tot, abs_term_tot)), "k--")

    "plotting collapse of enhancement onto one line"
    ax_col.plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]) * (Dc * 1e-9),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )

    ax_AHNS[1].set_yscale("log")

    "comparison between measured and calculated rhosc"
    Ta = np.linspace(1.2, 2.1768, 1_000_000)
    roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions fro tabulated temperature
    Tf01d_shift = Tc - T[::-1]
    Ta_shift = 2.1768 - Ta[::-1]
    rhon2D_d = np.interp(Tf01d_shift, Ta_shift, roton_a)[
        ::-1
    ]  # interpolation of rhon2D to our real measured tempratures

    rhosc_cal = (rhosb * (Dc * 1e-9) - rhon2D_d) / (Dc * 1e-9)
    rhosc_cal_eps = (rhosb[invQdiff <= 0.2][:-12] * (Dc * 1e-9) - rhon2D_d[invQdiff <= 0.2][:-12]) / (Dc * 1e-9) / ere

    ax_r[0].plot(Tc - T[invQdiff <= 0.2][:-12], rhosc_cal_eps, "-", color="black")

    rhosc_c_cal = (rhosb_c * (Dc * 1e-9) - rhon2D_d) / (Dc * 1e-9)
    rhosc_c_cal_eps = (
        (rhosb_c[invQdiff <= 0.2][:-12] * (Dc * 1e-9) - rhon2D_d[invQdiff <= 0.2][:-12]) / (Dc * 1e-9) / ere
    )

    ax_r[1].plot(Tc - T[invQdiff <= 0.2][:-12], rhosc_c_cal_eps, "-", color="black")

    "calcualtion of TKT from KT theory with and withou correction on surface rotons"

    TKT_noC, rhos_jump_noC = TKT_cal(Dc, rhosb, T, corr=False)
    TKT_C, rhos_jump_C = TKT_cal(Dc, rhosb, T, corr=True)

    ax_r[0].axvline(Tc - TKT_noC, ls="--", color="grey", zorder=10)
    ax_r[0].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=10)
    ax_r[1].axvline(Tc - TKT_noC, ls="--", color="grey", zorder=10)
    ax_r[1].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=10)

    ax_r[0].hlines(
        rhos_jump_C, xmin=(Tc - TKT_C) - 0.0020, xmax=(Tc - TKT_C) + 0.0020, ls="-", color="deeppink", zorder=10
    )
    ax_r[1].hlines(
        rhos_jump_C, xmin=(Tc - TKT_C) - 0.0020, xmax=(Tc - TKT_C) + 0.0020, ls="-", color="deeppink", zorder=10
    )

    ax_AHNS[0].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=11)

    print("-------------------------------------------------------")
    print(rf"Difference TKT_noC and Tl {Dc} nm:", Tc - TKT_noC)
    print(rf"Difference TKT_C and Tl {Dc} nm:", Tc - TKT_C)
    print("-------------------------------------------------------")

# %% 20nm nanochannel
Dc = 20
Dcs.append(Dc)

file = get_processed_data_path("20nm_meas782_cool.npy")

d = np.load(file, allow_pickle=True).item()
T = d["T (K)"]
f01d = d["f01_dir (Hz)"]
f02d = d["f02_dir (Hz)"]
f01c = d["f01_cr (Hz)"]
f02c = d["f02_cr (Hz)"]
Q1d = d["Q1_dir"]
Q2d = d["Q2_dir"]
Q1c = d["Q1_cr"]
Q2c = d["Q2_cr"]

Targ = np.argsort(T)
T = np.sort(T)

f01d = np.array(f01d)[Targ]
f02d = np.array(f02d)[Targ]
f01c = np.array(f01c)[Targ]
f02c = np.array(f02c)[Targ]

Q1d = np.array(Q1d)[Targ]
Q2d = np.array(Q2d)[Targ]
Q1c = np.array(Q1c)[Targ]
Q2c = np.array(Q2c)[Targ]

fig20, ax20 = plt.subplots(2, 1, figsize=(5.14 / 2, 3), constrained_layout=True)

ax20[0].plot(T, f01d, "o", ms=4, c="tab:blue", label="$f_0$-mode")
ax20[0].plot(T[T <= 2.1711], f02d[T <= 2.1711], "o", ms=4, c="tab:orange", label="$f_1$-mode")
ax20[1].plot(T[T <= 2.17335], f01c[T <= 2.17335], "o", ms=4, c="tab:blue", label="$f_0$-mode")
ax20[1].plot(T[T <= 2.17335], f02c[T <= 2.17335], "o", ms=4, c="tab:orange", label="$f_1$-mode")


"Extrapolation of f0(T=0)"
f01dfit = f01d[T <= 1.32]
f02dfit = f02d[T <= 1.32]
Tf01dfit = T[T <= 1.32]
Tf02dfit = T[T <= 1.32]

ax20[0].plot(Tf01dfit, f01dfit, "x", ms=4, color="tab:green", label="Fitted data")
ax20[0].plot(Tf02dfit, f02dfit, "x", ms=4, color="tab:red", label="Fitted data")

p0 = model0.make_params(alpha=1.02, beta=-1.91)
p1 = model1.make_params(alpha=1.96, beta=-0.34)

res0d = model0.fit((f01dfit * 2 * np.pi) ** 2, p0, T=Tf01dfit)
res1d = model1.fit((f02dfit * 2 * np.pi) ** 2, p1, T=Tf02dfit)

f01cfit = f01c[T <= 1.32]
f02cfit = f02c[T <= 1.32]
Tf01cfit = T[T <= 1.32]
Tf02cfit = T[T <= 1.32]

ax20[1].plot(Tf01cfit, f01cfit, "x", ms=4, color="tab:green", label="Fitted data")
ax20[1].plot(Tf02cfit, f02cfit, "x", ms=4, color="tab:red", label="Fitted data")

res0c = model0.fit((f01cfit * 2 * np.pi) ** 2, p0, T=Tf01cfit)
res1c = model1.fit((f02cfit * 2 * np.pi) ** 2, p1, T=Tf02cfit)

a0d = res0d.best_values["alpha"]
b0d = res0d.best_values["beta"]
a1d = res1d.best_values["alpha"]
b1d = res1d.best_values["beta"]

a0c = res0c.best_values["alpha"]
b0c = res0c.best_values["beta"]
a1c = res1c.best_values["alpha"]
b1c = res1c.best_values["beta"]

Tex = np.linspace(0, Tf01dfit[-1], 1000)
ax20[0].plot(Tex, f0_theo(Tex, a0d, b0d) ** 0.5 / (2 * np.pi), "k-", label="Extrapolation fit")
ax20[0].plot(Tex, f1_theo(Tex, a1d, b1d) ** 0.5 / (2 * np.pi), "k-")

f01d0 = f0_theo(0, a0d, b0d) ** 0.5 / (2 * np.pi)
f02d0 = f1_theo(0, a1d, b1d) ** 0.5 / (2 * np.pi)

Tex = np.linspace(0, Tf01cfit[-1], 1000)
ax20[1].plot(Tex, f0_theo(Tex, a0c, b0c) ** 0.5 / (2 * np.pi), "k-", label="Extrapolation fit")
ax20[1].plot(Tex, f1_theo(Tex, a1c, b1c) ** 0.5 / (2 * np.pi), "k-")

f01c0 = f0_theo(0, a0c, b0c) ** 0.5 / (2 * np.pi)
f02c0 = f1_theo(0, a1c, b1c) ** 0.5 / (2 * np.pi)

ax20[0].set_xlim([0, 2.20])
ax20[1].set_xlim([0, 2.20])
ax20[0].set_ylim([0, 1450])
ax20[1].set_ylim([0, 1450])

ax20[0].legend(loc="lower left", framealpha=0, fontsize=7, labelspacing=0.1)
ax20[0].tick_params(direction="in", top=True, right=True, labelsize=7)
ax20[0].set_xlabel("T (K)", fontsize=7)
ax20[0].set_ylabel("f (Hz)", fontsize=7)
ax20[1].legend(loc="lower left", framealpha=0, fontsize=7, labelspacing=0.1)
ax20[1].tick_params(direction="in", top=True, right=True, labelsize=7)
ax20[1].set_xlabel("T (K)", fontsize=7)
ax20[1].set_ylabel("f (Hz)", fontsize=7)
# fig20.savefig(get_figure_path('freq_20nm.pdf'), transparent=True)

"f0(T=0) correction for direct"

f01d0s = np.linspace(f01d0 - 1, f01d0 + 1, 20)
f02d0s = np.linspace(f02d0 - 1, f02d0 + 1, 20)
f01c0s = np.linspace(f01c0 - 1, f01c0 + 1, 20)
f02c0s = np.linspace(f02c0 - 1, f02c0 + 1, 20)

i = 0
gap = 0
for f01d0 in f01d0s:
    for f02d0 in f02d0s:
        i += 1
        rhosb = f01d**2 / f01d0**2 * np.interp(T, Trho, rho)
        rhosc = (f02d**2 - f01d**2) / (f02d0**2 - f01d0**2) * np.interp(T, Trho, rho)

        drhos = rhosb[: len(T)] - rhosc
        try:
            if Dc == 10:
                Tf02d_fit = T[1 / T >= 0.62]
                drhos_fit = drhos[1 / T >= 0.62]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]
            if Dc == 15:
                Tf02d_fit = T[1 / T >= 0.6]
                drhos_fit = drhos[1 / T >= 0.6]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]
            if Dc == 20:
                Tf02d_fit = T[1 / T >= 0.6]
                drhos_fit = drhos[1 / T >= 0.6]
                drhos_fit = drhos_fit[1 / Tf02d_fit <= 0.7]
                Tf02d_fit = Tf02d_fit[1 / Tf02d_fit <= 0.7]

            if i != 363:  # bad estimation causing invalid value in log
                pars0, pars1, ress = bootstrap(1 / Tf02d_fit, np.log(drhos_fit * np.sqrt(Tf02d_fit)), 100)
                gap = np.mean(pars0)

        except:
            pass

        if 4.98 <= abs(gap) <= 5.02:
            # print(gap, f01d0, f02d0)
            rhosb_f = f01d**2 / f01d0**2 * np.interp(T, Trho, rho)
            rhosc_f = (f02d**2 - f01d**2) / (f02d0**2 - f01d0**2) * np.interp(T, Trho, rho)

"estimation of Tlambda"
rhosb_over_rho = f01d**2 / f01d0**2
ax_Tl.plot(T, rhosb_over_rho, "o", ms=2, label=rf"{Dc} nm")

model = Model(den_func, independent_vars=["T"], nan_policy="omit")
p0 = model.make_params(Tc=2.165, k0=2.403, k1=-1.14, D=0.33)

mask = (T > 2.072) & np.isfinite(rhosb_over_rho)
rhosb_over_rho_fit = rhosb_over_rho[mask]
Tf01d_fit = T[mask]
result = model.fit(rhosb_over_rho_fit, p0, T=Tf01d_fit)
fit = result.best_fit
par_rhos = result.params

if Dc == 20:
    ax_Tl.plot(Tf01d_fit, fit, "k--", label="Fit")
else:
    ax_Tl.plot(Tf01d_fit, fit, "k--")

axTlins.plot(T, rhosb_over_rho, "o", ms=2)
axTlins.plot(Tf01d_fit, fit, "k--")

Tc = par_rhos["Tc"].value
print(rf"{Dc}nm Tc:", Tc)

ax_Tl.set_xlabel("Temperature (K)", fontsize=7)
ax_Tl.set_ylabel("$\\rho_{sb} / \\rho$", fontsize=7)
ax_Tl.tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
ax_Tl.legend(loc="upper right", framealpha=0, fontsize=7, markerscale=2)
ax_Tl.set_xlim([1.3, 2.2])
ax_Tl.set_ylim([0, 1])
# save = False
# if Dc == 20 and save:
#    fig1.savefig(get_figure_path('Tl_deter.pdf'), transparent=True)

"f0(T=0) correction for cross"

i = 0
gap = 0
for f01c0 in f01c0s:
    for f02c0 in f02c0s:
        i += 1
        rhosb_c = f01c**2 / f01c0**2 * np.interp(T, Trho, rho)
        rhosc_c = (f02c**2 - f01c**2) / (f02c0**2 - f01c0**2) * np.interp(T, Trho, rho)

        drhos_c = rhosb_c[: len(T)] - rhosc_c
        try:
            if Dc == 10:
                Tf02c_fit = T[1 / T >= 0.62]
                drhos_c_fit = drhos_c[1 / T >= 0.62]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]
            if Dc == 15:
                Tf02c_fit = T[1 / T >= 0.6]
                drhos_c_fit = drhos_c[1 / T >= 0.6]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]
            if Dc == 20:
                Tf02c_fit = T[1 / T >= 0.6]
                drhos_c_fit = drhos_c[1 / T >= 0.6]
                drhos_c_fit = drhos_c_fit[1 / Tf02c_fit <= 0.7]
                Tf02c_fit = Tf02c_fit[1 / Tf02c_fit <= 0.7]

            if i != 365:  # bad estimation causing invalid value in log
                pars0, pars1, ress = bootstrap(1 / Tf02c_fit, np.log(drhos_c_fit * np.sqrt(Tf02c_fit)), 100)
                gap = np.mean(pars0)

        except:
            pass

        if 4.98 <= abs(gap) <= 5.02:
            # print(gap, f01d0, f02d0)
            rhosb_c_f = f01c**2 / f01c0**2 * np.interp(T, Trho, rho)
            rhosc_c_f = (f02c**2 - f01c**2) / (f02c0**2 - f01c0**2) * np.interp(T, Trho, rho)

"ploting rhosb, rhosc vs Tc - T"
(l20d,) = ax_r[0].plot((Tc - T)[T <= 2.1711], rhosc[T <= 2.1711], "x", ms=4, color="tab:green", label=rf"{Dc} nm")
(l20c,) = ax_r[1].plot((Tc - T)[T <= 2.1732], rhosc_c[T <= 2.1732], "x", ms=4, color="tab:green", label=rf"{Dc} nm")

t = (Tc - T) / Tc

axin_r1.plot(t[::10], rhosb[::10], "o", ms=2, color="tab:green", label="10 nm", mfc="None", alpha=0.6)
axin_r1.plot(t[T <= 2.1711], rhosc[T <= 2.1711], "P", ms=2, color="tab:green", alpha=0.3)
axin_r2.plot(
    t[::2][T[::2] <= 2.1732],
    rhosb_c[::2][T[::2] <= 2.1732],
    "o",
    ms=2,
    color="tab:green",
    label="10 nm",
    mfc="None",
    alpha=0.6,
)
axin_r2.plot(t[T <= 2.1732], rhosc_c[T <= 2.1732], "P", ms=2, color="tab:green", alpha=0.3)

"background dissipation subtraction"
Q1dcut = np.concat((Q1d[T <= 2.167], Q1d[T >= 2.175]))
Tf01dcut = np.concat((T[T <= 2.167], T[T >= 2.175]))
f01dcut = np.concat((f01d[T <= 2.167], f01d[T >= 2.175]))

tab20 = plt.get_cmap("tab20")

ax_a[2].plot(T[T <= 2.1728], 1 / Q2c[T <= 2.1728], "x", label="$Q_{1c}^{-1}$", color="tab:blue")

Q1d_complement = Q1d[(T > 2.167) & (T < 2.175)]
Tf01d_complement = T[(T > 2.167) & (T < 2.175)]

ax_a[2].plot(Tf01dcut, 1 / Q1dcut, "o", color=tab20(6), label="$Q_{0d}^{-1}$")
ax_a[2].plot(Tf01d_complement, 1 / Q1d_complement, "o", mfc="None", color=tab20(7))


print("last element:", 1 / Q1dcut[Tf01dcut >= 2.0][-1])
par, _ = curve_fit(power, Tf01dcut[Tf01dcut >= 2.0][:-13], 1 / Q1dcut[Tf01dcut >= 2.0][:-13], p0=(2.1789, 1e-2, 0.02))
print("Fit Tc:", par[0])
ax_a[2].plot(T[T <= par[0]], power(T[T <= par[0]], par[0], par[1], par[2]), "b-", label="fit")

invQ1d_fit = power(T[T > 2.167], par[0], par[1], par[2])

invQ1d_final = np.concat((1 / Q1d[T <= 2.167], invQ1d_fit))

invQdiff = 1 / Q2c - invQ1d_final * f01d / f02c

ax_a[0].set_xlim([2.10, 2.18])
ax_a[1].set_xlim([2.10, 2.18])
ax_a[2].set_xlim([2.10, 2.18])
ax_a[0].set_ylim([-0.05, 0.5])
ax_a[1].set_ylim([-0.05, 0.5])
ax_a[2].set_ylim([-0.05, 0.5])
ax_a[0].tick_params(direction="in", top=True, right=True, labelsize=7)
ax_a[1].tick_params(direction="in", top=True, right=True, labelsize=7)
ax_a[2].tick_params(direction="in", top=True, right=True, labelsize=7)
ax_a[0].legend(loc="best", framealpha=0, fontsize=7)
ax_a[1].legend(loc="best", framealpha=0, fontsize=7)
ax_a[2].legend(loc="upper left", framealpha=0, fontsize=7)
ax_a[1].set_xlabel("Temperature (K)", fontsize=7)
ax_a[0].set_ylabel("$Q^{-1}$", fontsize=7)
ax_a[0].set_title("10 nm", fontsize=8)
ax_a[1].set_title("15 nm", fontsize=8)
ax_a[2].set_title("20 nm", fontsize=8)

"plotting invQ vs T and AHNS fit"
ax_AHNS[0].plot(Tc - T[invQdiff <= 0.25][:-17], invQdiff[invQdiff <= 0.25][:-17], "o", mfc="none", label=rf"{Dc} nm")

AHNS_fit = False

Ta = np.linspace(1.2, 2.1768, 1_000_000)
roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions fro tabulated temperature
T_shift = Tc - T[::-1]
Ta_shift = 2.1768 - Ta[::-1]
rhon2D_d = np.interp(T_shift, Ta_shift, roton_a)[::-1]  # interpolation of rhon2D to our real measured tempratures

if AHNS_fit:
    model = Model(ahns_2, independent_vars=["T", "rhosc2D"])
    params = model.make_params(omega=2 * np.pi * 300, D=1e-12, a0=1.5e-8, y0=0.1, scale_factor=0.1, v=0.05, C=0)

    params["omega"].set(vary=False)
    params["v"].set(vary=True)
    params["C"].set(vary=False)
    params["D"].set(vary=True)  # , min = 1e-16)#, min=1e-6)

    params["a0"].set(vary=False)
    params["y0"].set(vary=True)
    params["scale_factor"].set(vary=True)

    result = model.fit(
        invQdiff[(invQdiff <= 0.25) & (T > 2.1)][:-17],
        params,
        T=T[(invQdiff <= 0.25) & (T > 2.1)][:-17],
        rhosc2D=rhosb_c[(invQdiff <= 0.25) & (T > 2.1)][:-17] * Dc * 1e-9
        - rhon2D_d[(invQdiff <= 0.25) & (T > 2.1)][:-17],
        verbose=True,
        return_full=False,
        jacobian=False,
    )

    fit = result.best_fit
    param = result.params

    print(param["D"])
    print(param["scale_factor"])
    print(param["y0"])
    print(param["C"])
    print(param["v"])

    ax_AHNS[0].plot(Tc - T[(invQdiff <= 0.25) & (T > 2.1)][:-17], fit, "-", color="black")

    save_modelresult(result, str(get_processed_data_path("AHNS_fit_20nm.sav")))
else:
    result = load_modelresult(str(get_processed_data_path("AHNS_fit_20nm.sav")))

    result.best_values["return_full"] = True
    result.best_values["jacobian"] = True
    invQ_fit, ere, TKT = ahns_2(
        T[invQdiff <= 0.25][:-17],
        rhosb_c[invQdiff <= 0.25][:-17] * Dc * 1e-9 - rhon2D_d[invQdiff <= 0.25][:-17],
        **(result.best_values),
    )
    param = result.params

    print(param["D"])
    print(param["scale_factor"])
    print(param["v"])
    print(param["y0"])
    print(param["C"])

    ax_AHNS[0].plot(Tc - T[(invQdiff <= 0.25)][:-17], invQ_fit, "-", color="black", label="AHNS fit")

    Ds.append(param["D"].value)

    TKT_fits.append(TKT)
    ts.append((Tc - TKT) / Tc)

    print("-------------------------------------------------------")
    print(rf"Difference between TKTfit and Tlambda {Dc} nm:", Tc - TKT)
    print("-------------------------------------------------------")

    "plotting normal fluid enhancement"
    rhon_d = rhosb_f - rhosc_f
    rhon_c = rhosb_c_f - rhosc_c_f
    rhon_both = np.concat((rhon_d, rhon_c))
    T_both = np.concat((T, T))

    ax_AHNS[1].plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )

    T_both_fit = T_both[1 / T_both >= 0.6]
    rhon_both_fit = rhon_both[1 / T_both >= 0.6]
    rhon_both_fit = rhon_both_fit[1 / T_both_fit <= 0.7]
    T_both_fit = T_both_fit[1 / T_both_fit <= 0.7]

    pars0_tot, pars1_tot, ress_tot = bootstrap(1 / T_both_fit, np.log(rhon_both_fit * np.sqrt(T_both_fit)), 100)
    gap_tot = np.mean(pars0_tot)
    abs_term_tot = np.mean(pars1_tot)
    gap_err_tot = np.std(pars0_tot)
    print("Bootstrap mean A:", gap_tot)
    print("Bootstrap mean Aerr:", gap_err_tot)
    ax_AHNS[1].plot(
        1 / np.sort(T_both), np.exp(linfunc(1 / np.sort(T_both), gap_tot, abs_term_tot)), "k--", label="fit", lw=0.75
    )

    ax_enh.plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )
    ax_enh.plot(1 / np.sort(T_both), np.exp(linfunc(1 / np.sort(T_both), gap_tot, abs_term_tot)), "k--", label="fit")

    "plotting collapse of enhancement onto one line"
    ax_col.plot(
        1 / T_both[T_both <= TKT],
        rhon_both[T_both <= TKT] * np.sqrt(T_both[T_both <= TKT]) * (Dc * 1e-9),
        "o",
        ms=2,
        label=rf"{Dc} nm",
    )

    Tarr = np.linspace(1.2, 2.2, 100)
    rho_rot = rhon_ch(Tarr, 5) * np.sqrt(Tarr)
    ax_col.plot(1 / Tarr, rho_rot, "k-.", label="Theory")

    ax_col.set_ylim([2e-8, 2e-7])
    ax_col.legend(loc="best", framealpha=0, fontsize=7, markerscale=3)
    ax_col.tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
    ax_col.set_xlabel("$T^{-1}$ (K$^{-1}$)", fontsize=7)
    ax_col.set_ylabel("$\Delta \\rho_n \sqrt{T} D_c $ (kg m$^{-2}$ K$^{1/2}$)", fontsize=7)
    ax_col.set_yscale("log")
    ax_col.set_yticks([1e-7])
    ax_col.tick_params(axis="y", which="minor", labelleft=False)

    ax_AHNS[1].set_yscale("log")

    "comparison between measured and calculated rhosc"
    Ta = np.linspace(1.2, 2.1768, 1_000_000)
    roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions fro tabulated temperature
    Tf01d_shift = Tc - T[::-1]
    Ta_shift = 2.1768 - Ta[::-1]
    rhon2D_d = np.interp(Tf01d_shift, Ta_shift, roton_a)[
        ::-1
    ]  # interpolation of rhon2D to our real measured tempratures

    rhosc_cal = (rhosb * (Dc * 1e-9) - rhon2D_d) / (Dc * 1e-9)
    rhosc_cal_eps = (rhosb[invQdiff <= 0.25][:-17] * (Dc * 1e-9) - rhon2D_d[invQdiff <= 0.25][:-17]) / (Dc * 1e-9) / ere

    # ax_r[0].plot(Tc - T,rhosc_cal,'-',color = 'tab:orange')
    (lbd,) = ax_r[0].plot(Tc - T[invQdiff <= 0.25][:-17], rhosc_cal_eps, "-", color="black", label="$\\rho_{sc}^{th}$")

    rhosc_c_cal = (rhosb_c * (Dc * 1e-9) - rhon2D_d) / (Dc * 1e-9)
    rhosc_c_cal_eps = (
        (rhosb_c[invQdiff <= 0.25][:-17] * (Dc * 1e-9) - rhon2D_d[invQdiff <= 0.25][:-17]) / (Dc * 1e-9) / ere
    )

    (lbc,) = ax_r[1].plot(
        Tc - T[invQdiff <= 0.25][:-17], rhosc_c_cal_eps, "-", color="black", label="$\\rho_{sc}^{th}$"
    )

    "calcualtion of TKT from KT theory with and withou correction on surface rotons"

    TKT_noC, rhos_jump_noC = TKT_cal(Dc, rhosb, T, corr=False)
    TKT_C, rhos_jump_C = TKT_cal(Dc, rhosb, T, corr=True)

    lgd = ax_r[0].axvline(Tc - TKT_noC, ls="--", color="grey", zorder=10, label="$T_{KT}$")
    lpd = ax_r[0].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=10, label="$T_{KT}^{corr}$, $\\rho_s^{jump}$")
    lgc = ax_r[1].axvline(Tc - TKT_noC, ls="--", color="grey", zorder=10, label="$T_{KT}$")
    lpc = ax_r[1].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=10, label="$T_{KT}^{corr}$, $\\rho_s^{jump}$")

    ax_r[0].hlines(
        rhos_jump_C, xmin=(Tc - TKT_C) - 0.0020, xmax=(Tc - TKT_C) + 0.0020, ls="-", color="deeppink", zorder=10
    )
    ax_r[1].hlines(
        rhos_jump_C, xmin=(Tc - TKT_C) - 0.0020, xmax=(Tc - TKT_C) + 0.0020, ls="-", color="deeppink", zorder=10
    )

    ax_AHNS[0].axvline(Tc - TKT_C, ls="--", color="deeppink", zorder=11, label="$T_{KT}^{corr}$")

    print("-------------------------------------------------------")
    print(rf"Difference TKT_noC and Tl {Dc} nm:", Tc - TKT_noC)
    print(rf"Difference TKT_C and Tl {Dc} nm:", Tc - TKT_C)
    print("-------------------------------------------------------")

    ax_AHNS[0].annotate("a", xy=(0.005, 0.230), xycoords="data", annotation_clip=False, fontsize=8, weight="bold")
    ax_AHNS[1].annotate("b", xy=(0.46, 21.5), xycoords="data", annotation_clip=False, fontsize=8, weight="bold")


# %% graph settings

ax_r[0].set_ylabel("$\\rho_{sc}$ (kg m$^{-3}$)", fontsize=7)
# ax_r[1].set_ylabel('$\\rho_{sc}$ (kg m$^{-3}$)', fontsize = 7)
ax_r[0].set_xlabel("$T_{\\lambda} - T$ (K)", fontsize=7)
ax_r[1].set_xlabel("$T_{\\lambda} - T$ (K)", fontsize=7)
ax_r[0].tick_params(direction="in", top=True, right=True, bottom=True, which="both", labelsize=7)  # ,labelbottom=False)
ax_r[1].tick_params(direction="in", top=True, right=True, bottom=True, which="both", labelsize=7)

ax_r[0].set_xlim([0, 0.05])
ax_r[1].set_xlim([0, 0.05])
ax_r[0].set_ylim([0, 25])
ax_r[1].set_ylim([0, 25])

from matplotlib.lines import Line2D

ldummy = Line2D([], [], linestyle="none")

hds = [l10d, l15d, l20d]
hcs = [lpc, lgc, lbc]

labels = [h.get_label() if h is not ldummy else "" for h in hds]
ax_r[0].legend(hds, labels, loc=[22.5 / 60, 2.5 / 3], framealpha=0, fontsize=7, labelspacing=0.05)

labels = [h.get_label() if h is not ldummy else "" for h in hcs]
ax_r[1].legend(hcs, labels, loc=[23.5 / 60, 2.4 / 3], framealpha=0, fontsize=7, labelspacing=0.05)

# ax_a2[0].legend(loc = 'upper center', framealpha = 0, fontsize = 7)
# ax_r[0].legend(loc = 'upper center', framealpha = 0, fontsize = 7, labelspacing = 0.05, ncol = 2)
# ax_a2[1].legend(loc = 'upper center', framealpha = 0, fontsize = 7)
# ax_r[1].legend(loc = 'upper center', framealpha = 0, fontsize = 7, labelspacing = 0.05, ncol = 2)

ax_r[0].set_title("Direct", fontsize=8)
ax_r[1].set_title("Cross", fontsize=8)

ax_r[0].annotate("a", xy=(0.002, 25.5), xycoords="data", annotation_clip=False, fontsize=8, weight="bold")
ax_r[1].annotate("b", xy=(0.002, 25.5), xycoords="data", annotation_clip=False, fontsize=8, weight="bold")

axin_r1.set_xscale("log")
axin_r1.set_yscale("log")
axin_r2.set_xscale("log")
axin_r2.set_yscale("log")

axin_r1.set_xlim([1e-4, 1e-1])
axin_r1.set_ylim([2e-1, 1e3])
axin_r2.set_xlim([1e-3, 1e-1])
axin_r2.set_ylim([2e-1, 1e3])
axin_r1.set_xticks([1e-3, 1e-2])
axin_r2.set_xticks([1e-3, 1e-2])

axin_r1.tick_params(
    direction="in",
    top=True,
    right=True,
    bottom=True,
    which="both",
    labelsize=7,
    labelbottom=False,
    labeltop=True,
    pad=0.5,
)
axin_r2.tick_params(
    direction="in",
    top=True,
    right=True,
    bottom=True,
    which="both",
    labelsize=7,
    labelbottom=False,
    labeltop=True,
    pad=0.5,
)

axin_r1.set_ylabel("$\\rho_s$ (kg m$^{-3}$)", fontsize=7, labelpad=1)
axin_r2.set_ylabel("$\\rho_s$ (kg m$^{-3}$)", fontsize=7, labelpad=1)
axin_r1.set_title("$t = (T_{\\lambda} - T)/T_{\\lambda}$", fontsize=7, pad=1)
axin_r2.set_title("$t = (T_{\\lambda} - T)/T_{\\lambda}$", fontsize=7, pad=1)

ta = np.linspace(1e-4, 1e-1)
A = 0.7e3
bulk = A * ta ** (0.67)

axin_r1.plot(ta, bulk, "--", color="black")
axin_r2.plot(ta, bulk, "--", color="black")

axin_r1.text(0.5e-3, 20, "$\\rho_{sb} \propto t^{0.67}$", rotation=29, color="black", fontsize=7)
axin_r2.text(2e-3, 45, "$\\rho_{sb} \propto t^{0.67}$", rotation=17, color="black", fontsize=7)

ax_AHNS[0].legend(loc="best", framealpha=0, fontsize=7)
ax_AHNS[0].tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
ax_AHNS[0].set_xlabel("$T_{\lambda} - T$ (K)", fontsize=7)
ax_AHNS[0].set_ylabel("$Q^{-1}$", fontsize=7)
ax_AHNS[0].set_ylim([0, 0.225])
ax_AHNS[0].set_xlim([0, 0.04])

ax_AHNS[1].legend(loc="upper center", framealpha=0, fontsize=7, ncol=2, columnspacing=0.25, markerscale=3)
ax_AHNS[1].tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
ax_AHNS[1].set_xlabel("$T^{-1}$ (K$^{-1}$)", fontsize=7, labelpad=2)
ax_AHNS[1].set_ylabel("$\Delta \\rho_n \sqrt{T} $ (kg m$^{-3}$ K$^{1/2}$)", fontsize=7)
ax_AHNS[1].set_xlim([0.45, 0.57])
ax_AHNS[1].set_ylim([2.5, 20])
ax_AHNS[1].tick_params(axis="y", which="minor", labelleft=False)

ax_enh.legend(loc="best", framealpha=0, fontsize=7, markerscale=3)
ax_enh.tick_params(direction="in", top=True, right=True, which="both", labelsize=7)
ax_enh.set_xlabel("$T^{-1}$ (K$^{-1}$)", fontsize=7, labelpad=2)
ax_enh.set_ylabel("$\Delta \\rho_n \sqrt{T} $ (kg m$^{-3}$ K$^{1/2}$)", fontsize=7)
# ax_enh.set_xlim([0.45,0.57])
ax_enh.set_ylim([1, 20])
ax_enh.tick_params(axis="y", which="minor", labelleft=False)
ax_enh.set_yscale("log")


# %% comparison figure wiht previous data
def rhos_func(T, Tc):
    k0 = 2.403
    k1 = -1.14
    D = 0.33
    ksi = 0.6717
    delta = 0.5
    t = 1 - T / Tc
    rhos = k0 * (1 + k1 * abs(t)) * abs(t) ** (ksi) * (1 + D * abs(t) ** delta) * np.interp(T, Trho, rho)
    return rhos


def TKT_cal(Dc, rhosb, T, corr=False):
    Dc = Dc * 1e-9
    m = 6.65e-27
    h = 6.62607e-34
    kB = 1.3806e-23

    gap = 5
    if corr == False:
        rhos_con_interp = rhosb * Dc
    elif corr == True:
        rhos_con_interp = rhosb * Dc - rhon_ch(T, gap)

    for ix in range(len(T) - 1):
        RS = 8 * np.pi * kB * (m / h) ** 2 * T[ix]
        if rhos_con_interp[ix] >= RS >= rhos_con_interp[ix + 1]:
            TKT_cal = T[ix]
            rhos_TKT = RS / Dc

    return TKT_cal, rhos_TKT


Ls = 10 ** np.linspace(np.log10(1.1), np.log10(200), 51)

Ts = np.linspace(1.2, 2.1768, int(1e6))

rhos_a0 = rhos[Trhos < 2.072]
Trhos0 = Trhos[Trhos < 2.072]

Trhos1 = np.linspace(2.072, 2.1768, 1000000)
rhos_a1 = rhos_func(Trhos1, 2.1768)


rhos_a_all = np.concat((rhos_a0, rhos_a1))[10:]
Trhos_all = np.concat((Trhos0, Trhos1))[10:]

tKT_noCs = []
tKT_Cs = []
Tl0 = 2.1768
for L in Ls:
    TKT_noC, _ = TKT_cal(L, rhos_a_all, Trhos_all, corr=False)
    TKT_C, _ = TKT_cal(L, rhos_a_all, Trhos_all, corr=True)
    tKT_noCs.append((Tl0 - TKT_noC) / Tl0)
    tKT_Cs.append((Tl0 - TKT_C) / Tl0)

xTC = [0.007691552097523878, 0.009840269504292823, 0.018350012466511904, 0.06474240246458907, 0.07376191237204302]
yTC = [157.04449858925997, 135.1082342571968, 96.15116384641448, 56.60319020478367, 50.978419131776754]

xAFR = [0.0012938624582652155, 0.00016367638102580755]
yAFR = [486.9675251658631, 2149.7421098187]

xCR = [0.002378065301951827, 0.003086814200577513, 0.0035854647284751014]
yCR = [
    339.82083289425594,
    288.55411544551396,
    240.26019110628854,
]

Dcs = np.array(Dcs)

fig_com, ax_com = plt.subplots(1, 1, figsize=(5.14 / 2, 2.5), constrained_layout=True)
ax_com.plot(xAFR, yAFR, "P", label="AFR", color="tab:blue")
ax_com.plot(xCR, yCR, "D", label="crit. thin.", fillstyle="none", color="tab:blue")
ax_com.plot(xTC, yTC, "o", label="therm. con.", fillstyle="none", color="tab:blue")
ax_com.plot(tKT_noCs, Ls * 10, "-", color="tab:blue", label="static theory")
ax_com.plot(tKT_Cs, Ls * 10, "-", color="tab:orange", label="corr. theory")
ax_com.plot(ts, Dcs * 10, "o", color="blue", label="this work")

ax_com.tick_params(direction="in", top=True, right=True, labelsize=7, which="both")
ax_com.grid()
ax_com.set_xlabel("$t = (T_{\lambda} - T_{KT})/T_{\lambda}$", fontsize=7)
ax_com.set_ylabel("Confinement ($\\AA$)", fontsize=7)
ax_com.legend(loc="best", framealpha=0, fontsize=7)
ax_com.set_xscale("log")
ax_com.set_yscale("log")
ax_com.set_xlim([1e-4, 1e-1])
ax_com.set_ylim([10, 10000])

# fig_r.savefig(get_figure_path('fig2_new_nomD.pdf'), transparent=True)
# fig_AHNS.savefig(get_figure_path('fig3_new.pdf'), transparent=True)
# fig_com.savefig(get_figure_path('fig4_new.pdf'), transparent=True)
# fig_a.savefig(get_figure_path('SI_fin_invQ.pdf'), transparent=True)
# fig_Tl.savefig(get_figure_path('Tl_deter.pdf'), transparent=True)
# fig_enh.savefig(get_figure_path('enh.pdf'), transparent=True)
# fig_col.savefig(get_figure_path('collapse.pdf'), transparent=True)


# %% equilibrium during transition
path1 = get_processed_data_path("10nm_meas31_cool.npy")
path2 = get_processed_data_path("10nm_meas3_warmup.npy")

files = [path1, path2]
fig3, ax3 = plt.subplots(1, 2, figsize=(5.14 * 2 / 3, 2), constrained_layout=True)  #

for file in files:
    d = np.load(file, allow_pickle=True).item()

    Tf01d = np.array(d["T (K)"])
    Tf02d = np.array(d["T (K)"])
    Tf01c = np.array(d["T (K)"])
    Tf02c = np.array(d["T (K)"])

    Tf01darg = np.argsort(Tf01d)
    Tf02darg = np.argsort(Tf02d)
    Tf01carg = np.argsort(Tf01c)
    Tf02carg = np.argsort(Tf02c)

    Tf01d = np.sort(Tf01d)
    Tf02d = np.sort(Tf02d)
    Tf01c = np.sort(Tf01c)
    Tf02c = np.sort(Tf02c)

    Q1d = np.array(d["Q1_dir"])[Tf01darg]
    Q2d = np.array(d["Q2_dir"])[Tf02darg]
    Q1c = np.array(d["Q1_cr"])[Tf01carg]
    Q2c = np.array(d["Q2_cr"])[Tf02carg]

    f01d = np.array(d["f01_dir (Hz)"])[Tf01darg]
    f02d = np.array(d["f02_dir (Hz)"])[Tf02darg]
    f01c = np.array(d["f01_cr (Hz)"])[Tf01carg]
    f02c = np.array(d["f02_cr (Hz)"])[Tf02carg]

    Tf01d = Tf01d[Q1d > 0]
    Tf02d = Tf02d[Q2d > 0]
    Tf01c = Tf01c[Q1c > 0]
    Tf02c = Tf02c[Q2c > 0]

    f01d = f01d[Q1d > 0]
    f02d = f02d[Q2d > 0]
    f01c = f01c[Q1c > 0]
    f02c = f02c[Q2c > 0]

    Q1d = Q1d[Q1d > 0]
    Q2d = Q2d[Q2d > 0]
    Q1c = Q1c[Q1c > 0]
    Q2c = Q2c[Q2c > 0]

    w1d = f01d / Q1d
    w2d = f02d / Q2d
    w1c = f01c / Q1c
    w2c = f02c / Q2c

    if "cool" in str(file):
        mar = "o"
        lab = "cooldown"
        s = 5
        col1 = "navy"
        col2 = "royalblue"
    elif "warmup" in str(file):
        mar = "x"
        lab = "warmup"
        s = 3
        col1 = "coral"
        col2 = "orange"

    Tc = 2.178580531718905  # fitted T_lambda for the 10nm resonator

    ax3[0].plot(Tc - Tf01d, 1 / Q1d, rf"{mar}", ms=s, mfc="None", color=col1, label=rf"$f_0$, {lab}")
    if "cool" in str(file):
        ax3[0].plot(
            Tc - Tf02d[Tc - Tf02d >= 0.0167],
            1 / Q2d[Tc - Tf02d >= 0.0167],
            rf"{mar}",
            ms=s,
            mfc="None",
            color=col2,
            label=rf"$f_1$, {lab}",
        )
    else:
        ax3[0].plot(Tc - Tf02d, 1 / Q2d, rf"{mar}", ms=s, mfc="None", color=col2, label=rf"$f_1$, {lab}")
    ax3[1].plot(Tc - Tf01c, 1 / Q1c, rf"{mar}", ms=s, mfc="None", color=col1, label=rf"$f_0$, {lab}")
    ax3[1].plot(Tc - Tf02c, 1 / Q2c, rf"{mar}", ms=s, mfc="None", color=col2, label=rf"$f_1$, {lab}")


ax3[0].set_xlim([-0.01, 0.06])
ax3[1].set_xlim([-0.01, 0.06])
ax3[0].set_ylim([0, 1])
ax3[1].set_ylim([0, 0.2])
ax3[0].axvline(0, lw=1, ls="--", c="black")
ax3[1].axvline(0, lw=1, ls="--", c="black")
ax3[0].tick_params(top=True, right=True, direction="in", labelsize=7)
ax3[1].tick_params(top=True, right=True, direction="in", labelsize=7)
ax3[0].set_xlabel("$T_{\lambda} - T$ (K)", fontsize=7)
ax3[1].set_xlabel("$T_{\lambda} - T$ (K)", fontsize=7)
ax3[0].set_ylabel("$Q^{-1}$", fontsize=7)
ax3[0].set_title("Direct", fontsize=8)
ax3[1].set_title("Cross", fontsize=8)
ax3[0].legend(loc="best", framealpha=0, fontsize=7, labelspacing=0.05, handletextpad=0.2)


# fig3.tight_layout()
# fig3.savefig(get_figure_path('equilibrium.pdf'), transparent=True)
