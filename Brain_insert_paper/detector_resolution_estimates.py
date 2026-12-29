"""
Comparison between different detector resolution estimates

@author: Martin Rädler
"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    d_minus_one = 2  # [mm]
    d_plus_one = 3  # [mm]

    p = np.linspace(-1, 1, 201)

    plt.rcParams.update({'font.size': 16})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8, 3))
    # ax.plot(p, fwhm_def(p, d_plus_one))
    # ax.plot(p, fwhm_def(p, d_plus_one, d_plus_one), linestyle='--')
    # ax.plot(p, fwhm_pct(p, d_plus_one))
    # ax.plot(p, fwhm_pct(p, d_plus_one, d_plus_one), linestyle='--')
    # ax.plot(p, fwhm_std(p, d_plus_one))
    # ax.plot(p, fwhm_std(p, d_plus_one, d_plus_one), linestyle='--')

    ax0.plot(p, fwhm_def(p, d_minus_one), linestyle='-', color='tab:blue', label=r'$\mathrm{FWHM}_\mathrm{def}$')
    ax0.plot(p, fwhm_pct(p, d_minus_one), linestyle='-', color='tab:orange', label=r'$\mathrm{FWHM}_\mathrm{pct}$')
    ax0.plot(p, fwhm_std(p, d_minus_one), linestyle='-', color='tab:green', label=r'$\mathrm{FWHM}_\mathrm{std}$')

    ax0.plot(p, fwhm_def(p, d_plus_one), linestyle='--', color='tab:blue')
    ax0.plot(p, fwhm_pct(p, d_plus_one), linestyle='--', color='tab:orange')
    ax0.plot(p, fwhm_std(p, d_plus_one), linestyle='--', color='tab:green')
    ax0.set_xlim(-1, 1)
    # ax0.set_xticks([-1, 0, 1])
    ax0.set_ylim(2, 6)
    legend = ax0.legend(frameon=True, ncol=3)

    # Dummy plots for the second legend
    p0, = ax0.plot(np.nan, linestyle='-', color='k')
    p1, = ax0.plot(np.nan, linestyle='--', color='k')

    ax0.legend([p0, p1], [r'$D=2$ mm', r'$D=3$ mm'], frameon=False)
    ax0.add_artist(legend)
    ax0.set_xlabel(r'$\tilde{p}$')
    ax0.set_ylabel('FWHM [mm]')


    ax1.plot(p, fwhm_def(p, d_minus_one, d_plus_one), color='tab:blue')
    ax1.plot(p, fwhm_pct(p, d_minus_one, d_plus_one), color='tab:orange')
    ax1.plot(p, fwhm_std(p, d_minus_one, d_plus_one), color='tab:green')
    ax1.set_xlim(-1, 1)
    # ax1.set_xticks([-1, 0, 1])
    ax1.set_ylim(2, 6)
    ax1.set_yticklabels([])
    ax1.set_xlabel(r'$\tilde{p}$')
    ax1.text(-0.9, 5, r'$D_\text{-1}=2$ mm' + '\n' + r'$D_1=3$ mm', ha='left')
    plt.show()

    return 0


def d_plus(p, d_minus_one, d_plus_one):
    return d_minus_one * (1 - p) / 2 + d_plus_one * (1 + p) / 2


def d_minus(p, d_minus_one, d_plus_one):
    return d_minus_one * (1 - p) / 2 - d_plus_one * (1 + p) / 2


def fwhm_def(*args):
    if len(args) == 2:
        return args[1] * (1 + np.abs(args[0]))
    if len(args) == 3:
        return d_plus(*args) + np.abs(d_minus(*args))


def fwhm_pct(*args):
    if len(args) == 2:
        fwhm = np.zeros(args[0].shape)
        inside = np.abs(args[0]) < 3 / 5
        outside = np.abs(args[0]) >= 3 / 5
        fwhm[inside] = 2 - np.sqrt(1 - args[0][inside] ** 2)
        fwhm[outside] = 3 * (1 + np.abs(args[0][outside])) / 4
        return args[1] * fwhm
    if len(args) == 3:
        fwhm = np.zeros(args[0].shape)
        p_lower = - (4 * args[2] - args[1]) / (4 * args[2] + args[1])
        p_upper = (4 * args[1] - args[2]) / (4 * args[1] + args[2])
        inside = (args[0] >= p_lower) & (args[0] <= p_upper)
        outside = (args[0] < p_lower) | (args[0] > p_upper)
        fwhm[inside] = 2 * d_plus(args[0][inside], args[1], args[2]) - np.sqrt(args[1] * args[2]) * np.sqrt(1 - args[0][inside] ** 2)
        fwhm[outside] = 3 * (d_plus(args[0][outside], args[1], args[2]) + np.abs(d_minus(args[0][outside], args[1], args[2]))) / 4
        return fwhm


def fwhm_std(*args):
    if len(args) == 2:
        return args[1] * np.sqrt(1 + args[0] ** 2)
    if len(args) == 3:
        return np.sqrt((1 - args[0]) ** 2 * args[1] ** 2 / 2 + (1 + args[0]) ** 2 * args[2] ** 2 / 2)


if __name__ == "__main__":
    main()
