"""

"""
import sys
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def main():
    fwhm_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_non_collinearity.npy')
    fwhm_error_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_error_non_collinearity.npy')

    # # Quadratic
    # fwhm_theory_brain_insert_variants = np.load(sys.path[0] + '/Data/FWHM_theory_brain_insert_variants.npy')[1, :]
    # fwhm_theory_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_theory_non_collinearity.npy')[0, :]

    # Harmonic
    fwhm_theory_brain_insert_variants = np.load(sys.path[0] + '/Data/FWHM_theory_brain_insert_variants.npy')[3, :]
    fwhm_theory_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_theory_non_collinearity.npy')[1, :]

    #
    fwhm_theory = np.array([fwhm_theory_brain_insert_variants,
                            np.sqrt(fwhm_theory_brain_insert_variants ** 2 + fwhm_theory_non_collinearity ** 2 / 2),
                            np.sqrt(fwhm_theory_brain_insert_variants ** 2 + fwhm_theory_non_collinearity ** 2)])

    #

    def get_fwhm_theory_alt(alpha):
        # return alpha * fwhm_theory
        return np.array([alpha * fwhm_theory_brain_insert_variants,
                         np.sqrt((alpha * fwhm_theory_brain_insert_variants) ** 2 + fwhm_theory_non_collinearity ** 2 / 2),
                         np.sqrt((alpha * fwhm_theory_brain_insert_variants) ** 2 + fwhm_theory_non_collinearity ** 2)])

    def cost_function(alpha):
        return np.sum((fwhm_non_collinearity - get_fwhm_theory_alt(alpha)) ** 2)

    p_opt = minimize(cost_function, x0=np.array([1.]))
    alpha_opt = p_opt.x[0]
    print(alpha_opt)
    fwhm_theory_alt = get_fwhm_theory_alt(alpha_opt)

    x = np.arange(4)
    dx = 0.15

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    ax.errorbar(x - dx, fwhm_non_collinearity[0, :], yerr=fwhm_error_non_collinearity[0, :], capsize=2, fmt='_', linestyle='none', color='tab:blue', label='W/o non-col.')
    ax.scatter(x - dx, fwhm_theory[0, :], s=20, edgecolors='none', facecolors='tab:blue')
    ax.scatter(x - dx, fwhm_theory_alt[0, :], s=20, edgecolors='tab:blue', facecolors='none')

    ax.errorbar(x, fwhm_non_collinearity[1, :], yerr=fwhm_error_non_collinearity[1, :], capsize=2, fmt='_', linestyle='none', color='tab:orange', label='W/ non-col.\n(standard)')
    ax.scatter(x, fwhm_theory[1, :], s=20, edgecolors='none', facecolors='tab:orange')
    ax.scatter(x, fwhm_theory_alt[1, :], s=20, edgecolors='tab:orange', facecolors='none')

    ax.errorbar(x + dx, fwhm_non_collinearity[2, :], yerr=fwhm_error_non_collinearity[2, :], capsize=2, fmt='_', linestyle='none', color='tab:red', label='W/ non-col.\n(correction)')
    ax.scatter(x + dx, fwhm_theory[2, :], s=20, edgecolors='none', facecolors='tab:red')
    ax.scatter(x + dx, fwhm_theory_alt[2, :], s=20, edgecolors='tab:red', facecolors='none')

    # Dummy plots
    p0 = ax.errorbar(np.nan, np.nan, yerr=np.nan, capsize=2, fmt='_', linestyle='none', color='k')
    p1 = ax.scatter(np.nan, np.nan, s=20, edgecolors='none', facecolors='k')
    p2 = ax.scatter(np.nan, np.nan, s=20, edgecolors='k', facecolors='none')

    ax.set_xticks(x)
    ax.set_xticklabels(['ALL', 'TB-TB', 'TB-BI', 'BI-BI'])
    ax.set_ylabel('FWHM [mm]')

    legend = ax.legend(loc='upper right', frameon=True)

    ax.legend([p0, p1, p2], ['Recon.', 'Theory', r'Theory ($%1.2f\cdot\mathrm{FWHM}_\mathrm{det}$)' % alpha_opt], loc='lower left', frameon=False)
    ax.add_artist(legend)

    ax.set_ylim(2.0 - 0.315, 3.5 + 0.315)

    plt.show()

    return 0


if __name__ == '__main__':
    main()
