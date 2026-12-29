"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    fwhm_brain_insert_variants = np.load(sys.path[0] + '/Data/FWHM_brain_insert_variants.npy')
    fwhm_error_brain_insert_variants = np.load(sys.path[0] + '/Data/FWHM_error_brain_insert_variants.npy')
    fwhm_theory_brain_insert_variants = np.load(sys.path[0] + '/Data/FWHM_theory_brain_insert_variants.npy')

    fwhm_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_non_collinearity.npy')
    fwhm_error_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_error_non_collinearity.npy')
    fwhm_theory_non_collinearity = np.load(sys.path[0] + '/Data/FWHM_theory_non_collinearity.npy')

    fwhm_theory_non_collinearity = np.sqrt(fwhm_theory_non_collinearity ** 2 + fwhm_theory_brain_insert_variants[1, :] ** 2)

    x = np.arange(4)
    dx = 0.1

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(x - dx, fwhm_brain_insert_variants[0, :], yerr=fwhm_error_brain_insert_variants[0, :], capsize=2, fmt='_', linestyle='none', color='tab:blue', label='Variant 1')
    ax.scatter(x - dx, fwhm_theory_brain_insert_variants[0, :], s=20, edgecolors='none', facecolors='tab:blue')
    # ax.scatter(x - dx, 0.95 * fwhm_theory_brain_insert_variants[0, :], s=20, edgecolors='tab:blue', facecolors='none')

    ax.errorbar(x, fwhm_brain_insert_variants[1, :], yerr=fwhm_error_brain_insert_variants[1, :], capsize=2, fmt='_', linestyle='none', color='tab:orange', label='Variant 2')
    ax.scatter(x, fwhm_theory_brain_insert_variants[1, :], s=20, edgecolors='none', facecolors='tab:orange')
    # ax.scatter(x, 0.95 * fwhm_theory_brain_insert_variants[1, :], s=20, edgecolors='tab:orange', facecolors='none')

    ax.errorbar(x + dx, fwhm_non_collinearity[2, :], yerr=fwhm_error_non_collinearity[2, :], capsize=2, fmt='_', linestyle='none', color='tab:red', label='Variant 2\nw/ non-col.')
    ax.scatter(x + dx, fwhm_theory_non_collinearity, s=20, edgecolors='none', facecolors='tab:red')
    # ax.scatter(x + dx, 0.95 * fwhm_theory_non_collinearity, s=20, edgecolors='tab:red', facecolors='none')

    # Dummy plots
    p0 = ax.errorbar(np.nan, np.nan, yerr=np.nan, capsize=2, fmt='_', linestyle='none', color='k')
    p1 = ax.scatter(np.nan, np.nan, s=20, edgecolors='none', facecolors='k')
    # p2 = ax.scatter(np.nan, np.nan, s=20, edgecolors='k', facecolors='none')

    ax.set_xticks(x)
    ax.set_xticklabels(['ALL', 'TB-TB', 'TB-BI', 'BI-BI'])
    ax.set_ylabel('FWHM [mm]')

    legend = ax.legend(loc='upper right', ncol=3, frameon=True)

    # ax.legend([p0, p1, p2], ['Recon.', 'Theory', r'$0.95\cdot\mathrm{Theory}$'], loc='lower left', frameon=True)
    ax.legend([p0, p1], ['Recon.', 'Theory'], loc='lower left', frameon=True)
    ax.add_artist(legend)

    ax.set_ylim(2.0 - 0.315, 3.5 + 0.315)
    ax.set_xlim(-0.5, 3.5)
    print(ax.get_xlim())

    # ax.scatter(x - dx, sqrt_c(squared_diff[0, :]), s=20, edgecolors='none', facecolors='tab:blue')
    # ax.scatter(x - dx, factor * fwhm_theo_geo, s=20, edgecolors='tab:blue', facecolors='none')

    # ax.errorbar(x, sqrt_c(squared_diff[1, :]), yerr=bb[1, :], capsize=2, fmt='_', linestyle='none', color='tab:orange')
    # ax.scatter(x, sqrt_c(squared_diff[1, :]), s=20, edgecolors='none', facecolors='tab:orange')

    # ax.errorbar(x + dx, sqrt_c(squared_diff[2, :]), yerr=bb[2, :], capsize=2, fmt='_', linestyle='none', color='tab:red')
    # ax.scatter(x + dx, sqrt_c(squared_diff[2, :]), s=20, edgecolors='none', facecolors='tab:red')

    # ax.plot(x, np.ones(x.shape) * 0.438, linestyle='--', color='k')
    # ax.set_ylim(0.3, 0.6)
    plt.show()
    return 0


def sqrt_c(x):
    return np.sign(x) * np.sqrt(np.abs(x))


if __name__ == "__main__":
    main()
