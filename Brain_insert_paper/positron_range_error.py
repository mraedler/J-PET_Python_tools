"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    fwhm_event_selection_phantom = np.load(sys.path[0] + '/Data/FWHM_event_selection_phantom.npy')
    fwhm_error_event_selection_phantom = np.load(sys.path[0] + '/Data/FWHM_error_event_selection_phantom.npy')

    fwhm_event_selection_phantom_f18 = np.load(sys.path[0] + '/Data/FWHM_event_selection_phantom_F18.npy')
    fwhm_error_event_selection_phantom_f18 = np.load(sys.path[0] + '/Data/FWHM_error_event_selection_phantom_F18.npy')

    squared_diff = fwhm_event_selection_phantom_f18 ** 2 - fwhm_event_selection_phantom ** 2
    squared_diff_error = np.sqrt((2 * fwhm_event_selection_phantom_f18 * fwhm_error_event_selection_phantom_f18) ** 2 +
                                 (2 * fwhm_event_selection_phantom * fwhm_error_event_selection_phantom) ** 2)

    print(fwhm_event_selection_phantom)
    print(fwhm_event_selection_phantom_f18)

    bb = squared_diff_error / (2 * np.sqrt(np.abs(squared_diff) + 0))
    # bb = (sqrt_c(squared_diff + squared_diff_error) - sqrt_c(squared_diff - squared_diff_error)) / 2

    x = np.arange(4)
    dx = 0.15

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    ax.errorbar(x - dx, sqrt_c(squared_diff[0, :]), yerr=bb[0, :], capsize=2, fmt='_', linestyle='none', color='tab:blue', label='True')
    # ax.scatter(x - dx, sqrt_c(squared_diff[0, :]), s=20, edgecolors='none', facecolors='tab:blue')
    # ax.scatter(x - dx, factor * fwhm_theo_geo, s=20, edgecolors='tab:blue', facecolors='none')

    ax.errorbar(x, sqrt_c(squared_diff[1, :]), yerr=bb[1, :], capsize=2, fmt='_', linestyle='none', color='tab:orange', label='Time')
    # ax.scatter(x, sqrt_c(squared_diff[1, :]), s=20, edgecolors='none', facecolors='tab:orange')

    ax.errorbar(x + dx, sqrt_c(squared_diff[2, :]), yerr=bb[2, :], capsize=2, fmt='_', linestyle='none', color='tab:red', label='Energy')
    # ax.scatter(x + dx, sqrt_c(squared_diff[2, :]), s=20, edgecolors='none', facecolors='tab:red')

    x_lim = ax.get_xlim()
    ax.plot(x_lim, [0.438, 0.438], linestyle='--', color='k')
    ax.set_xlim(x_lim)

    ax.set_xticks(x)
    ax.set_xticklabels(['ALL', 'TB-TB', 'TB-BI', 'BI-BI'])
    ax.set_ylabel(r'FWHM difference [mm]')
    ax.set_ylim(-2.2, 3.2)
    ax.legend(loc='upper left', ncol=3)


    # ax.set_ylim(0.3, 0.6)
    plt.show()
    return 0


def sqrt_c(x):
    return np.sign(x) * np.sqrt(np.abs(x) + 0)
    # return np.sqrt(np.abs(x))


if __name__ == "__main__":
    main()
