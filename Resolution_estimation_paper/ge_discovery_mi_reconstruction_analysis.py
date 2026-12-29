"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_contrast import get_derenzo_contrast_function
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from Derenzo_phantom.psf_mtf_regression import fit_mtf


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, img_peaks = get_ground_truth_derenzo_image()
    derenzo_contrast_2d, derenzo_contrast_3d = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, highest_order=20, use_plateau=False, use_all_profiles=False, apply_correction=True)


    iterations, img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none', z_offset=0., z_sel=True)
    # its, img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none_CASToR_SENS_MAP', z_offset=0., z_sel=True)

    # img = img[:, :, :, its == 500].squeeze()

    wave_number_samples = np.linspace(0, 4, 1000)

    # dim = 1
    dim = 2

    cmap = plt.cm.viridis
    norm = LogNorm(vmin=iterations[0], vmax=iterations[-1])

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # colors = colors[:4] + colors[:4]
    # line_styles = ['-'] * 4 + ['--'] * 4

    for ii in range(iterations.size):
        wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(img[:, :, :, ii], axis=-1))
        # wave_numbers, contrast_values, contrast_errors = derenzo_contrast_3d(images[ii])
        ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color=cmap(norm(iterations[ii])), alpha=0.25)

        fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')
        ax.plot(wave_number_samples, fitted_function(wave_number_samples), color=cmap(norm(iterations[ii])))

    ax.set_xlim(0, 3)
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 0.5, 1.])
    ax.set_xlabel(r'Wave number $k$ [1/mm]')
    ax.set_ylabel('MTF')

    plt.show()

    return 0


if __name__ == "__main__":
    main()
