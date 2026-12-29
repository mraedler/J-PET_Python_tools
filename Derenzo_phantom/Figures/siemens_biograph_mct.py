"""
Compare the resolution of different brain inserts

Author: Martin Rädler
"""
# Python libraries
import sys
import numpy as np
from matplotlib import pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_contrast import get_derenzo_contrast_function
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from Derenzo_phantom.psf_mtf_library import (fwhm_hermite_gaussian_definition, fwhm_hermite_gaussian_percentile, fwhm_hermite_gaussian_frequency,
                                             fwhm_plateau_polynomial_definition, fwhm_plateau_polynomial_percentile, fwhm_plateau_polynomial_frequency)
from Derenzo_phantom.psf_mtf_regression import fit_mtf
from Derenzo_phantom.print_significant_digits import print_value_and_error, error_propagation


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image(size_factor=3)
    derenzo_contrast_2d, derenzo_contrast_3d = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr,
                                                                             highest_order=20, use_plateau=True, use_all_profiles=False, apply_correction=True)

    it = 500

    # img = load_derenzo_image('/Derenzo_phantom/2026-07-29_12-02-16/ALL_none', it=it, z_offset=0.)
    img = load_derenzo_image('/Derenzo_phantom/2026-08-31_14-44-31/ALL_none', it=it, z_offset=0.)

    # fig, ax = plt.subplots()
    # ax.imshow(np.mean(img, axis=-1).T, origin='lower')
    # plt.show()

    wave_number_samples = np.linspace(0, 4, 1000)

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # colors = colors[:4] + colors[:4]
    # line_styles = ['-'] * 4 + ['--'] * 4

    # dim = 1
    dim = 2

    wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(img, axis=-1))
    # wave_numbers, contrast_values, contrast_errors = derenzo_contrast_3d(images[ii])
    ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color=colors[0], alpha=0.25)

    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')
    print(p_opt)
    # print_value_and_error(fwhm_hermite_gaussian(*p_opt, dim=dim), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian(sigma, alpha, dim=dim), p_opt, p_err))
    print_value_and_error(fwhm_hermite_gaussian_percentile(*p_opt, dim=dim), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=dim), p_opt, p_err))
    # print_value_and_error(fwhm_hermite_gaussian_frequency(*p_opt), error_propagation(fwhm_hermite_gaussian_frequency, p_opt, p_err))

    # fwhm[ii // 4, ii % 4] = fwhm_hermite_gaussian_percentile(*p_opt, dim=dim)
    # fwhm_error[ii // 4, ii % 4] = error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=dim), p_opt, p_err)

    # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial')
    # print_value_and_error(fwhm_plateau_polynomial_definition(*p_opt, dim=dim), error_propagation(lambda k_one_half, alpha: fwhm_plateau_polynomial_definition(k_one_half, alpha, dim=dim), p_opt, p_err))
    # print_value_and_error(fwhm_plateau_polynomial_percentile(*p_opt, dim=dim), error_propagation(lambda k_one_half, alpha: fwhm_plateau_polynomial_percentile(k_one_half, alpha, dim=dim), p_opt, p_err))
    # print_value_and_error(fwhm_plateau_polynomial_frequency(*p_opt), error_propagation(fwhm_plateau_polynomial_frequency, p_opt, p_err))

    ax.plot(wave_number_samples, fitted_function(wave_number_samples), color=colors[0])

    ax.set_xlim(0, 3)
    # ax.set_xlim(0, 2.5)
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 0.5, 1.])
    ax.set_xlabel(r'Wave number $k$ [1/mm]')
    ax.set_ylabel('MTF')
    # legend = ax.legend(frameon=False)
    # ax.legend([p1, p2], ['Variant 1', 'Variant 2'], loc='lower left', frameon=False)
    # ax.add_artist(legend)

    plt.show()

    return 0


if __name__ == "__main__":
    main()
