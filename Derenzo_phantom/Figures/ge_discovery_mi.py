"""
Compare the resolution of different brain inserts

Author: Martin Rädler
"""
# Python libraries
import sys
import numpy as np
from scipy.special import erf
from scipy.optimize import curve_fit
from matplotlib import pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_contrast import get_derenzo_contrast_function
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from Derenzo_phantom.psf_mtf_library import (fwhm_hermite_gaussian_definition, fwhm_hermite_gaussian_percentile, fwhm_hermite_gaussian_frequency,
                                             fwhm_plateau_polynomial_definition, fwhm_plateau_polynomial_percentile, fwhm_plateau_polynomial_frequency)
from Derenzo_phantom.psf_mtf_regression import fit_mtf
from Derenzo_phantom.print_significant_digits import print_value_and_error, error_propagation
from CASToR.vis import vis_3d
from Resolution_estimation_paper.geometry_tools import uniform_spacing


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image(size_factor=3)
    derenzo_contrast_2d, derenzo_contrast_3d = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr,
                                                                             highest_order=20, use_plateau=True, use_all_profiles=False, apply_correction=True)

    # it = 200
    it = 500

    # img = load_derenzo_image('/Derenzo_depth_2/2026-06-15_09-39-01/ALL_none_2', it=it, z_offset=0.)
    # img = load_derenzo_image('/Derenzo_depth_2/2026-06-15_09-39-01/ALL_none', it=it, z_offset=0.)
    # img = load_derenzo_image('/Derenzo/2026-07-28_15-08-18/ALL_none', it=it, z_offset=0.)
    img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none', it=it, z_offset=0.)
    # img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none_CASToR_SENS_MAP', it=it, z_offset=0., z_sel=True)
    # img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none_CASToR_SENS_MAP', it=it, z_offset=0., z_sel=False)
    # vis_3d(img)

    # dz = 1.0
    # z = uniform_spacing(80) * dz
    # p = np.sum(img, axis=(0, 1))
    #
    # def fit_function(x, mu, sigma, a, b):
    #     return a + b * erf((x - mu) / (np.sqrt(2) * sigma))
    #
    # p_opt_minus, _ = curve_fit(lambda x, *args: fit_function(x, -25, *args), z[np.abs(z + 25) < 5], p[np.abs(z + 25) < 5], p0=(1, 1, 1))
    # p_opt_plus, _ = curve_fit(lambda x, *args: fit_function(x, 25, *args), z[np.abs(z - 25) < 5], p[np.abs(z - 25) < 5], p0=(1, 1, 1))
    # print((p_opt_minus[0] - p_opt_plus[0]) / 2)
    #
    # fig, ax = plt.subplots()
    # ax.plot(z, p)
    # ax.plot(z, fit_function(z, -25, *p_opt_minus))
    # ax.plot(z, fit_function(z, 25, *p_opt_plus))
    # plt.show()

    # fig, ax = plt.subplots()
    # ax.imshow(np.mean(img, axis=-1).T, origin='lower', clim=(0, .1))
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

    # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='gaussian')
    # print(p_opt[0])
    # sys.exit()
    # print_value_and_error(fwhm_hermite_gaussian_percentile(p_opt[0], 0, dim=dim),
    #                       error_propagation(lambda sigma: fwhm_hermite_gaussian_percentile(sigma, 0, dim=dim), p_opt, p_err))

    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')
    # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial')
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
