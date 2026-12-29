"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt

# Auxiliary functions
from get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from get_derenzo_contrast import get_derenzo_contrast_function
from psf_mtf_regression import fit_mtf
from psf_mtf_library import (fwhm_hermite_gaussian_definition, fwhm_hermite_gaussian_percentile, fwhm_hermite_gaussian_frequency,
                             fwhm_plateau_polynomial_definition, fwhm_plateau_polynomial_percentile, fwhm_plateau_polynomial_frequency)
from print_significant_digits import print_value_and_error, error_propagation


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image(size_factor=3)
    # derenzo_contrast_2d, _ = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=20, use_plateau=False, use_all_profiles=False, apply_correction=True)

    # GE
    img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none', z_offset=0., it=200)
    # img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none_CASToR_SENS_MAP', z_offset=0., it=200)

    # Siemens
    # img = load_derenzo_image('/Derenzo_phantom/2026-08-31_14-44-31/ALL_none', z_offset=0., it=200)

    frequency_samples = np.linspace(0, 4, 1000)

    # model = 'hermite-gaussian'
    model = 'plateau-polynomial'

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    derenzo_contrast_2d, _ = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=20, use_plateau=False, use_all_profiles=False, apply_correction=True)
    wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(img, axis=-1))
    ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color='tab:blue', alpha=0.25)
    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian', include_amplitude=False)
    ax.plot(frequency_samples, fitted_function(frequency_samples), color='tab:blue')
    print_value_and_error(fwhm_hermite_gaussian_percentile(*p_opt, dim=2), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=2), p_opt, p_err))

    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial', include_amplitude=False)
    ax.plot(frequency_samples, fitted_function(frequency_samples), color='tab:blue', linestyle='--')
    print_value_and_error(fwhm_plateau_polynomial_percentile(*p_opt, dim=2), error_propagation(lambda sigma, alpha: fwhm_plateau_polynomial_percentile(sigma, alpha, dim=2), p_opt, p_err))


    derenzo_contrast_2d, _ = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=20, use_plateau=True, use_all_profiles=False, apply_correction=True)
    wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(img, axis=-1))
    ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color='tab:orange', alpha=0.25)
    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian', include_amplitude=False)
    ax.plot(frequency_samples, fitted_function(frequency_samples), color='tab:orange')
    print_value_and_error(fwhm_hermite_gaussian_percentile(*p_opt, dim=2), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=2), p_opt, p_err))

    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial', include_amplitude=False)
    ax.plot(frequency_samples, fitted_function(frequency_samples), color='tab:orange', linestyle='--')
    print_value_and_error(fwhm_hermite_gaussian_percentile(*p_opt, dim=2), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=2), p_opt, p_err))



    ax.set_xlim(0, 3)
    ax.set_ylim(-0.1, 1.1)

    plt.show()

    return 0


if __name__ == "__main__":
    main()
