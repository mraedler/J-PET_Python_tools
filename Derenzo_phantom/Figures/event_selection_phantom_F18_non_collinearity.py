"""
Compare the resolution inside the brain insert with and without non-collinearity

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
from CASToR.vis import vis_3d


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image()
    derenzo_contrast_2d, derenzo_contrast_3d = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=20, use_all_profiles=False, apply_correction=True)

    it = 200

    reconstruction_dir = '/Derenzo_400_ps_4_18_mm_phantom_F18_non_collinearity/2026-05-07_09-22-19'

    img_all_true = load_derenzo_image(reconstruction_dir + '/ALL_true', it=it)
    img_tbtb_true = load_derenzo_image(reconstruction_dir + '/TB-TB_true', it=it)
    img_tbbi_true = load_derenzo_image(reconstruction_dir + '/TB-BI_true', it=it)
    img_bibi_true = load_derenzo_image(reconstruction_dir + '/BI-BI_true', it=it)

    img_all_energy = load_derenzo_image(reconstruction_dir + '/ALL_energy', it=it)
    img_tbtb_energy = load_derenzo_image(reconstruction_dir + '/TB-TB_energy', it=it)
    img_tbbi_energy = load_derenzo_image(reconstruction_dir + '/TB-BI_energy', it=it)
    img_bibi_energy = load_derenzo_image(reconstruction_dir + '/BI-BI_energy', it=it)

    img_all_time = load_derenzo_image(reconstruction_dir + '/ALL_time', it=it)
    img_tbtb_time = load_derenzo_image(reconstruction_dir + '/TB-TB_time', it=it)
    img_tbbi_time = load_derenzo_image(reconstruction_dir + '/TB-BI_time', it=it)
    img_bibi_time = load_derenzo_image(reconstruction_dir + '/BI-BI_time', it=it)

    images = [img_all_true, img_tbtb_true, img_tbbi_true, img_bibi_true,
              img_all_time, img_tbtb_time, img_tbbi_time, img_bibi_time,
              img_all_energy, img_tbtb_energy, img_tbbi_energy, img_bibi_energy]

    wave_number_samples = np.linspace(0, 4, 1000)

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    colors = colors[:4] + colors[:4] + colors[:4]
    line_styles = ['-'] * 4 + ['--'] * 4 + [':'] * 4

    # dim = 1
    dim = 2

    fwhm = np.zeros((3, 4), dtype=float)
    fwhm_error = np.zeros((3, 4), dtype=float)

    for ii in range(len(images)):
        wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(images[ii], axis=-1))
        # wave_numbers, contrast_values, contrast_errors = derenzo_contrast_3d(images[ii])
        ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color=colors[ii], alpha=0.25)

        fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')
        # print_value_and_error(fwhm_hermite_gaussian(*p_opt, dim=dim), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian(sigma, alpha, dim=dim), p_opt, p_err))
        print_value_and_error(fwhm_hermite_gaussian_percentile(*p_opt, dim=dim), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=dim), p_opt, p_err))
        # print_value_and_error(fwhm_hermite_gaussian_frequency(*p_opt), error_propagation(fwhm_hermite_gaussian_frequency, p_opt, p_err))

        fwhm[ii // 4, ii % 4] = fwhm_hermite_gaussian_percentile(*p_opt, dim=dim)
        fwhm_error[ii // 4, ii % 4] = error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=dim), p_opt, p_err)

        # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial')
        # print_value_and_error(fwhm_plateau_polynomial_definition(*p_opt, dim=dim), error_propagation(lambda k_one_half, alpha: fwhm_plateau_polynomial_definition(k_one_half, alpha, dim=dim), p_opt, p_err))
        # print_value_and_error(fwhm_plateau_polynomial_percentile(*p_opt, dim=dim), error_propagation(lambda k_one_half, alpha: fwhm_plateau_polynomial_percentile(k_one_half, alpha, dim=dim), p_opt, p_err))
        # print_value_and_error(fwhm_plateau_polynomial_frequency(*p_opt), error_propagation(fwhm_plateau_polynomial_frequency, p_opt, p_err))

        ax.plot(wave_number_samples, fitted_function(wave_number_samples), color=colors[ii], linestyle=line_styles[ii])

        if (ii+1) % 4 == 0:
            print()

    # np.save(sys.path[1] + '/Brain_insert_paper/Data/FWHM_event_selection_phantom_F18.npy', fwhm)
    # np.save(sys.path[1] + '/Brain_insert_paper/Data/FWHM_error_event_selection_phantom_F18.npy', fwhm_error)

    # Dummy plots for the legend
    ax.plot(np.nan, color=colors[0], label='ALL')
    ax.plot(np.nan, color=colors[1], label='TB-TB')
    ax.plot(np.nan, color=colors[2], label='TB-BI')
    ax.plot(np.nan, color=colors[3], label='BI-BI')
    p1, = ax.plot(np.nan, linestyle='-', color='k')
    p2, = ax.plot(np.nan, linestyle='--', color='k')
    p3, = ax.plot(np.nan, linestyle=':', color='k')

    ax.set_xlim(0, 3)
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 0.5, 1.])
    ax.set_xlabel(r'Wave number $k$ [1/mm]')
    ax.set_ylabel('MTF')
    legend = ax.legend(loc='upper right', frameon=False)
    ax.legend([p1, p2, p3], ['True', 'Time', 'Energy'], loc='lower left', frameon=False, title='Event selection')
    ax.add_artist(legend)

    plt.show()

    return 0


if __name__ == "__main__":
    main()
