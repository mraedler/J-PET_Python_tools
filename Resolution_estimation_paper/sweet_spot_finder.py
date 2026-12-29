"""

"""
# Python libraries
import sys
import numpy as np
from tqdm import trange
import matplotlib.pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_image import load_derenzo_image, get_ground_truth_derenzo_image
from Derenzo_phantom.get_derenzo_contrast import get_derenzo_contrast_function
from Derenzo_phantom.psf_mtf_regression import blur_ground_truth
from Derenzo_phantom.psf_mtf_library import (fwhm_hermite_gaussian_definition, fwhm_hermite_gaussian_percentile, fwhm_hermite_gaussian_frequency,
                                             fwhm_plateau_polynomial_definition, fwhm_plateau_polynomial_percentile, fwhm_plateau_polynomial_frequency)
from Derenzo_phantom.psf_mtf_regression import fit_mtf, get_mtf
from Derenzo_phantom.print_significant_digits import print_value_and_error, error_propagation


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image(size_factor=3)
    x, y = (x_grid[:-1] + x_grid[1:]) / 2, (y_grid[:-1] + y_grid[1:]) / 2
    derenzo_contrast_2d, _ = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=10, use_plateau=False, use_all_profiles=False, apply_correction=False)

    # diameters = 2 * radii

    _, _, _, mtf_model = get_mtf('hermite-gaussian')
    # _, _, _, mtf_model = get_mtf('plateau-polynomial')

    img_ground_truth = np.sum(img_peaks, axis=-1)

    sigma_set = np.linspace(0.05, 3)
    alpha_set = np.linspace(0, 1, 50)

    sigma_set = np.array([1.5])
    alpha_set = np.array([0.5])

    plot = True

    p_opts = np.zeros((sigma_set.size, alpha_set.size, 2))

    fwhms_set = np.zeros((sigma_set.size, alpha_set.size))
    fwhms_opt = np.zeros((sigma_set.size, alpha_set.size))

    # for ii in trange(sigma_set.size-1, sigma_set.size):
    for ii in trange(sigma_set.size):
        for jj in trange(alpha_set.size):
            p_set = [sigma_set[ii], alpha_set[jj]]
            fwhms_set[ii, jj] = fwhm_hermite_gaussian_percentile(*p_set, dim=2)
            print(fwhms_set[ii, jj])

            aaa = np.fft.fft2(img_ground_truth)
            k = np.fft.fftfreq(img_ground_truth.shape[0], d=x_grid[1] - x_grid[0])
            kx_mesh, ky_mesh = np.meshgrid(k, k)

            bbb = mtf_model(2 * np.pi * np.sqrt(kx_mesh ** 2 + ky_mesh ** 2), *p_set)
            img_blurred = np.real(np.fft.ifft2(aaa * bbb))

            # img_blurred = blur_ground_truth(x, y, img_ground_truth, 'hermite-gaussian', p_set)
            # img_blurred = blur_ground_truth(x, y, img_ground_truth, 'plateau-polynomial', p_set, n_cut=150)

            # fig, ax = plt.subplots()
            # # ax.imshow(ggg.T, origin='lower')
            # ax.imshow((ggg - img_blurred).T, origin='lower')
            # plt.show()

            # fig, ax = plt.subplots()
            # # ax.imshow(img_ground_truth.T, origin='lower')
            # ax.imshow(img_blurred.T, origin='lower')
            # plt.show()

            if plot:
                # plt.rcParams.update({'font.size': 16})
                # fig, ax = plt.subplots(figsize=(6.4, 4.0))
                fig, ax = plt.subplots()
                colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

            wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(img_blurred)
            print(wave_numbers)
            sys.exit()
            if plot:
                ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color=colors[0], alpha=0.25)

            # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='gaussian')
            fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')
            # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial')
            # print(p_opt)
            # p_opts[ii, jj, :] = p_opt
            fwhms_opt[ii, jj] = fwhm_hermite_gaussian_percentile(*p_opt, dim=2)
            print(fwhms_opt[ii, jj])

            # print_value_and_error(fwhm_hermite_gaussian_percentile(*p_opt, dim=2), error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=2), p_opt, p_err))

            # print(p_opt)

            if plot:
                wave_number_samples = np.linspace(0, 4, 1000)
                ax.plot(wave_number_samples, fitted_function(wave_number_samples), color=colors[0])

                # ax.set_xlim(0, 3)
                # ax.set_ylim(-0.1, 1.1)
                ax.set_xlim(0, 4)
                # ax.set_xlim(0, 5)
                ax.set_ylim(-0.1, 1.1)
                # ax.set_yticks([0, 0.5, 1.])
                ax.set_xlabel(r'Wave number $k$ [1/mm]')
                ax.set_ylabel('MTF')
                plt.show()

    # np.save('./Sweet_spot/sigma_set.npy', sigma_set)
    # np.save('./Sweet_spot/alpha_set.npy', alpha_set)
    # np.save('./Sweet_spot/fwhm_set.npy', fwhms_set)
    # np.save('./Sweet_spot/fwhm_opt.npy', fwhms_opt)
    # np.save('./Sweet_spot/p_opts.npy', p_opts)

    return 0


def analyze_sweet_spot():

    sigma_set = np.load('./Sweet_spot/sigma_set.npy')
    alpha_set = np.load('./Sweet_spot/alpha_set.npy')
    fwhms_set = np.load('./Sweet_spot/fwhm_set.npy')
    fwhms_opt = np.load('./Sweet_spot/fwhm_opt.npy')
    p_opts = np.load('./Sweet_spot/p_opts.npy')

    # print(fwhms_opt[0, :])

    # print(p_opts[:, :, 1] == 1.)
    aa = (p_opts[:, :, 0] >= 1.82) & (p_opts[:, :, 0] <= 1.84) & (p_opts[:, :, 1] >= 0.99) & (p_opts[:, :, 1] <= 1.)

    print(fwhms_set[aa])
    print(fwhms_opt[aa])

    fig, ax = plt.subplots()
    # ax.imshow(fwhms_set)
    # ax.imshow(fwhms_opt)
    ax.imshow((fwhms_set / fwhms_opt).T, origin='lower', clim=(0.95, 1.05))
    # ax.imshow(p_opts[:, :, 1].T, origin='lower')
    # ax.plot(sigma_set, p_opts[:, 0])
    # ax.plot(sigma_set, p_opts[:, 1])
    # ax.plot(fwhms_set[:, 0], fwhms_opt[:, 0])
    # ax.plot(fwhms_set, fwhms_opt)
    # ax.plot(sigma_set, p_opts[:, 0, 0])
    # ax.plot(sigma_set, p_opts[:, :, 1])
    # ax.plot(np.mean(fwhms_set[:, 25:], axis=-1), np.mean(fwhms_opt[:, 25:], axis=-1))
    # ax.plot(fwhms_set[:, 0], fwhms_opt[:, 0])

    # x_lim = ax.get_xlim()
    # ax.plot([0, 5], [0, 5])
    # ax.set_xlim([0, 5])
    # ax.set_ylim([0, 5])

    plt.show()
    return 0


if __name__ == "__main__":
    main()
    # analyze_sweet_spot()

