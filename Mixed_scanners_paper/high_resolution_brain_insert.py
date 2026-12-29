"""

"""
# Python libraries
import sys
from tqdm import trange
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt

from Brain_insert_paper.load_root_hist import load_thnd
from Derenzo_phantom.get_derenzo_image import load_derenzo_image, get_ground_truth_derenzo_image
from Derenzo_phantom.get_derenzo_contrast import get_derenzo_contrast_function
from CASToR.read_interfile import read_interfile
from CASToR.analyze_coincidences import read_coincidences_binary
from CASToR.vis import vis_3d
from Legacy.CASToR.lut import read_lut_binary
from Derenzo_phantom.psf_mtf_library import (fwhm_hermite_gaussian_definition, fwhm_hermite_gaussian_percentile, fwhm_hermite_gaussian_frequency,
                                             fwhm_plateau_polynomial_definition, fwhm_plateau_polynomial_percentile, fwhm_plateau_polynomial_frequency)
from Derenzo_phantom.psf_mtf_regression import fit_mtf, adjust_mtf, blur_ground_truth
from Derenzo_phantom.print_significant_digits import print_value_and_error, error_propagation


def main():
    p = np.array([0.317, 0.490, 0.193])
    fwhm = np.array([3.03, 1.26, 0.52])
    # fwhm = np.array([2.9, 1.26, 0.52])
    n = -2
    # n = 2
    # print(np.sum(p * fwhm ** n) ** (1 / n))
    # sys.exit()

    # img = load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/ALL_true', it=500)
    img1 = load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/TB-TB_true', it=100)
    # img2 = load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/TB-BI_true', it=500)
    # img3 = load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/BI-BI_true', it=500)
    # vis_3d(img3)
    # fig, ax = plt.subplots()
    # ax.imshow(np.mean(img1 * 0.317 + img2 * 0.490 + 0.193 * img3, axis=-1).T, origin='lower')
    # plt.show()

    img_rec = np.mean(img1, axis=-1)


    _, _, x_grid, y_grid, _, _, _, _, _, img_peaks = get_ground_truth_derenzo_image(size_factor=1)
    img_gt = np.sum(img_peaks, axis=-1)
    x = (x_grid[:-1] + x_grid[1:]) / 2
    y = (y_grid[:-1] + y_grid[1:]) / 2
    img_bgt = blur_ground_truth(x, y, img_gt, 'hermite-gaussian', [1.8, 1])

    img_bgt += 0.0185
    img_bgt *= np.sum(img_rec * img_bgt) / np.sum(img_bgt ** 2)

    interpolator_rec = RegularGridInterpolator((x, y), img_rec)
    interpolator_bgt = RegularGridInterpolator((x, y), img_bgt)

    phi = np.arange(0, 360, 60) / 360 * 2 * np.pi
    rho = np.array([8, 10, 12, 14, 16])
    # rho = np.linspace(8, 16, 10)
    rho_mesh, phi_mesh = np.meshgrid(rho, phi, indexing='ij')
    # rho_mesh, phi_mesh = rho_mesh.flatten(), phi_mesh.flatten()
    rho_mesh, phi_mesh = np.reshape(rho_mesh, (1, rho_mesh.size)), np.reshape(phi_mesh, (1, phi_mesh.size))
    x_c_mesh, y_c_mesh = rho_mesh * np.cos(phi_mesh), rho_mesh * np.sin(phi_mesh)
    x_d_mesh, y_d_mesh = - np.sin(phi_mesh), np.cos(phi_mesh)

    s = np.linspace(-4.5, 4.5, 101)[:, np.newaxis]
    x_itp = x_c_mesh + x_d_mesh * s
    y_itp = y_c_mesh + y_d_mesh * s

    aa = interpolator_rec((x_itp, y_itp))
    bb = interpolator_bgt((x_itp, y_itp))


    extent = [x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]]
    plt.rcParams.update({'font.size': 16})
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(10, 5))
    im0 = ax0.imshow(img_rec.T, origin='lower', extent=extent)
    ax0.plot(x_itp, y_itp, color='tab:blue')
    ax0.set_title('Reconstruction', fontsize=16)
    ax0.set_xlabel(r'$x$ [mm]')
    ax0.set_ylabel(r'$y$ [mm]')

    im1 = ax1.imshow(img_bgt.T, origin='lower', extent=extent)
    ax1.plot(x_itp, y_itp, color='tab:red')
    im0.set_clim(im1.get_clim())
    ax1.set_yticklabels([])
    ax1.set_xlabel(r'$x$ [mm]')
    ax1.set_title('Blurred ground truth', fontsize=16)

    ax2.plot(s, aa, alpha=0.1, color='tab:blue')
    ax2.plot(s, np.mean(aa, axis=1), color='tab:blue', label='Recon-\nstruction')
    ax2.plot(s, bb, alpha=0.1, color='tab:red')
    ax2.plot(s, np.mean(bb, axis=1), color='tab:red', label='Blurred\nground\ntruth')
    ax2.set_ylim(0, 5)
    ax2.set_xlim(s[0], s[-1])
    ax2.set_xticks([-4, -2, 0, 2, 4])
    ax2.set_title('Profiles', fontsize=16)
    ax2.set_aspect(9/5)
    ax2.set_xlabel(r'$s$ [mm]')
    ax2.legend(frameon=False, fontsize=12)
    plt.show()


    fig, ax = plt.subplots()
    # ax.imshow(img_gt.T, origin='lower')
    # ax.imshow(img_bgt.T, origin='lower')
    ax.imshow(img_rec.T, origin='lower', extent=extent)
    ax.plot(x_itp, y_itp)
    plt.show()

    sys.exit()

    fig, ax = plt.subplots()

    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image(size_factor=2)
    derenzo_contrast_2d, _ = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=20, use_plateau=False, use_all_profiles=False, apply_correction=True)

    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_2/2026-09-30_15-13-38/ALL_true'))
    ax.plot(iterations, fwhms, linestyle='-', color='tab:blue', label='ALL_true_2')
    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_2/2026-09-30_15-13-38/TB-TB_true'))
    ax.plot(iterations, fwhms, linestyle='-', color='tab:orange', label='TB-TB_true_2')
    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_2/2026-09-30_15-13-38/TB-BI_true'))
    ax.plot(iterations, fwhms, linestyle='-', color='tab:green', label='TB-BI_true_2')
    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_2/2026-09-30_15-13-38/BI-BI_true'))
    ax.plot(iterations, fwhms, linestyle='-', color='tab:red', label='BI-BI_true_2')

    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks = get_ground_truth_derenzo_image(size_factor=1)
    derenzo_contrast_2d, _ = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, highest_order=20, use_plateau=False, use_all_profiles=False, apply_correction=True)

    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/ALL_true'))
    ax.plot(iterations, fwhms, linestyle='--', color='tab:blue', label='ALL_true_1')
    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/TB-TB_true'))
    ax.plot(iterations, fwhms, linestyle='--', color='tab:orange', label='TB-TB_true_1')
    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/TB-BI_true'))
    ax.plot(iterations, fwhms, linestyle='--', color='tab:green', label='TB-BI_true_1')
    iterations, fwhms, fwhm_errors = get_resolution_iterations(derenzo_contrast_2d, *load_derenzo_image('/Derenzo_1/2026-10-01_12-01-50/BI-BI_true'))
    ax.plot(iterations, fwhms, linestyle='--', color='tab:red', label='BI-BI_true_1')

    ax.set_xscale('log')

    plt.show()

    sys.exit()

    # vis_3d(img)

    fig, ax = plt.subplots()
    # ax.imshow(np.mean(img, axis=-1).T, origin='lower', extent=[x[0], x[-1], y[0], y[-1]])
    ax.imshow(np.mean(img, axis=-1).T, origin='lower')
    plt.show()


    wave_number_samples = np.linspace(0, 12, 1000)
    wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(img, axis=-1))
    # wave_numbers, contrast_values, contrast_errors = derenzo_contrast_3d(images[ii])

    adjust_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')

    # sys.exit()

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # colors = colors[:4] + colors[:4]
    # line_styles = ['-'] * 4 + ['--'] * 4

    # dim = 1
    dim = 2

    ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color=colors[0], alpha=0.25)

    # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='gaussian')
    # print(p_opt[0])
    # sys.exit()
    # print_value_and_error(fwhm_hermite_gaussian_percentile(p_opt[0], 0, dim=dim),
    #                       error_propagation(lambda sigma: fwhm_hermite_gaussian_percentile(sigma, 0, dim=dim), p_opt, p_err))

    fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')
    # fitted_function, p_opt, p_err = fit_mtf(wave_numbers[wave_numbers < 4], contrast_values[wave_numbers < 4], contrast_errors, model='hermite-gaussian')
    # fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='plateau-polynomial')
    print(p_opt)
    # p_opt = np.array([0.6, 0.5])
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

    ax.set_xlim(0, 12)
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


def show_source_distribution():
    bin_edges, bin_centers, d_tbtb = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_2/2026-09-29_10-48-28/TBTB_source_radius.root')
    bin_edges, bin_centers, d_tbbi = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_2/2026-09-29_10-48-28/TBBI_source_radius.root')
    bin_edges, bin_centers, d_bibi = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_2/2026-09-29_10-48-28/BIBI_source_radius.root')

    bin_edges, bin_centers, d_tbtb_raw = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_2/2026-09-29_10-48-28_raw/TBTB_source_radius.root')
    bin_edges, bin_centers, d_tbbi_raw = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_2/2026-09-29_10-48-28_raw/TBBI_source_radius.root')
    bin_edges, bin_centers, d_bibi_raw = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_2/2026-09-29_10-48-28_raw/BIBI_source_radius.root')

    fig, ax = plt.subplots()
    ax.stairs(d_tbtb, edges=bin_edges, linestyle='-', color='tab:blue', label='TB-TB')
    ax.stairs(d_tbbi, edges=bin_edges, linestyle='-', color='tab:orange', label='TB-BI')
    ax.stairs(d_bibi, edges=bin_edges, linestyle='-', color='tab:green', label='BI-BI')

    ax.stairs(d_tbtb_raw, edges=bin_edges, linestyle='--', color='tab:blue', label='TB-TB')
    ax.stairs(d_tbbi_raw, edges=bin_edges, linestyle='--', color='tab:orange', label='TB-BI')
    ax.stairs(d_bibi_raw, edges=bin_edges, linestyle='--', color='tab:green', label='BI-BI')

    ax.legend()
    plt.show()
    return 0


def black_hole():
    # img = load_derenzo_image('/Derenzo_2/2026-09-29_10-48-28/ALL_true', it=100)
    # img = load_derenzo_image('/Derenzo_2/2026-09-29_10-48-28/TB-TB_true', it=300)
    # img = load_derenzo_image('/Derenzo_2/2026-09-29_10-48-28/TB-BI_true', it=200)
    x, y, z, img = load_derenzo_image('/Derenzo_2/2026-09-29_10-48-28/BI-BI_true', it=500, return_coords=True)
    # vis_3d(img)

    fig, ax = plt.subplots()
    ax.imshow(np.mean(img, axis=-1).T, origin='lower', extent=[x[0], x[-1], y[0], y[-1]])
    plt.show()

    # coincidences = read_coincidences_binary('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo_2/2026-09-29_10-48-28/TB-TB_true.cdf')
    coincidences = read_coincidences_binary('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo_2/2026-09-29_10-48-28/BI-BI_true.cdf')

    # coincidences = read_coincidences_binary('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo_2/2026-09-30_15-13-38/TB-TB_true.cdf')
    # coincidences = read_coincidences_binary('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo_2/2026-09-30_15-13-38/BI-BI_true.cdf')

    lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/TB_J-PET_7th_gen_brain_insert_WHR_1_18_1_mm.lut')

    c = np.random.choice(coincidences.size, size=1000, replace=False)

    c1_sel = lut[coincidences[c]['c1']]
    c2_sel = lut[coincidences[c]['c2']]

    fig, ax = plt.subplots()
    ax.plot([c1_sel['Posx'], c2_sel['Posx']], [c1_sel['Posy'], c2_sel['Posy']])
    plt.show()

    return 0


def get_resolution_iterations(derenzo_contrast_2d, iterations, imgs):

    fwhms = np.zeros(iterations.size)
    fwhm_errors = np.zeros(iterations.size)

    for ii in trange(imgs.shape[-1]):
        wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(imgs[:, :, :, ii], axis=-1))
        fitted_function, p_opt, p_err = fit_mtf(wave_numbers, contrast_values, contrast_errors, model='hermite-gaussian')

        fwhms[ii] = fwhm_hermite_gaussian_percentile(*p_opt, dim=2)
        fwhm_errors[ii] = error_propagation(lambda sigma, alpha: fwhm_hermite_gaussian_percentile(sigma, alpha, dim=2), p_opt, p_err)
        # print_value_and_error(fwhms[ii], fwhm_errors[ii])

    return iterations, fwhms, fwhm_errors


if __name__ == "__main__":
    # show_source_distribution()
    # black_hole()
    main()
