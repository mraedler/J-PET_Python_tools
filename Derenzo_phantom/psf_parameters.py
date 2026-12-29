"""


Author: Martin Rädler
"""
# Python libraries
import sys
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf
import matplotlib.pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_contrast import get_derenzo_contrast_function
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from Derenzo_phantom.psf_gaussian_expansion import fit_psf_frequency_domain_1d, fwhm_1d, error_propagation, print_value_and_error
from CASToR.vis import vis_3d


def main():
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, img_peaks = get_ground_truth_derenzo_image()
    derenzo_contrast_2d, derenzo_contrast_3d = get_derenzo_contrast_function(x_grid, y_grid, x_peaks, y_peaks, radii, highest_order=20, use_all_profiles=False, apply_correction=True)

    it = 200
    z, img_4_18_all_true = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_true', it=it)
    z, img_4_18_all_energy = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_energy', it=it)
    # vis_3d(img_4_18_all_energy)

    # image = img_4_18_all_true
    image = img_4_18_all_energy


    profile = np.sum(image, axis=(0, 1))

    z_fit, profile_fit = z[:10], profile[:10]
    z_fit, profile_fit = z[10:30], profile[10:30]

    def fit_function(zz, a, b, sigma):
        return a * erf((zz - (-780.)) / (np.sqrt(2) * sigma)) + b

    p_opt, p_cov = curve_fit(fit_function, z_fit, profile_fit, p0=[1e6, 1e6, 1])

    print(p_opt)



    fig, ax = plt.subplots()
    ax.plot(z, profile)
    ax.plot(z_fit, profile_fit)
    ax.plot(z_fit, fit_function(z_fit, *p_opt))
    plt.show()

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))



    wave_numbers, contrast_values, contrast_errors = derenzo_contrast_2d(np.mean(image, axis=-1))
    # wave_numbers, contrast_values, contrast_errors = derenzo_contrast_3d(images[ii])
    ax.errorbar(wave_numbers, contrast_values, yerr=contrast_errors, fmt='.', capsize=3, color='tab:blue', alpha=0.25)

    fitted_function, p_opt, p_err = fit_psf_frequency_domain_1d(wave_numbers, contrast_values, contrast_errors, include_alpha=False, include_scaling=False)
    # print_value_and_error(fwhm_1d(*p_opt), error_propagation(fwhm_1d, p_opt, p_err))
    print(p_opt)
    print(p_err)

    wave_number_samples = np.linspace(0, 4, 1000)
    ax.plot(wave_number_samples, fitted_function(wave_number_samples), color='tab:blue', linestyle='-')

    ax.set_xlim(0, 4)

    plt.show()

    return 0


if __name__ == "__main__":
    main()
