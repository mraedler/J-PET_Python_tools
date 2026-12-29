"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, minimize, root
from scipy.optimize.elementwise import find_root
from tqdm import trange

from Derenzo_phantom.psf_mtf_library import psf_hermite_gaussian_1d, psf_hermite_gaussian_2d, fwhm_hermite_gaussian_definition, fwhm_hermite_gaussian_percentile, fwhm_hermite_gaussian_frequency
from Derenzo_phantom.psf_mtf_library import psf_plateau_polynomial_1d, psf_plateau_polynomial_2d, fwhm_plateau_polynomial_definition, fwhm_plateau_polynomial_percentile, fwhm_plateau_polynomial_frequency


def hermite_gaussian():
    sigma = 1
    k_one_half = 1
    fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma
    # fwhm = 4 * np.log(2) / k_one_half

    x = np.linspace(-5, 5, 1000)

    def superposition(xi, delta_xi, alpha, dimension):
        if dimension == 1:
            return psf_hermite_gaussian_1d(xi * fwhm - delta_xi * fwhm / 2, sigma, alpha) + psf_hermite_gaussian_1d(xi * fwhm + delta_xi * fwhm / 2, sigma, alpha)
        if dimension == 2:
            return psf_hermite_gaussian_2d(xi * fwhm - delta_xi * fwhm / 2, 0., sigma, alpha) + psf_hermite_gaussian_2d(xi * fwhm + delta_xi * fwhm / 2, 0., sigma, alpha)
        # return psf_plateau_polynomial_1d(xi * fwhm - delta_xi * fwhm / 2, k_one_half, alpha) + psf_plateau_polynomial_1d(xi * fwhm + delta_xi * fwhm / 2, k_one_half, alpha)

    def get_p2v(delta_xi, alpha, dimension):
        superposition_valley = superposition(0, delta_xi, alpha, dimension)
        xi_peak = minimize(lambda x: -superposition(x, delta_xi, alpha, dimension), x0=delta_xi, tol=1e-15, options={'xtol': 1e-10}).x[0]
        superposition_peak = superposition(xi_peak, delta_xi, alpha, dimension)
        return superposition_valley / superposition_peak

    p2v_target = get_p2v(1, 0, 1)
    # p2v_target = 0.9271979593539922
    # print(p2v_target)
    # sys.exit()
    alpha_values = np.linspace(0, 1, 100)
    delta_xi_values_1 = np.zeros(alpha_values.shape)
    delta_xi_values_2 = np.zeros(alpha_values.shape)

    delta_xi_step = 0.2
    for ii in trange(alpha_values.size):
        delta_xi_start = 0.
        while get_p2v(delta_xi_start, alpha_values[ii], 1) > 0.95:
            delta_xi_start += delta_xi_step
        delta_xi_values_1[ii] = root(lambda x: get_p2v(x, alpha_values[ii], 1) - p2v_target, x0=np.array([delta_xi_start]), tol=1e-15).x[0]

        delta_xi_start = 0.
        while get_p2v(delta_xi_start, alpha_values[ii], 2) > 0.95:
            delta_xi_start += delta_xi_step
        delta_xi_values_2[ii] = root(lambda x: get_p2v(x, alpha_values[ii], 2) - p2v_target, x0=np.array([delta_xi_start]), tol=1e-15).x[0]

    # fig, ax = plt.subplots()
    # # ax.plot(x, superposition(x, delta_xi_values[-1], alpha_values[-1]))
    # ax.plot(x, superposition(x, 0, 0.5))
    # ax.plot(x, superposition(x, 1.0, 0.5))
    # ax.plot(x, superposition(x, 1.5, 0.5))
    # ax.plot(x, superposition(x, 1.75, 0.5))
    # # ax.plot(x, superposition(x, fwhm_hermite_gaussian_percentile(sigma, alpha_values[-1], dim) / fwhm, alpha_values[-1]))
    # plt.show()


    fig, ax = plt.subplots()
    ax.plot(alpha_values, delta_xi_values_1, color='tab:blue')
    ax.plot(alpha_values, fwhm_hermite_gaussian_definition(sigma, alpha_values, 1) / fwhm, color='tab:orange')
    ax.plot(alpha_values, fwhm_hermite_gaussian_percentile(sigma, alpha_values, 1) / fwhm, color='tab:red')
    ax.plot(alpha_values, fwhm_hermite_gaussian_frequency(sigma, alpha_values) / fwhm, color='tab:green')

    ax.plot(alpha_values, delta_xi_values_2, linestyle='--', color='tab:blue')
    ax.plot(alpha_values, fwhm_hermite_gaussian_definition(sigma, alpha_values, 2) / fwhm, linestyle='--', color='tab:orange')
    ax.plot(alpha_values, fwhm_hermite_gaussian_percentile(sigma, alpha_values, 2) / fwhm, linestyle='--', color='tab:red')
    ax.plot(alpha_values, fwhm_hermite_gaussian_frequency(sigma, alpha_values) / fwhm, linestyle='--', color='tab:green')
    plt.show()

    return 0


def plateau_polynomial():
    k_one_half = 1
    fwhm = 4 * np.log(2) / k_one_half

    def superposition(xi, delta_xi, alpha, dimension):
        if dimension == 1:
            return psf_plateau_polynomial_1d(xi * fwhm - delta_xi * fwhm / 2, k_one_half, alpha) + psf_plateau_polynomial_1d(xi * fwhm + delta_xi * fwhm / 2, k_one_half, alpha)
        if dimension == 2:
            return psf_plateau_polynomial_2d(xi * fwhm - delta_xi * fwhm / 2, 0., k_one_half, alpha) + psf_plateau_polynomial_2d(xi * fwhm + delta_xi * fwhm / 2, 0., k_one_half, alpha)
            # return psf_plateau_polynomial_1d(xi * fwhm - delta_xi * fwhm / 2, k_one_half, alpha) + psf_plateau_polynomial_1d(xi * fwhm + delta_xi * fwhm / 2, k_one_half, alpha)

    x = np.linspace(-5, 5, 1000)

    alpha_values = np.linspace(0, 1, 100)

    delta_xi_values = np.linspace(1, 2, 100)

    fff = np.zeros((x.size, alpha_values.size))

    for ii in trange(alpha_values.size):
        # fff[:, ii] = superposition(x, 1.0101010101010102, alpha_values[ii], 2)
        fff[:, ii] = superposition(x, delta_xi_values[ii], 0.25, 2)


    fig, ax = plt.subplots()
    ax.imshow(fff, clim=(0, .2))
    ax.set_aspect('auto')
    plt.show()

    fig, ax = plt.subplots()
    # ax.plot(x, superposition(x, delta_xi_values[-1], alpha_values[-1]))
    ax.plot(x, superposition(x, 0, 0.23232323232323235, 2))
    ax.plot(x, superposition(x, 1.0, 0.23232323232323235, 2))
    ax.plot(x, superposition(x, 1.5, 0.23232323232323235, 2))
    ax.plot(x, superposition(x, 1.75, 0.23232323232323235, 2))
    # ax.plot(x, superposition(x, fwhm_hermite_gaussian_percentile(sigma, alpha_values[-1], dim) / fwhm, alpha_values[-1]))
    plt.show()

    def get_v2p(delta_xi, alpha, dimension):
        superposition_valley = superposition(0, delta_xi, alpha, dimension)
        xi_samples = np.linspace(0, 2, 100)
        superposition_samples = superposition(xi_samples, delta_xi, alpha, dimension)

        # xi_peak = minimize(lambda x: -superposition(x, delta_xi, alpha, dimension), x0=delta_xi, tol=1e-15).x[0]
        xi_peak = minimize(lambda x: -superposition(x, delta_xi, alpha, dimension), x0=xi_samples[np.argmax(superposition_samples)], tol=1e-15).x[0]
        superposition_peak = superposition(xi_peak, delta_xi, alpha, dimension)

        if dimension == 2:
            fig, ax = plt.subplots()
            ax.plot(xi_samples, superposition_samples)
            ax.plot(xi_peak, superposition_peak, '*')
            plt.show()

        return superposition_valley / superposition_peak

    # print(get_v2p(0.1, 0.23232323232323235, 1))
    # sys.exit()

    # p2v_target = get_v2p(1, 0, 1)
    p2v_target = 0.9271979593539922
    # print(p2v_target)
    # sys.exit()
    alpha_values = np.linspace(0, 1, 100)
    delta_xi_values_1 = np.zeros(alpha_values.shape)
    delta_xi_values_2 = np.zeros(alpha_values.shape)

    delta_xi_step = 0.05
    for ii in trange(alpha_values.size):
        delta_xi_start = 0.2
        while get_v2p(delta_xi_start, alpha_values[ii], 1) > 0.95:
            delta_xi_start += delta_xi_step

        delta_xi_values_1[ii] = root(lambda x: get_v2p(x, alpha_values[ii], 1) - p2v_target, x0=np.array([delta_xi_start]), tol=1e-15).x[0]
        print(get_v2p(delta_xi_values_1[ii], alpha_values[ii], 1) - p2v_target)

        # delta_xi_start = 0.2
        # while get_v2p(delta_xi_start, alpha_values[ii], 2) > 0.95:
        #     delta_xi_start += delta_xi_step

        delta_xi_values = np.linspace(1., 2., 100)
        print(delta_xi_values[1])
        bb = np.zeros(delta_xi_values.shape)
        for jj in trange(1, delta_xi_values.size):
            bb[jj] = get_v2p(delta_xi_values[jj], alpha_values[ii], 2)

        fig, ax = plt.subplots()
        ax.plot(delta_xi_values, bb - p2v_target)
        y_lim = ax.get_ylim()
        ax.plot([delta_xi_start, delta_xi_start], y_lim)
        ax.set_ylim(y_lim)
        plt.show()

        delta_xi_values_2[ii] = root(lambda x: get_v2p(x, alpha_values[ii], 2) - p2v_target, x0=np.array([delta_xi_start]), tol=1e-15).x[0]
        # delta_xi_values_2[ii] = minimize(lambda x: (get_v2p(x, alpha_values[ii], 2) - p2v_target) ** 2, method='BFGS', x0=np.array([delta_xi_start]), tol=1e-5).x[0]
        print(get_v2p(delta_xi_values_2[ii], alpha_values[ii], 2) - p2v_target)




    fig, ax = plt.subplots()
    ax.plot(alpha_values, delta_xi_values_1, color='tab:blue')
    ax.plot(alpha_values, fwhm_plateau_polynomial_definition(k_one_half, alpha_values, 1) / fwhm, color='tab:orange')
    ax.plot(alpha_values, fwhm_plateau_polynomial_percentile(k_one_half, alpha_values, 1) / fwhm, color='tab:red')
    ax.plot(alpha_values, fwhm_plateau_polynomial_frequency(k_one_half, alpha_values) / fwhm, color='tab:green')

    ax.plot(alpha_values, delta_xi_values_2, linestyle='--', color='tab:blue')
    ax.plot(alpha_values, fwhm_plateau_polynomial_definition(k_one_half, alpha_values, 2) / fwhm, linestyle='--', color='tab:orange')
    ax.plot(alpha_values, fwhm_plateau_polynomial_percentile(k_one_half, alpha_values, 2) / fwhm, linestyle='--', color='tab:red')
    ax.plot(alpha_values, fwhm_plateau_polynomial_frequency(k_one_half, alpha_values) / fwhm, linestyle='--', color='tab:green')

    # ax.plot(alpha_values, 1.8 - 0.5 * alpha_values ** 2)

    plt.show()
    return 0


if __name__ == "__main__":
    # hermite_gaussian()
    plateau_polynomial()
