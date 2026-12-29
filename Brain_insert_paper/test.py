"""

"""
import sys
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import k0
import matplotlib.pyplot as plt


def main():
    ell = 400  # [mm]
    delta_theta = np.deg2rad(0.5)
    n_samples = 100000
    thetas = np.zeros(n_samples)

    fwhm_to_std = 2 * np.sqrt(2 * np.log(2))

    x_ones = np.zeros(n_samples)
    y_ones = np.zeros(n_samples)

    for ii in range(n_samples):
        # random emission point in square
        # x_0 = np.random.uniform(-3, 3)
        # y_0 = np.random.uniform(-3, 3)
        x_0 = 0.
        y_0 = 0.

        dtheta = np.random.normal(0, delta_theta / fwhm_to_std)
        phi = 2 * np.pi * np.random.rand()

        x_1 = 2 * x_0 + ell * dtheta * np.cos(phi)
        y_1 = 2 * y_0 + ell * dtheta * np.sin(phi)

        # x_1 = np.random.normal(loc=2 * x_0, scale=ell * delta_theta/fwhm_to_std)
        # y_1 = np.random.normal(loc=2 * y_0, scale=ell * delta_theta/fwhm_to_std)

        x_ones[ii] = x_1
        y_ones[ii] = y_1

        v_0 = np.array([x_0, y_0, ell])
        v_1 = np.array([x_1 - x_0, y_1 - y_0, ell])

        v_0 /= np.linalg.norm(v_0)
        v_1 /= np.linalg.norm(v_1)

        thetas[ii] = np.arccos(np.dot(v_0, v_1))

    x_edges = np.linspace(-5, 5, 21)
    y_edges = np.linspace(-5, 5, 21)

    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    print(x_centers)

    h, _, _ = np.histogram2d(x_ones, y_ones, bins=(x_edges, y_edges), density=True)
    h_x = np.trapezoid(h, x=x_centers, axis=1)
    h_y = np.trapezoid(h, x=y_centers, axis=0)

    # p_opt_x, p_cov_x = curve_fit(gaussian, x_centers, h_x, p0=(0., 1.))
    # p_opt_y, p_cov_y = curve_fit(gaussian, y_centers, h_y, p0=(0., 1.))

    p_opt_x, p_cov_x = curve_fit(gaussian_bessel, x_centers, h_x, p0=1.)
    p_opt_y, p_cov_y = curve_fit(gaussian_bessel, y_centers, h_y, p0=1.)

    print(p_opt_x)
    print(p_opt_y)

    fig, (ax0, ax1) = plt.subplots(1, 2)
    ax0.imshow(h, extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]])

    # ax1.stairs(h_x, edges=x_edges, color='tab:blue')
    # ax1.stairs(h_y, edges=y_edges, color='tab:orange')
    ax1.plot(x_centers, h_x, color='tab:blue')
    # ax1.plot(x_centers, gaussian(x_centers, *p_opt_x), linestyle='--', color='tab:blue')
    ax1.plot(x_centers, gaussian_bessel(x_centers, *p_opt_x), linestyle='--', color='tab:blue')
    ax1.plot(y_centers, h_y, color='tab:orange')
    # ax1.plot(y_centers, gaussian(y_centers, *p_opt_y), linestyle='--', color='tab:orange')
    ax1.plot(y_centers, gaussian_bessel(y_centers, *p_opt_y), linestyle='--', color='tab:orange')
    plt.show()

    sys.exit()

    thetas = thetas / (2 * np.pi) * 360

    bin_edges = np.linspace(-1, 3, 101)
    h, _ = np.histogram(thetas, bins=bin_edges)

    fig, ax = plt.subplots()
    ax.stairs(h, edges=bin_edges)
    plt.show()

    return 0


def gaussian(x, mu, sigma):
    return 1 / np.sqrt(2 * np.pi * sigma ** 2) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


def gaussian_bessel(x, s):
    return 1 / np.sqrt(2 * np.pi ** 3 * s ** 2) * np.exp(-x ** 2 / (4 * s ** 2)) * k0(x ** 2 / (4 * s ** 2))/s


if __name__ == '__main__':
    main()
