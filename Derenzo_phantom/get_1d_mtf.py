"""

"""
# Python libraries
import sys
import numpy as np
from scipy.special import j1
import matplotlib.pyplot as plt
from tqdm import tqdm

# Auxiliary functions
from psf_mtf_library import get_mtf
from psf_mtf_regression import fit_mtf, blur_ground_truth
from get_derenzo_contrast import fourier_series


def main():
    _, _, _, mtf_model = get_mtf('hermite-gaussian')
    # p = [.25, 0.7]
    p = [2.5, 0]

    m = np.arange(20)
    n = np.arange(-1000, 1000 + 1)
    m_mesh, n_mesh = np.meshgrid(m, n, indexing='ij')

    radii = np.linspace(0.01, 100, 550)
    # radii = np.array([3.75, 3., 2.25, 1.875, 1.5, 1.2])

    kk, aa = [], []

    fig, ax = plt.subplots()

    for r in tqdm(radii):
        k_m = 2 * np.pi / (4 * r) * m
        k_nm = np.pi / (r * np.sqrt(3)) * np.sqrt(n_mesh ** 2 + n_mesh * m_mesh + m_mesh ** 2)
        c_nm = np.pi / (8 * np.sqrt(3)) * bessel_1_over_x(r * k_nm)

        aaa = np.sum(c_nm * mtf_model(k_nm, *p), axis=1) / (np.sin(np.pi * m / 2) / (np.pi * m / 2))
        # aaa = np.sum(c_nm * mtf_model(k_nm, *p), axis=1)
        bbb = np.sum(c_nm, axis=1)
        print(bbb)

        # fig, ax = plt.subplots()
        # ax.plot(m, bbb)
        # ax.plot(m, (np.sin(np.pi * m / 2) / (np.pi * m / 2))/2)
        # plt.show()

        kk.append(k_m[1::2])
        aa.append(aaa[1::2])

        # ax.plot(k_m[1::2], aaa[1::2], 'x')
        # ax.plot(k_m, aaa, 'x')
        # ax.plot(k_m, bbb, 'x')

    kk = np.concatenate(kk)
    aa = 2 * np.concatenate(aa)

    fitted_function, p_opt, p_err = fit_mtf(kk, aa, np.zeros(aa.shape), model='hermite-gaussian')
    print(p_opt)

    wave_numbers = np.linspace(0, 10, 1000)


    ax.plot(kk, aa, 'x')
    ax.plot(wave_numbers, fitted_function(wave_numbers))
    ax.set_xlim(0, 4)
    ax.set_ylim(-.25, 1)
    plt.show()

    # mtf_model()
    return 0


def bessel_1_over_x(x):
    y = np.zeros(x.shape)
    y[x == 0] = 1
    y[x != 0] = 2 * j1(x[x != 0]) / x[x != 0]
    return y


def test_expansion():
    _, _, _, mtf_model = get_mtf('hermite-gaussian')
    p = [1.5, 0]

    # radii = np.array([3.75, 3., 2.25, 1.875, 1.5, 1.2])
    radii = np.array([0.5, 3.75, 3., 2.25, 1.875, 1.5, 1.2])
    n = np.arange(-100, 100 + 1)
    m = np.arange(-100, 100 + 1)
    n_mesh, m_mesh = np.meshgrid(n, m, indexing='ij')

    fig, ax = plt.subplots()

    for r in radii:

        delta_k = np.pi / (r * np.sqrt(3))

        k_nm = delta_k * np.sqrt(n_mesh ** 2 + n_mesh * m_mesh + m_mesh ** 2)
        k_max = 25

        # fig, ax = plt.subplots()
        # # ax.imshow(k_nm.T, origin='lower')
        # # ax.imshow((k_nm < k_max).T, origin='lower')
        # ax.imshow(mtf_model(k_nm, *p).T, origin='lower')
        # plt.show()

        n_mesh = n_mesh[k_nm < k_max][None, None, :]
        m_mesh = m_mesh[k_nm < k_max][None, None, :]
        k_nm = k_nm[k_nm < k_max][None, None, :]
        c_nm = np.pi / (8 * np.sqrt(3)) * bessel_1_over_x(r * k_nm)
        mtf = mtf_model(k_nm, *p)
        # print(n_mesh.size)
        # print(c_nm)
        # sys.exit()

        c = np.linspace(-4 * r, 4 * r, 101)
        c2 = (c[:-1] + c[1:]) / 2
        idx_0 = np.where(np.abs(c) < 1e-8)[0][0]
        idx_m2r = np.where(np.abs(c + 2 * r) < 1e-8)[0][0]
        idx_p2r = np.where(np.abs(c - 2 * r) < 1e-8)[0][0]
        x_mesh, y_mesh, z_mesh = np.meshgrid(c, c, np.nan, indexing='ij')

        # exponent = delta_k * ((n_mesh + m_mesh / 2) * x_mesh + np.sqrt(3) / 2 * m_mesh * y_mesh)
        exponent = delta_k * (np.sqrt(3) / 2 * n_mesh * x_mesh + (n_mesh / 2 + m_mesh) * y_mesh)

        aa = np.sum(c_nm * np.exp(-1j * exponent), axis=-1)
        ax.imshow(np.real(aa).T, origin='lower')
        plt.show()
        bb = np.sum(c_nm * mtf * np.exp(-1j * exponent), axis=-1)

        bbb = blur_ground_truth(c2, c2, aa, 'hermite-gaussian', p)

        sel = np.zeros(c.shape, dtype=bool)
        sel[idx_m2r:idx_p2r+1] = True

        k_enn, cosine_coefficients, _ = fourier_series(c[sel], np.real(bb[idx_0, sel]), 20)

        ax.plot(k_enn[1::2], cosine_coefficients[1::2], 'x')

    ax.set_xlim(0, 4)
    ax.set_ylim(-.25, 1)
    plt.show()

    fig, ax = plt.subplots()
    # ax.imshow(np.real(aa).T, origin='lower')
    # ax.imshow(np.real(bbb).T, origin='lower')
    ax.plot(c[sel], np.real(aa[idx_0, sel]))
    ax.plot(c[sel], np.real(bb[idx_0, sel]))
    ax.plot(c[sel], np.real(bbb[idx_0, sel]))
    plt.show()

    return 0


if __name__ == '__main__':
    # main()
    test_expansion()
