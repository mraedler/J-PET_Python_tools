"""

"""
# Python libraries
import sys
import numpy as np
from scipy.special import j1
import matplotlib.pyplot as plt


def main():

    # n = np.arange(0, 100)
    n = np.array([0, 1, 2, 3])
    # n = np.linspace(0, 100, 10000)
    m = np.arange(-2000, 2000 + 1)

    norm = 2 / (np.pi * n) * np.sin(np.pi * n / 2)

    n_mesh, m_mesh = np.meshgrid(n, m, indexing='ij')

    # radii = np.array([100])
    # radii = np.linspace(1, 4, 100)
    # radii = np.linspace(.1, 100, 100)
    radii = np.geomspace(.01, 100, 100)
    # radii = np.linspace(.1, 20, 100)
    # radii = np.array([3.75, 3., 2.25, 1.875, 1.5, 1.2])
    sigma = 1.5

    colors = plt.cm.viridis(np.linspace(0, 1, radii.size))

    fig, ax = plt.subplots()

    # for radius in radii:
    for ii in range(radii.size):
        k_n = 2 * np.pi * n / (4 * radii[ii])
        k_nm = np.pi / (radii[ii] * np.sqrt(3)) * np.sqrt(n_mesh ** 2 + n_mesh * m_mesh + m_mesh ** 2)

        f_tilde = np.pi / (4 * np.sqrt(3)) * j1(k_nm * radii[ii]) / (k_nm * radii[ii])
        f_tilde[k_nm == 0] = np.pi / (4 * np.sqrt(3)) / 2
        mtf = np.exp(-sigma ** 2 * k_nm ** 2 / 2)

        # ax.imshow(f_tilde * mtf)
        # plt.show()

        aa = np.sum(f_tilde * mtf, axis=1)

        cc = 2 * aa[1::2] / (2 * aa[0]) / norm[1::2]
        # cc = 2 * aa[1::2] / (2 * aa[0])

        ax.plot(k_n[1::2], cc, 'x', color=colors[ii])
        # ax.plot(k_n[1::2], norm[1::2], '-')
        # ax.plot(k_n[1::1], 2 * aa[1::1] / (2 * aa[0]), 'x')

    kk = np.linspace(0, 10, 100)

    ax.plot(kk, np.exp(-sigma ** 2 * kk ** 2 / 2))
    # ax.plot(kk, np.exp(-(sigma * np.sqrt(3) / 2) ** 2 * kk ** 2 / 2))
    ax.set_xlim(0, 4)
    ax.set_ylim(-0.1, 1.1)
    # ax.set_yscale('log')
    plt.show()


    return 0


if __name__ == "__main__":
    main()
