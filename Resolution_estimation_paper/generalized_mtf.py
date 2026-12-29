"""

"""
# Python libraries
import sys
import numpy as np
from scipy.special import factorial
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import Normalize


def main():

    sigma = 1

    n_alpha = 21
    alpha_max = 3
    cmap = plt.get_cmap('viridis', n_alpha)
    alpha_edges = alpha_max * (np.arange(n_alpha + 1) - 1 / 2) / (n_alpha - 1)

    k = np.linspace(0, 10, 100)
    k_bar_squared = k ** 2 * sigma ** 2 / 2
    # alpha = np.linspace(0, 5, 21)
    alpha = (alpha_edges[1:] + alpha_edges[:-1]) / 2
    # print(alpha)
    n = np.arange(10)

    k_bar_squared_mesh, alpha_mesh, n_mesh = np.meshgrid(k_bar_squared, alpha, n, indexing='ij')
    # mtf_sum = np.exp(-k_bar_squared_mesh) * np.minimum(np.maximum(alpha_mesh +1 - n_mesh, 0), 1) * k_bar_squared_mesh ** n_mesh / factorial(n_mesh)
    factor = np.minimum(np.maximum(alpha_mesh - n_mesh, 0), 1) / factorial(n_mesh)
    mtf_sum = np.exp(-k_bar_squared_mesh) * factor * k_bar_squared_mesh ** n_mesh
    mtf = np.sum(mtf_sum, axis=-1)

    factor2 = factor[0, :, :3]


    x = np.linspace(-5, 5, 1001)
    x_bar = x / (np.sqrt(2) * sigma)


    psi_0 = 1 / np.sqrt(2 * np.pi * sigma ** 2) * np.exp(- x_bar ** 2)
    psi_2 = psi_0 * (- x_bar ** 2 + 1 / 2)
    psi_4 = psi_0 * (x_bar ** 4 - 3 * x_bar ** 2 + 3 / 4)

    psi = np.vstack([psi_0, psi_2, psi_4]).T

    print(psi.shape)

    print(factor2.shape)

    """"""

    plt.rcParams.update({'font.size': 16})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8, 3.5))
    for ii in range(n_alpha):

        m = np.floor(alpha[ii]).astype(int)
        n_sum = np.arange(m)[np.newaxis, :]
        sum_0 = np.sum(k_bar_squared[:, np.newaxis] ** (n_sum) / factorial(n_sum), axis=1)
        sum_0 += (alpha[ii] - m) * k_bar_squared ** m / factorial(m)
        mtf2 = np.exp(-k_bar_squared) * sum_0

        psf = np.sum(psi * factor2[ii, :], axis=1)
        print(np.trapezoid(psf, x=x))
        ax0.plot(x, psf, color=cmap(ii))

        # ax.plot(k, mtf[:, ii], color=cmap(ii))
        ax1.plot(k, mtf2, color=cmap(ii))

    ax0.set_xlim(-5, 5)
    ax0.set_xticks([-4, -2, 0, 2, 4])
    ax0.set_title(r'(a) $\mathrm{PSF}_\mathrm{HG}(x)$')

    ax0.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

    ax0.set_xlabel(r'$x$ [mm]')

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=alpha_max))
    cax = make_axes_locatable(ax1).append_axes('right', size='5%', pad=0.05)
    fig.colorbar(sm, cax=cax, ticks=alpha[::4], boundaries=alpha_edges, label=r'$\alpha$')

    ax1.set_xlim(0, 5)
    ax1.set_title(r'(b) $\mathrm{MTF}_\mathrm{HG}(k)$')
    ax1.set_xlabel(r'$k$ [mm$^{-1}$]')

    plt.show()


    # print(ff)








    return 0


if __name__ == "__main__":
    main()
