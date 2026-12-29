"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    #
    # x_edges = np.linspace(-3, 3, 1001)
    x_edges = np.linspace(-2, 2, 1001)
    x = (x_edges[:-1] + x_edges[1:]) / 2

    y_edges = x_edges.copy()
    y = x.copy()

    x_mesh, y_mesh = np.meshgrid(x, y, indexing='ij')

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(4, 6))
    im0 = ax0.imshow(non_radial_symmetric_psf(x_mesh, y_mesh, 1, 2), extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]))
    ax0.set_xticklabels([])
    ax0.set_ylabel(r'$y$ [mm]')
    ax0.set_title(r'$\gamma=1, n=2$')

    im1 = ax1.imshow(non_radial_symmetric_psf(x_mesh, y_mesh, 1, 4), extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]))
    ax1.set_xlabel(r'$x$ [mm]')
    ax1.set_ylabel(r'$y$ [mm]')
    ax1.set_title(r'$\gamma=1, n=4$')

    # im0.set_clim(im1.get_clim())

    plt.show()

    return 0


def non_radial_symmetric_psf(x_mesh, y_mesh, gamma, n):
    f = 1 / (4 * gamma ** 2) * np.sin(np.pi / n) / (np.pi / n) * 1 / (1 + np.abs(x_mesh / gamma) ** n + np.abs(y_mesh / gamma) ** n) ** (1 + 1 / n)
    print(np.trapezoid(np.trapezoid(f, x=y_mesh[0, :], axis=-1), x=x_mesh[:, 0], axis=0))
    return f


if __name__ == "__main__":
    main()
