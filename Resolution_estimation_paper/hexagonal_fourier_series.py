"""

"""
# Python libraries
import sys
import numpy as np
from scipy.special import j1
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def main():
    r = 1
    d = 4 * r
    delta_kx = 2 * np.pi / d
    delta_ky = 2 * np.pi / (np.sqrt(3) * d)

    k_edges = np.linspace(-6.9, 6.9, 201)
    # k_edges = np.linspace(-5, 5, 201)
    k_centers = (k_edges[1:] + k_edges[:-1]) / 2

    kx_mesh, ky_mesh = np.meshgrid(k_centers, k_centers, indexing='ij')
    kr_mesh = np.sqrt(kx_mesh ** 2 + ky_mesh ** 2)

    f = j1(r * kr_mesh) / (r * kr_mesh)

    n = np.arange(-15, 16)
    m = np.arange(-15, 16)

    n_mesh, m_mesh = np.meshgrid(n, m, indexing='ij')
    one_norm = np.abs(n_mesh) + np.abs(m_mesh)
    c = one_norm % 2 == 0

    fig, ax = plt.subplots()
    ax.imshow(f.T, origin='lower', cmap='RdGy', clim=(-0.5, 0.5), extent=[k_edges[0], k_edges[-1], k_edges[0], k_edges[-1]])
    ax.scatter(n_mesh[c] * delta_kx, m_mesh[c] * delta_ky, s=20, marker='o', color='none', edgecolor='tab:blue')
    ax.scatter(n_mesh[~c] * delta_kx, m_mesh[~c] * delta_ky, s=20, marker='o', color='none', edgecolor='tab:blue', alpha=0.2)
    ax.scatter(n_mesh[c] * delta_kx, m_mesh[c] * delta_ky, s=100, marker='o', color='none', edgecolor='tab:orange')
    ax.scatter(n_mesh[~c] * delta_kx, m_mesh[~c] * delta_ky, s=100, marker='x', color='tab:orange', alpha=0.2)
    # ax.scatter(n_mesh[c] * delta_kx, m_mesh[c] * delta_ky)
    ax.set_xlim(k_edges[0], k_edges[-1])
    ax.set_ylim(k_edges[0], k_edges[-1])
    ax.set_xticks([])
    ax.set_yticks([])

    # ax.add_patch(Circle((0, 0), radius=5, facecolor='none', edgecolor='red', linewidth=2))

    plt.show()

    return 0


if __name__ == "__main__":
    main()
