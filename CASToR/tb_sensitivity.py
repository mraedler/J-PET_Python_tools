import sys
import numpy as np
import matplotlib.pyplot as plt

from uproot import open as open_root
from vis import vis_3d


def main():
    path = "/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/TB-J-PET_Sensitivity_map/merged_hist.root"

    root_file = open_root(path)
    arr, x, y, z = root_file['TH3'].to_numpy()

    x_mid = int(x.size / 2)
    y_mid = int(y.size / 2)

    # print(np.sum(arr) / arr.size)

    vis_3d(arr)

    fig, ax = plt.subplots()
    # ax.stairs(np.sum(arr, axis=(0, 1)), edges=z)
    ax.stairs(arr[x_mid, y_mid, :], edges=z)
    plt.show()

    # bin_edges = np.arange(100) - 1 / 2
    bin_edges = np.arange(1000) - 1 / 2
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    h, _ = np.histogram(arr, bins=bin_edges)

    # bin_edges *= 14 / 8
    # bin_centers *= 14 / 8

    # Poisson relative uncertainty (sigma / mu)
    poisson_relative_uncertainty = np.full(bin_centers.shape, np.nan)
    poisson_relative_uncertainty[bin_centers > 0] = 100 / np.sqrt(bin_centers[bin_centers > 0])

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    ax.stairs(h[1:], bin_edges[1:])
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    ax.tick_params(axis='y', colors='tab:blue')
    ax.spines['left'].set_color('tab:blue')

    ax_twin = ax.twinx()
    ax_twin.plot(bin_centers, poisson_relative_uncertainty, color='tab:orange')
    ax_twin.set_ylim(0, 100)
    ax_twin.tick_params(axis='y', colors='tab:orange')
    ax_twin.spines['right'].set_color('tab:orange')
    plt.show()

    return 0


if __name__ == '__main__':
    main()
