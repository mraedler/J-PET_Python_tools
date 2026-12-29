"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt

# Auxiliary functions
from Brain_insert_paper.load_root_hist import load_thnd


def main():
    # bin_edges, bin_centers, d = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/2026-07-31_09-19-31/TBTB_d_min.root')
    # bin_edges, bin_centers, d = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/2026-07-31_09-19-31/TBTB_d_min2.root')
    # bin_edges, bin_centers, d = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/2026-07-31_09-19-31/TBTB_d_min3.root')
    # bin_edges, bin_centers, d = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/2026-07-31_09-19-31/TBTB_d_min4.root')
    bin_edges, bin_centers, d = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_phantom/2026-08-31_14-44-31/TBTB_d_min4.root')

    print(np.sum(d[bin_centers > 0]) / np.sum(d) * 100)
    print(np.sum(d[bin_centers > 10]) / np.sum(d) * 100)
    # print(np.sum(d[bin_centers > 10]) / np.sum(d) * 100)

    fig, ax = plt.subplots()
    ax.stairs(d, edges=bin_edges)
    # ax.set_yscale('log')
    y_lim = ax.get_ylim()
    # ax.plot([0.1, 0.1], y_lim)
    # ax.plot([10, 10], y_lim)
    ax.set_ylim(y_lim)
    plt.show()



    return 0


if __name__ == "__main__":
    main()
