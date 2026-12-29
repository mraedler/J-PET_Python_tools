"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    fs = np.arange(0.1, 2.1, 0.1)

    fwd_proj_all = np.load('./Forward_projections/EGE/all_100.npy') / 236881
    # fwd_proj_all = np.load('./Forward_projections/EGE_non_negative/all_100.npy') / 236881
    # fwd_proj_all = np.load('./Forward_projections/EGE_non_negative/all_1000.npy') / 236881

    fwd_proj_scan = np.load('./Forward_projections/EGE/none_10_100.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/EGE_non_negative/none_10_100.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/EGE_non_negative/none_10_1000.npy') / 200

    # fwd_proj_scan[fwd_proj_scan < 1e-16] = 0

    colormap = plt.cm.viridis
    bin_edges = np.logspace(-50, 2, 100)
    fig, ax = plt.subplots()
    for ii in range(fwd_proj_scan.shape[0]):
        h, _ = np.histogram(fwd_proj_scan[ii, :], bins=bin_edges)
        ax.stairs(h, edges=bin_edges, color=colormap(ii / (fwd_proj_scan.shape[0] - 1)))
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.show()

    # Remove lines with discontinuity
    nb = fwd_proj_scan.shape[1]
    xxo = np.any(np.isnan(fwd_proj_scan), axis=0)
    fwd_proj_scan = fwd_proj_scan[:, ~xxo]
    na = fwd_proj_scan.shape[1]
    print(nb - na)

    # Remove lines that contain zeros
    xxw = np.sum(fwd_proj_scan == 0, axis=0)
    fwd_proj_scan = fwd_proj_scan[:, xxw == 0]
    na2 = fwd_proj_scan.shape[1]
    print(na - na2)

    f = .338499
    all_term = -np.nansum(f * fwd_proj_all, axis=1)
    print(fwd_proj_all[0, :])

    log_term = np.nansum(np.log(fwd_proj_scan), axis=1)

    fig, ax = plt.subplots()
    # ax.plot(its, all_term)
    ax.plot(fs, all_term - all_term[-1]*0)
    # ax.plot(its, log_term)
    ax.plot(fs, log_term - log_term[-1])
    # ax.plot(fs, abc - abc[-1])
    # ax.plot(its, log_term + all_term)
    ax.plot(fs, log_term - log_term[-1] + all_term - all_term[-1])
    # ax.set_xscale('log')
    # ax.set_yscale('log')
    plt.show()
    return 0


if __name__ == "__main__":
    main()