"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt

# Auxiliary function
from CASToR.read_interfile import read_interfile
from CASToR.vis import vis_3d


def main():
    its = np.concatenate([np.arange(1, 10, 1), np.arange(10, 100, 10), np.arange(100, 1100, 100)])

    # img = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo/2026-07-31_09-19-31/ALL_none_10/img_it100.hdr')
    # img = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo/2026-07-31_09-19-31/ALL_none_10/img_sensitivity.hdr')
    # img = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo/2026-07-31_09-19-31/ALL_none_10/img_1000_sensitivity.hdr')
    # print(np.sum(img <= 0))
    # vis_3d(img)

    # forward_projection_all = np.load('./Forward_projections/forward_projection_all.npy')
    # forward_projection_none_10 = np.load('./Forward_projections/forward_projection_none_10.npy')

    # fwd_proj_all = np.load('./Forward_projections/Derenzo_2026-07-31_09-19-31_ALL_none_10/all.npy') / 236881
    fwd_proj_all = np.load('./Forward_projections/Derenzo_2026-07-31_09-19-31_ALL_none_10/all_100.npy') / 236881

    # fwd_proj_none_10 = np.load('./Forward_projections/Derenzo_2026-07-31_09-19-31_ALL_none_10/none_10.npy') / 200
    fwd_proj_none_10 = np.load('./Forward_projections/Derenzo_2026-07-31_09-19-31_ALL_none_10/none_10_100.npy') / 200

    # fig, ax = plt.subplots()
    # # ax.plot(its, np.sum(forward_projection_all, axis=1))
    # # ax.plot(its, np.nansum(fwd_proj_all, axis=1), '--')
    # ax.plot(its, np.sum(forward_projection_none_10, axis=1))
    # ax.plot(its, np.nansum(fwd_proj_none_10, axis=1), '--')
    # ax.set_xscale('log')
    # plt.show()

    fwd_proj_all_100 = fwd_proj_all[its == 100, :]

    #
    print(np.sum(np.isnan(fwd_proj_none_10), axis=1))
    fwd_proj_none_10[fwd_proj_none_10 < 1e-7] = np.nan
    print(np.sum(np.isnan(fwd_proj_none_10), axis=1))

    # bin_edges = np.logspace(-10, 2, 100)
    # fig, ax = plt.subplots()
    # # for ii in range(1):
    # for ii in range(fwd_proj_none_10.shape[0]):
    #     h, _ = np.histogram(fwd_proj_none_10[ii, :], bins=bin_edges)
    #     ax.stairs(h, edges=bin_edges)
    # ax.set_xscale('log')
    # ax.set_yscale('log')
    # plt.show()


    # # chosen_event_ids = np.random.choice(fwd_proj.shape[1], size=10, replace=False)
    # chosen_event_ids = np.array([1337418, 9241963, 6280564, 6463723, 3128746, 8076901, 1046514, 6206641, 9532400, 3058590])
    #
    # fig, ax = plt.subplots()
    # ax.plot(its, fwd_proj_all[:, chosen_event_ids] / 10)
    # # ax.plot(its, fwd_proj[:, fwd_proj[-1, :] < 1e-6])
    # ax.set_xscale('log')
    # plt.show()

    # f = 10
    # f = 1
    # f = .5
    f = .338499
    # f = 0.01

    print(np.nanmin(fwd_proj_none_10))

    all_term = -np.sum(f * fwd_proj_all, axis=1)
    # log_term = np.nansum(np.log(f * fwd_proj_none_10), axis=1)
    # log_term = np.nansum(np.log(f * fwd_proj_none_10 / 10), axis=1)
    log_term = np.nansum(np.log(f * fwd_proj_none_10 / 100), axis=1)

    fig, ax = plt.subplots()
    # ax.plot(its, all_term)
    ax.plot(its, all_term - all_term[-1])
    # ax.plot(its, log_term)
    ax.plot(its, log_term - log_term[-1])
    # ax.plot(its, log_term + all_term)
    ax.plot(its, log_term - log_term[-1] + all_term - all_term[-1])
    ax.set_xscale('log')
    # ax.set_yscale('log')
    plt.show()

    return 0


if __name__ == "__main__":
    main()
