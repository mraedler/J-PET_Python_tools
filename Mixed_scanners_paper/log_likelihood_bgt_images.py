"""

"""
# Python libraries
import sys
from os.path import basename
from glob import glob
from natsort import natsorted
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt


def main():
    # accumulate_forward_projections()
    # sys.exit()
    fs = np.arange(0.1, 2.1, 0.1)

    # fwd_proj_all = np.load('./Forward_projections/BGT_images/all.npy') / 236881
    # fwd_proj_all = np.load('./Forward_projections/BGT_images/all_100.npy') / 236881

    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/none_10.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/none_10_100.npy') / 200

    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/dmin_10.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/dmin_10_100.npy') / 200

    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/dlut_10.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/dlut_10_100.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/BGT_images/dlut_10_1000.npy') / 200

    fwd_proj_all = np.load('./Forward_projections/BBGT_images/all_100.npy') / 236881
    # fwd_proj_all = np.load('./Forward_projections/BBGT_images/all_1000.npy') / 236881

    fwd_proj_scan = np.load('./Forward_projections/BBGT_images/none_10_100.npy') / 200
    # fwd_proj_scan = np.load('./Forward_projections/BBGT_images/none_10_1000.npy') / 200



    # todo: analyze the noise from the GE reconstruction to do the none
    # todo: Find a better way to visualize the forward projection differences
    # todo: Play with the dlut cut parameter (currently 4)
    # todo: Look at the 1000 results

    # print(np.sum(np.isnan(fwd_proj_none_10), axis=1))
    # fwd_proj_none_10[fwd_proj_none_10 < 1e-20] = np.nan
    # print(np.sum(np.isnan(fwd_proj_none_10), axis=1))

    colormap = plt.cm.viridis
    bin_edges = np.logspace(-300, 2, 100)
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

    s = np.sum(np.diff(fwd_proj_scan, axis=0) > 0, axis=0)
    print(np.bincount(s))
    # print(fwd_proj_none_10.shape)
    # print(s.shape)
    # print(np.max(s))
    # sys.exit()

    # chosen_event_ids = np.random.choice(fwd_proj_none_10.shape[1], size=10, replace=False)
    # chosen_event_ids = np.random.choice(np.arange(fwd_proj_scan.shape[1])[xxw==10], size=10, replace=False)
    chosen_event_ids = np.random.choice(np.arange(fwd_proj_scan.shape[1])[s==18], size=10, replace=False)
    # chosen_event_ids = np.array([1337418, 9241963, 6280564, 6463723, 3128746, 8076901, 1046514, 6206641, 9532400, 3058590])

    fig, ax = plt.subplots()
    ax.plot(fs, fwd_proj_scan[:, chosen_event_ids] / 10)
    # ax.plot(its, fwd_proj[:, fwd_proj[-1, :] < 1e-6])
    # ax.set_xscale('log')
    # ax.set_yscale('log')
    plt.show()

    f = 1.
    # f = 0.046296718195848424
    # f = 0.04476887649510135

    all_term = -np.nansum(f * fwd_proj_all, axis=1)

    # gg = f * fwd_proj_none_10 / 10

    # gg[gg == 0] = 1

    # aa, bb = np.where(gg == 0)
    # idx = bb[aa >= 9]
    # print(gg.shape)
    # # sys.exit()
    # gg[:, idx] = 1

    # todo: filter the noise
    # todo: deconvolve

    # print(np.min(gg))
    # abc = np.log(gg)

    # abc = np.zeros(20)
    # # print(fwd_proj_none_10.shape)
    # # sys.exit()
    #
    # colormap = plt.cm.viridis
    # # bin_edges = np.logspace(-7, 1, 100)
    # bin_edges = np.linspace(-1000, 10, 10000)
    # bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    # idxxx = np.argmin(np.abs(bin_centers - (-9)))
    # fig, ax = plt.subplots()
    # for ii in range(fwd_proj_scan.shape[0]):
    #     h, _ = np.histogram(np.log(fwd_proj_scan[ii, :]), bins=bin_edges)
    #     # h = np.cumsum(h)
    #     # h = np.flip(np.cumsum(np.flip(h)))
    #     h = np.cumsum((h * bin_centers)[::-1])[::-1]
    #     # abc[ii] = h[idxxx]
    #     abc[ii] = h[0]
    #     ax.stairs(h, edges=bin_edges, color=colormap(ii / (fwd_proj_scan.shape[0] - 1)))
    # # ax.set_xscale('log')
    # # ax.set_yscale('log')
    # plt.show()

    # print(np.min(abc))

    print(np.nanmin(fwd_proj_scan))

    log_term = np.nansum(np.log(fwd_proj_scan), axis=1)
    # log_term = np.sum(np.log(gg), axis=1)

    # print(fwd_proj_none_10 > 0)
    # sys.exit()

    fig, ax = plt.subplots()
    # ax.plot(its, all_term)
    ax.plot(fs, all_term - all_term[-1])
    # ax.plot(its, log_term)
    ax.plot(fs, log_term - log_term[-1])
    # ax.plot(fs, abc - abc[-1])
    # ax.plot(its, log_term + all_term)
    ax.plot(fs, log_term - log_term[-1] + all_term - all_term[-1])
    # ax.set_xscale('log')
    # ax.set_yscale('log')
    plt.show()



    return 0


def accumulate_forward_projections():

    # fwd_proj_file_dirs = glob('/home/martin/J-PET/CASToR_RECONS/FWD_PROJS/BGT_images/*')
    fwd_proj_file_dirs = glob('/home/martin/J-PET/CASToR_RECONS/FWD_PROJS/BBGT_images/*')
    # [print(fwd_proj_file_dir) for fwd_proj_file_dir in fwd_proj_file_dirs]

    fs, event_id, fwd_proj = [], [], []
    event_id_max = 0

    for fwd_proj_file_dir in tqdm(fwd_proj_file_dirs):
        fs.append(float(basename(fwd_proj_file_dir)))
        # fwd_proj_files = glob(fwd_proj_file_dir + '/all/fwd_proj_th_*.bin')
        # fwd_proj_files = glob(fwd_proj_file_dir + '/all_100/fwd_proj_th_*.bin')
        # fwd_proj_files = glob(fwd_proj_file_dir + '/none_10/fwd_proj_th_*.bin')
        fwd_proj_files = glob(fwd_proj_file_dir + '/none_10_100/fwd_proj_th_*.bin')
        # fwd_proj_files = glob(fwd_proj_file_dir + '/none_10_1000/fwd_proj_th_*.bin')
        # fwd_proj_files = glob(fwd_proj_file_dir + '/dlut_10/fwd_proj_th_*.bin')
        # fwd_proj_files = glob(fwd_proj_file_dir + '/dlut_10_100/fwd_proj_th_*.bin')
        # fwd_proj_files = glob(fwd_proj_file_dir + '/dlut_10_1000/fwd_proj_th_*.bin')
        # [print(fwd_proj_file) for fwd_proj_file in fwd_proj_files]
        # sys.exit()

        event_id_fs, fwd_proj_fs = [], []

        for fwd_proj_file in fwd_proj_files:
            fwd_proj_thread = read_forward_projection(fwd_proj_file)
            event_id_fs.append(fwd_proj_thread['eventID'])
            fwd_proj_fs.append(fwd_proj_thread['forwardProjection'])

        event_id_fs = np.concatenate(event_id_fs)
        if np.max(event_id_fs) > event_id_max:
            event_id_max = np.max(event_id_fs)

        event_id.append(event_id_fs)
        fwd_proj.append(np.concatenate(fwd_proj_fs))

    fwd_proj_acc = np.full((len(fs), event_id_max + 1), np.nan)

    idx_sort = np.argsort(fs)

    for ii in range(len(fs)):
        idx = idx_sort[ii]
        fwd_proj_acc[ii, event_id[idx]] = fwd_proj[idx]

    # np.save('./Forward_projection/fwd_proj_bgt_all.npy', fwd_proj_acc)
    # np.save('./Forward_projection/fwd_proj_bgt_all_100.npy', fwd_proj_acc)
    # np.save('./Forward_projection/fwd_proj_bgt_none_10.npy', fwd_proj_acc)
    np.save('./Forward_projection/fwd_proj_bbgt_none_10_1000.npy', fwd_proj_acc)
    # np.save('./Forward_projection/fwd_proj_bgt_dlut_10.npy', fwd_proj_acc)
    # np.save('./Forward_projection/fwd_proj_bgt_dlut_10_100.npy', fwd_proj_acc)
    # np.save('./Forward_projection/fwd_proj_bgt_dlut_10_1000.npy', fwd_proj_acc)

    return 0


def read_forward_projection(binary_file_path):

    # d_type = np.dtype([('eventID', np.uint64), ('forwardProjection', np.float32)])
    # d_type = np.dtype([('eventID', '<u8'), ('forwardProjection', '<f4')])
    d_type = np.dtype([('eventID', '<u8'), ('forwardProjection', '<f8')])

    # d_type = np.dtype({
    #     'names': ['eventID', 'forwardProjection'],
    #     'formats': ['<u8', '<f4'],
    #     'offsets': [0, 8],
    #     'itemsize': 16
    # })

    return np.fromfile(binary_file_path, dtype=d_type)


if __name__ == "__main__":
    main()
