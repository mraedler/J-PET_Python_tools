"""

"""
# Python libraries
import sys
import numpy as np
from tqdm import tqdm, trange
from glob import glob
from natsort import natsorted

# Auxiliary functions
from read_system_matrix_entries import load_system_matrix_entries, get_event_separator_indices
from CASToR.read_interfile import read_interfile
from CASToR.vis import vis_3d


def main():
    # home_dir = '/home/martin'
    home_dir = '/data/local1/raedler'
    img_dirs = natsorted(glob(home_dir + '/J-PET/CASToR_RECONS/RECONS/Derenzo/2026-07-31_09-19-31/ALL_none_10/img_it*.hdr'))

    sys_mat_entries_dirs = natsorted(glob(home_dir + '/J-PET/CASToR_RECONS/GE_ALL/system_matrix_thread_*.bin'))
    # sys_mat_entries_dirs = natsorted(glob(home_dir + '/J-PET/CASToR_RECONS/GE_10/system_matrix_thread_*.bin'))

    res = np.zeros((len(img_dirs), len(sys_mat_entries_dirs)))

    # for ii in range(len(img_dirs)):
    #     img = read_interfile(img_dirs[ii])
    #     # vis_3d(img)
    #     img = img.flatten(order='F')
    #
    #     for jj in range(len(sys_mat_entries_dirs)):
    #         # Load the system matrix data
    #         event_id, voxel_id, weight = load_system_matrix_entries(sys_mat_entries_dirs[jj])
    #         idx_event_separator, event_id_unique = get_event_separator_indices(event_id)

    for jj in range(len(sys_mat_entries_dirs)):
        # Load the system matrix data
        event_id, voxel_id, weight = load_system_matrix_entries(sys_mat_entries_dirs[jj])
        idx_event_separator, event_id_unique = get_event_separator_indices(event_id)

        for ii in range(len(img_dirs)):
            img = read_interfile(img_dirs[ii])
            # vis_3d(img)
            img = img.flatten(order='F')

            for kk in trange(idx_event_separator.size - 1):
                res[ii, jj] += np.sum(img[voxel_id[idx_event_separator[kk]:idx_event_separator[kk + 1]]] * weight[idx_event_separator[kk]:idx_event_separator[kk + 1]])
                # res[ii, jj] += np.sum(np.log(img[voxel_id[idx_event_separator[kk]:idx_event_separator[kk + 1]]] * weight[idx_event_separator[kk]:idx_event_separator[kk + 1]]))

    #
    np.save('./Forward_projection/forward_projection.npy', res)
    # np.save('./Forward_projection/forward_projection_log.npy', res)




    return 0


if __name__ == "__main__":
    main()
