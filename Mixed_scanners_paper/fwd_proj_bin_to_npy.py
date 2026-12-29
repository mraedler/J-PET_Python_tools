"""
Translate the forward projection binary files to npy files
"""
# Python libraries
import sys
from os import makedirs
from os.path import basename
from glob import glob
from tqdm import tqdm, trange
import numpy as np


def main():
    # # Image directory
    # img_dir = '/data/local1/raedler/J-PET/CASToR_RECONS/FWD_PROJS/Derenzo/2026-07-31_09-19-31/ALL_none_10'
    #
    # # Projection
    # # proj_names = '/all/forward_projection_thread_*.bin'
    # # proj_names = '/all_100/forward_projection_thread_*.bin'
    # # proj_names = '/none_10/forward_projection_thread_*.bin'
    # proj_names = '/none_10_100/forward_projection_thread_*.bin'
    #
    # event_id_type = '<u8'
    # fwd_proj_type = '<f4'
    # # fwd_proj_type = '<f8'

    """
    BGT
    """
    # # Image directory
    # img_dir = '/data/local1/raedler/J-PET/CASToR_RECONS/FWD_PROJS/BGT_images'
    #
    # # proj_names = '/all/fwd_proj_th_*.bin'
    # # proj_names = '/all_100/fwd_proj_th_*.bin'
    # # proj_names = '/none_10/fwd_proj_th_*.bin'
    # # proj_names = '/none_10_100/fwd_proj_th_*.bin'
    # #
    # # proj_names = '/dmin_10/fwd_proj_th_*.bin'
    # # proj_names = '/dmin_10_100/fwd_proj_th_*.bin'
    # #
    # # proj_names = '/dlut_10/fwd_proj_th_*.bin'
    # # proj_names = '/dlut_10_100/fwd_proj_th_*.bin'
    # proj_names = '/dlut_10_1000/fwd_proj_th_*.bin'
    #
    # event_id_type = '<u8'
    # fwd_proj_type = '<f8'

    """
    BBGT
    """
    # img_dir = '/data/local1/raedler/J-PET/CASToR_RECONS/FWD_PROJS/BBGT_images'
    #
    # # proj_names = '/all_100/fwd_proj_th_*.bin'
    # # proj_names = '/all_1000/fwd_proj_th_*.bin'
    # # proj_names = '/none_10_100/fwd_proj_th_*.bin'
    # proj_names = '/none_10_1000/fwd_proj_th_*.bin'
    #
    # event_id_type = '<u8'
    # fwd_proj_type = '<f8'

    """
    EGE_non_negative
    """
    img_dir = '/data/local1/raedler/J-PET/CASToR_RECONS/FWD_PROJS/EGE'
    # img_dir = '/data/local1/raedler/J-PET/CASToR_RECONS/FWD_PROJS/EGE_non_negative'

    proj_names = '/all_100/fwd_proj_th_*.bin'
    # proj_names = '/none_10_100/fwd_proj_th_*.bin'

    event_id_type = '<u8'
    fwd_proj_type = '<f8'

    accumulate_forward_projections(img_dir, proj_names, event_id_type, fwd_proj_type)

    return 0


def accumulate_forward_projections(img_dir, proj_names, event_id_type, fwd_proj_type):

    fwd_proj_file_dirs = glob(img_dir + '/*')
    # fwd_proj_file_dirs = natsorted(glob(img_dir + '/*'))
    # [print(fwd_proj_file_dir) for fwd_proj_file_dir in fwd_proj_file_dirs]

    differentiator, event_id, fwd_proj = [], [], []
    event_id_max = 0

    for fwd_proj_file_dir in tqdm(fwd_proj_file_dirs):
        # differentiator.append(int(basename(fwd_proj_file_dir)[6:]))
        differentiator.append(float(basename(fwd_proj_file_dir)))
        fwd_proj_files = glob(fwd_proj_file_dir + proj_names)
        # [print(fwd_proj_file) for fwd_proj_file in fwd_proj_files]

        event_id_it, fwd_proj_it = [], []

        for fwd_proj_file in fwd_proj_files:
            fwd_proj_thread = read_forward_projection(fwd_proj_file, event_id_type, fwd_proj_type)
            event_id_it.append(fwd_proj_thread['eventID'])
            fwd_proj_it.append(fwd_proj_thread['forwardProjection'])

        event_id_it = np.concatenate(event_id_it)
        if np.max(event_id_it) > event_id_max:
            event_id_max = np.max(event_id_it)

        event_id.append(event_id_it)
        fwd_proj.append(np.concatenate(fwd_proj_it))

    fwd_proj_acc = np.full((len(differentiator), event_id_max + 1), np.nan)

    idx_sort = np.argsort(differentiator)

    for ii in trange(len(differentiator)):
        idx = idx_sort[ii]
        fwd_proj_acc[ii, event_id[idx]] = fwd_proj[idx]

    output_dir = './Forward_projections/' + img_dir.split('FWD_PROJS/')[-1].replace('/', '_')
    makedirs(output_dir, exist_ok=True)
    output_name = '/' + proj_names.split('/')[-2] + '.npy'

    np.save(output_dir + output_name, fwd_proj_acc)

    return 0


def read_forward_projection(binary_file_path, event_id_type, fwd_proj_type):
    d_type = np.dtype([('eventID', event_id_type), ('forwardProjection', fwd_proj_type)])

    # d_type = np.dtype({
    #     'names': ['eventID', 'forwardProjection'],
    #     'formats': ['<u8', '<f4'],
    #     'offsets': [0, 8],
    #     'itemsize': 16
    # })

    return np.fromfile(binary_file_path, dtype=d_type)


if __name__ == "__main__":
    main()
