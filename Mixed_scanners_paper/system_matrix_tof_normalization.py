"""

"""
import sys

# Python libraries
import numpy as np

# Auxiliary functions
from read_system_matrix_entries import load_system_matrix_entries, get_event_separator_indices, add_lor_to_volume
from generate_castor_data_file_subset import load_castor_data_file
from CASToR.analyze_coincidences import read_lut_binary
from CASToR.vis import vis_3d
from Resolution_estimation_paper.geometry_tools import uniform_spacing


def main():
    x_edges, y_edges, z_edges = uniform_spacing(401) * 0.5, uniform_spacing(401) * 0.5, uniform_spacing(81) * 1.0
    x, y, z = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5, uniform_spacing(80) * 1.0

    idx = 42
    # Load the lookup table
    lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut')

    event_id_all, voxel_id_all, weight_all = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/GE_ALL/system_matrix_thread_0.bin')
    idx_event_separator_all, event_id_unique_all = get_event_separator_indices(event_id_all)
    aa = np.load('aa.npy')

    image_volume = np.zeros(x.size * y.size * z.size)
    add_lor_to_volume([aa[idx]], idx_event_separator_all, voxel_id_all, weight_all, image_volume)
    image_volume = np.reshape(image_volume, (x.size, y.size, z.size), order='F')
    vis_3d(image_volume)


    event_id_all = event_id_all[idx_event_separator_all[aa[idx]]:idx_event_separator_all[aa[idx] + 1]]
    voxel_id_all = voxel_id_all[idx_event_separator_all[aa[idx]]:idx_event_separator_all[aa[idx] + 1]]
    weight_all = weight_all[idx_event_separator_all[aa[idx]]:idx_event_separator_all[aa[idx] + 1]]
    event_id_unique_all = event_id_unique_all[[aa[idx]]]
    # del event_id_all, voxel_id_all, weight_all, idx_event_separator_all

    print(np.sum(weight_all))

    # Load the input data file of CASToR
    _, data_all = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Sensitivity_GE/2026-09-13_15-44-49','ALL_all.cdh')
    kkk = data_all['t'][event_id_unique_all]

    event_id_derenzo, voxel_id_derenzo, weight_derenzo = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/GE_10/system_matrix_thread_0.bin')
    idx_event_separator_derenzo, event_id_unique_derenzo = get_event_separator_indices(event_id_derenzo)
    bb = np.load('bb.npy')

    image_volume = np.zeros(x.size * y.size * z.size)
    add_lor_to_volume([bb[idx]], idx_event_separator_derenzo, voxel_id_derenzo, weight_derenzo, image_volume)
    image_volume = np.reshape(image_volume, (x.size, y.size, z.size), order='F')
    vis_3d(image_volume)

    event_id_derenzo = event_id_derenzo[idx_event_separator_derenzo[bb[idx]]:idx_event_separator_derenzo[bb[idx] + 1]]
    voxel_id_derenzo = voxel_id_derenzo[idx_event_separator_derenzo[bb[idx]]:idx_event_separator_derenzo[bb[idx] + 1]]
    weight_derenzo = weight_derenzo[idx_event_separator_derenzo[bb[idx]]:idx_event_separator_derenzo[bb[idx] + 1]]
    event_id_unique_derenzo = event_id_unique_derenzo[[bb[idx]]]
    # del event_id_derenzo, voxel_id_derenzo, weight_derenzo, idx_event_separator_derenzo

    print(np.sum(weight_derenzo))

    sys.exit()

    # print(np.max(event_id_unique))

    # Load the input data file of CASToR
    _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_none_10.cdh')
    # print(data_derenzo.shape)
    data_derenzo_idx = data_derenzo['c1'] + data_derenzo['c2'] * lut.size
    lll = data_derenzo_idx[event_id_unique_derenzo]

    aa, = np.where(kkk == 181720442)
    bb, = np.where(lll == 181720442)
    print(aa)
    print(bb)
    # sys.exit()

    overlap = np.intersect1d(kkk, lll)

    aa, idx = np.where(kkk[:, None] == overlap[None, :])
    np.save('aa.npy', aa[np.argsort(idx)])
    bb, idx = np.where(lll[:, None] == overlap[None, :])
    np.save('bb.npy', bb[np.argsort(idx)])

    return 0


if __name__ == "__main__":
    main()
