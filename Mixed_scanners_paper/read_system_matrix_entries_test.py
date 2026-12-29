"""

"""
# Python libraries
import sys
import numpy as np
from tqdm import trange
from scipy.constants import speed_of_light
import matplotlib.pyplot as plt

# Auxiliary functions
from read_system_matrix_entries import load_system_matrix_entries, get_event_separator_indices, load_castor_data_file, add_lor_to_volume
from Resolution_estimation_paper.geometry_tools import uniform_spacing
from CASToR.vis import vis_3d


def main():
    d_nu = speed_of_light / 2 * 1e-12 / 1e-3

    # Load the system matrix data
    # Diagonal
    # event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/SYS_MAT/Test_GE/2026-09-17_19-49-23/ALL_test/sys_mat_th_0.bin')
    # event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/SYS_MAT/Test_GE/2026-09-18_00-42-10/ALL_test/sys_mat_th_0.bin')
    # ict1 = np.array([99.34532577030527, 100.0, -37.19445461482637])
    # ict2 = np.array([-99.34532577030528, -100.0, 37.19445461482638])

    # Aligned
    # event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/SYS_MAT/Test_GE/2026-09-17_23-51-32/ALL_test/sys_mat_th_0.bin')
    # event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/SYS_MAT/Test_GE/2026-09-17_23-51-32/ALL_test/sys_mat_th_0.bin')
    # ict1 = np.array([100.0, -0.5706522127856379, -4.058000564575195])
    # ict2 = np.array([-100.0, 0.570652212785638, -4.058000564575195])

    # ?
    # event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/SYS_MAT/Test_GE/2026-09-18_11-54-50/ALL_test/sys_mat_th_0.bin')
    event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/SYS_MAT/Test_GE/2026-09-18_11-55-51/ALL_test/sys_mat_th_0.bin')
    ict1 = np.array([99.34532577030527, 100.0, -4.058000564575195])
    ict2 = np.array([-99.34532577030528, -100.0, -4.058000564575195])

    idx_event_separator, event_id_unique = get_event_separator_indices(event_id)
    # print(np.where(event_id_unique == 2000))
    # sys.exit()

    length = np.linalg.norm(ict2 - ict1)

    # Load the input data file of CASToR
    _, data = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Test_GE/2026-09-17_19-49-23', 'ALL_test.cdh')
    # c1, c2 = data['c1'], data['c2']
    c1, c2, tof = data['c1'], data['c2'], data['tof']
    tof = tof[event_id_unique]

    #
    x_edges, y_edges, z_edges = uniform_spacing(401) * 0.5, uniform_spacing(401) * 0.5, uniform_spacing(81) * 1.0
    x, y, z = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5, uniform_spacing(80) * 1.0
    x_mesh, y_mesh, z_mesh = np.meshgrid(x, y, z, indexing='ij')

    #
    u = (ict2 - ict1) / length
    points = np.stack([x_mesh, y_mesh, z_mesh], axis=-1)
    s = np.sum((points - ict1) * u, axis=-1)

    mu = length / 2
    nu = tof * 1e-12 * speed_of_light * 1e3 / 2
    sigma = 530e-12 / (2 * np.sqrt(2 * np.log(2))) * speed_of_light * 1e3 / 2

    gaussian = np.exp(-0.5 * ((s - mu) / sigma) ** 2) / np.sqrt(2 * np.pi * sigma ** 2)

    # aaa = np.zeros(s.shape)
    # for ii in trange(nu.size):
    #     aaa += np.exp(-0.5 * ((s - length / 2 + nu[ii]) / sigma) ** 2) / np.sqrt(2 * np.pi * sigma ** 2)

    image_volume = np.zeros(x.size * y.size * z.size)
    # add_lor_to_volume([1642], idx_event_separator, voxel_id, weight, image_volume)
    add_lor_to_volume(np.arange(idx_event_separator.size - 1), idx_event_separator, voxel_id, weight, image_volume)
    image_volume = np.reshape(image_volume, (x.size, y.size, z.size), order='F')

    # arr = image_volume / 100 * d_nu
    # arr = image_volume / 100

    arr = image_volume / 4000
    # arr = image_volume / 4000 * gaussian
    # arr = image_volume * aaa / 4000 * d_nu

    vis_3d(arr)

    bins = np.linspace(0, length, 100)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    idx = np.digitize(s, bins)
    sums = np.array([arr[idx == i].sum() for i in range(1, len(bins))])

    fig, ax = plt.subplots()
    ax.stairs(sums, bins)
    # ax.stairs(np.exp(-0.5 * ((bin_centers - length/2) / sigma) ** 2), bins)
    # ax.set_ylim(0, 0.01)
    plt.show()

    print(np.sum(image_volume * d_nu))

    return 0


if __name__ == "__main__":
    main()
