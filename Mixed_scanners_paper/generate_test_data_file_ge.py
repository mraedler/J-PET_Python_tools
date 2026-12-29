"""

"""
# Python libraries
import sys
import numpy as np
from scipy.constants import speed_of_light
import matplotlib.pyplot as plt

# Auxiliary functions
from CASToR.analyze_coincidences import read_lut_binary
from Resolution_estimation_paper.geometry_tools import uniform_spacing
from read_system_matrix_entries import add_box_to_plot
from Legacy.CASToR.root_to_cdf import castor_data_header_file
from generate_sensitivity_data_file_ge import check_image_volume_intersection


def main():
    # Load the lookup table
    lut_path = '/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut'
    lut = read_lut_binary(lut_path)

    # Coordinate system
    x_edges, y_edges, z_edges = uniform_spacing(401) * 0.5, uniform_spacing(401) * 0.5, uniform_spacing(81) * 1.0
    x, y, z = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5, uniform_spacing(80) * 1.0
    bounds = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1], z_edges[0], z_edges[-1])

    ell_max = np.sqrt((x_edges[-1] - x_edges[0]) ** 2 + (y_edges[-1] - y_edges[0]) ** 2 + (z_edges[-1] - z_edges[0]) ** 2)
    # print(ell_max)

    tof_ps_max = ell_max / 2 * 2 / (speed_of_light * 1e3) / 1e-12
    tof_ps = np.arange(-2000, 2001, 1)
    # print(tof_ps[1] - tof_ps[0])
    t_ms = np.arange(tof_ps.size, dtype=np.uint32)

    # ii = 2412
    # jj = 12668
    # ii = np.argmin((lut['Posx'] - 368.) ** 2 + lut['Posy'] ** 2 + lut['Posz'] ** 2)
    # jj = np.argmin((lut['Posx'] + 368.) ** 2 + lut['Posy'] ** 2 + lut['Posz'] ** 2)
    ii = np.argmin((lut['Posx'] - 368. / np.sqrt(2)) ** 2 + (lut['Posy'] - 368. / np.sqrt(2)) ** 2 + lut['Posz'] ** 2)
    jj = np.argmin((lut['Posx'] + 368. / np.sqrt(2)) ** 2 + (lut['Posy'] + 368. / np.sqrt(2)) ** 2 + lut['Posz'] ** 2)

    box_ii_center = np.array([lut[ii]['Posx'], lut[ii]['Posy'], lut[ii]['Posz']])
    box_jj_center = np.array([lut[jj]['Posx'], lut[jj]['Posy'], lut[jj]['Posz']])

    intersects, itc1, itc2 = check_image_volume_intersection(box_ii_center, box_jj_center, bounds)
    print(itc1)
    print(itc2)
    ell = np.sqrt((itc1[0] - itc2[0]) ** 2 + (itc1[1] - itc2[1]) ** 2 + (itc1[2] - itc2[2]) ** 2)
    print(ell)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=-40, azim=-70, roll=75)

    add_box_to_plot(ax, x_edges[0], x_edges[-1], y_edges[0], y_edges[-1], z_edges[0], z_edges[-1])

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    ax.set_xlim(-400, 400)
    ax.set_xticks([-400, -200, 0, 200, 400])
    ax.set_ylim(-400, 400)
    ax.set_yticks([-400, -200, 0, 200, 400])
    ax.set_zlim(-100, 100)
    ax.set_zticks([-100, 0, 100])
    ax.set_aspect('equal')

    box_ii_center = np.array([lut[ii]['Posx'], lut[ii]['Posy'], lut[ii]['Posz']])
    box_jj_center = np.array([lut[jj]['Posx'], lut[jj]['Posy'], lut[jj]['Posz']])

    ax.plot([box_ii_center[0], box_jj_center[0]], [box_ii_center[1], box_jj_center[1]], [box_ii_center[2], box_jj_center[2]])

    plt.show()

    cdf_file = np.empty(tof_ps.size, dtype=np.dtype([('t_ms', np.uint32), ('c1', np.uint32), ('c2', np.uint32)]))
    # cdf_file = np.empty(tof_ps.size, dtype=np.dtype([('t_ms', np.uint32), ('tof_ps', np.float32), ('c1', np.uint32), ('c2', np.uint32)]))
    cdf_file['t_ms'] = t_ms
    # cdf_file['tof_ps'] = tof_ps
    cdf_file['c1'] = np.ones(tof_ps.size, dtype=np.uint32) * ii
    cdf_file['c2'] = np.ones(tof_ps.size, dtype=np.uint32) * jj

    # Save as binary file
    cdf_file_path = 'ALL_test.cdf'
    binary_file = open(cdf_file_path, 'wb')
    binary_file.write(cdf_file.tobytes())
    binary_file.close()

    # Write the header file
    t_i = np.floor(np.min(t_ms) / 1000).astype(int)
    t_f = np.ceil(np.max(t_ms) / 1000).astype(int)
    tof_range = np.ceil((np.max(tof_ps) - np.min(tof_ps))).astype(int)
    castor_data_header_file(lut_path, cdf_file_path, tof_ps.size, t_i, t_f, False, 530, tof_range)

    return 0


if __name__ == "__main__":
    main()
