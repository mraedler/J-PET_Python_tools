"""

"""
# Python libraries
import sys
import numpy as np
from tqdm import trange, tqdm
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import pathpatch_2d_to_3d

# Auxiliary functions
from generate_castor_data_file_subset import load_castor_data_file, show_time_statistics
from Resolution_estimation_paper.geometry_tools import uniform_spacing
from CASToR.vis import vis_3d
from CASToR.analyze_coincidences import read_lut_binary


def main():
    # Load the system matrix data
    event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/GE_10/system_matrix_thread_0.bin')
    # event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/GE_ALL/system_matrix_thread_0.bin')
    idx_event_separator, event_id_unique = get_event_separator_indices(event_id)

    # Load the input data file of CASToR
    _, data = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_none_10.cdh')
    # _, data = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Sensitivity_GE/2026-09-13_15-44-49', 'ALL_all.cdh')
    c1, c2 = data['c1'], data['c2']

    # Load the lookup table
    lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut')

    #
    x_edges, y_edges, z_edges = uniform_spacing(401) * 0.5, uniform_spacing(401) * 0.5, uniform_spacing(81) * 1.0
    x, y, z = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5, uniform_spacing(80) * 1.0

    image_volume = np.zeros(x.size * y.size * z.size)
    add_lor_to_volume([0], idx_event_separator, voxel_id, weight, image_volume)
    # add_lor_to_volume(np.arange(idx_event_separator.size - 1), idx_event_separator, voxel_id, weight, image_volume)
    image_volume = np.reshape(image_volume, (x.size, y.size, z.size), order='F')
    vis_3d(image_volume)

    # plot_lines = np.arange(10)
    plot_lines = np.random.choice(idx_event_separator.size - 1, size=10, replace=False)
    plot_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    rgb_colors = [to_rgb(c) for c in plot_colors]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=-40, azim=-70, roll=75)
    # for ii in range(plot_lines.size):
    for ii in range(1):
        x_scatter, y_scatter, z_scatter, colors, x_line, y_line, z_line = (
            make_lor_3d_plottable(plot_lines[ii], idx_event_separator, voxel_id, weight, x, y, z,
                                  event_id_unique, lut, c1, c2, rgb_colors[ii]))
        ax.scatter(x_scatter, y_scatter, z_scatter, c=colors, edgecolors='none')
        ax.plot(x_line, y_line, z_line, marker='.', linestyle='--', color=rgb_colors[ii])

    r1 = Rectangle((x_edges[0], y_edges[0]), x_edges[-1] - x_edges[0], y_edges[-1] - y_edges[0], facecolor='none', edgecolor='k')
    r2 = Rectangle((x_edges[0], y_edges[0]), x_edges[-1] - x_edges[0], y_edges[-1] - y_edges[0], facecolor='none', edgecolor='k')
    ax.add_patch(r1)
    ax.add_patch(r2)
    pathpatch_2d_to_3d(r1, z=z_edges[0])
    pathpatch_2d_to_3d(r2, z=z_edges[-1])
    ax.plot([x_edges[0], x_edges[0]], [y_edges[0], y_edges[0]], [z_edges[0], z_edges[-1]], color='k')
    ax.plot([x_edges[-1], x_edges[-1]], [y_edges[0], y_edges[0]], [z_edges[0], z_edges[-1]], color='k')
    ax.plot([x_edges[0], x_edges[0]], [y_edges[-1], y_edges[-1]], [z_edges[0], z_edges[-1]], color='k')
    ax.plot([x_edges[-1], x_edges[-1]], [y_edges[-1], y_edges[-1]], [z_edges[0], z_edges[-1]], color='k')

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

    plt.show()

    # show_time_statistics(data['t'])

    return 0


def load_system_matrix_entries(file_name):
    dtype = np.dtype([('event_id', '<u8'), ('voxel_id', '<u4'), ('weight', '<f4')])
    data = np.fromfile(file_name, dtype=dtype)
    # print(data.size)

    event_id = data['event_id']
    voxel_id = data['voxel_id']
    weight = data['weight']

    return event_id, voxel_id, weight


def get_event_separator_indices(event_id):
    idx_event_separator, = np.where(np.diff(event_id) != 0)
    idx_event_separator += 1
    idx_event_separator = np.insert(idx_event_separator, 0, 0)
    if idx_event_separator[-1] != event_id.size:
        idx_event_separator = np.append(idx_event_separator, event_id.size)

    event_id_unique = event_id[idx_event_separator[:-1]]

    for ii in trange(idx_event_separator.size - 1):
        event_id_subset = np.unique(event_id[idx_event_separator[ii]:idx_event_separator[ii + 1]])
        if event_id_subset.size > 1:
            sys.exit('Error: event ID index separation is non unique.')
        if event_id_subset[0] != event_id_unique[ii]:
            sys.exit('Error: event_id_unique incorrectly assigned.')

    return idx_event_separator, event_id_unique


def make_lor_3d_plottable(line_index, idx_event_separator, voxel_id, weight, x, y, z, event_id_unique, lut, c1, c2, rgb_color):
    #
    idx_x, idx_y, idx_z = np.unravel_index(voxel_id[idx_event_separator[line_index]:idx_event_separator[line_index + 1]],
                                           (x.size, y.size, z.size), order='F')
    x_scatter, y_scatter, z_scatter = x[idx_x], y[idx_y], z[idx_z]

    # volume = np.zeros((x.size, y.size, z.size))
    # volume[idx_x, idx_y, idx_z] = weight[idx_event_separator[line_index]:idx_event_separator[line_index + 1]]
    # vis_3d(volume)

    alpha = weight[idx_event_separator[line_index]:idx_event_separator[line_index + 1]]
    print(np.sum(alpha))
    alpha /= np.max(alpha)

    n_line = idx_event_separator[line_index + 1] - idx_event_separator[line_index]

    colors = np.hstack((np.ones((n_line, 1)) * rgb_color[0],
                        np.ones((n_line, 1)) * rgb_color[1],
                        np.ones((n_line, 1)) * rgb_color[2],
                        np.reshape(alpha, (n_line, 1))))

    event_id_line = event_id_unique[line_index]
    pos_1, pos_2 = lut[c1[event_id_line]], lut[c2[event_id_line]]

    x_line, y_line, z_line = [pos_1['Posx'], pos_2['Posx']], [pos_1['Posy'], pos_2['Posy']], [pos_1['Posz'], pos_2['Posz']]

    return x_scatter, y_scatter, z_scatter, colors, x_line, y_line, z_line


def add_lor_to_volume(indices, idx_event_separator, voxel_id, weight, image_volume):
    for ii in tqdm(np.array(indices)):
        w = weight[idx_event_separator[ii]:idx_event_separator[ii + 1]]
        # print(np.sum(w == 0) / w.size * 100)
        image_volume[voxel_id[idx_event_separator[ii]:idx_event_separator[ii + 1]]] += w
    return 0


def add_box_to_plot(ax, x_min, x_max, y_min, y_max, z_min, z_max):
    # Bottom and top rectangles
    for z in (z_min, z_max):
        ax.plot([x_min, x_max, x_max, x_min, x_min],
                [y_min, y_min, y_max, y_max, y_min],
                [z] * 5, color='k')

    # Four vertical edges
    for x in (x_min, x_max):
        for y in (y_min, y_max):
            ax.plot([x, x], [y, y], [z_min, z_max], color='k',)

    return 0


if __name__ == "__main__":
    main()
