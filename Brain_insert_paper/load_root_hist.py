"""

"""
import numpy as np
from uproot import open as open_root


def load_root_th3(root_file_paths_list):
    # Get the coordinate grid
    root_file = open_root(root_file_paths_list[0])
    _, x_edges, y_edges, z_edges = root_file['TH3'].to_numpy()
    th3_accumulated = np.zeros((x_edges.size - 1, y_edges.size - 1, z_edges.size - 1))

    # Accumulate the data
    for ii in range(0, len(root_file_paths_list)):
        root_file = open_root(root_file_paths_list[ii])
        # print(root_file.keys())
        arr, _, _, _ = root_file['TH3'].to_numpy()
        th3_accumulated += arr
        root_file.close()

    return x_edges, y_edges, z_edges, th3_accumulated


def load_thnd(root_file_path):
    root_file = open_root(root_file_path)
    data = root_file['THnD'].tojson()

    #
    # print(data.keys())
    n_dim = data['fNdimensions']
    n_entries = data['fEntries']

    # Axes
    n_bins = np.array([data['fAxes']['arr'][d]['fNbins'] for d in range(n_dim)])
    x_min = np.array([data['fAxes']['arr'][d]['fXmin'] for d in range(n_dim)])
    x_max = np.array([data['fAxes']['arr'][d]['fXmax'] for d in range(n_dim)])

    bin_edges = [np.linspace(x_min[ii], x_max[ii], n_bins[ii] + 1) for ii in range(n_bins.size)]
    bin_centers = [(bin_edges[ii][:-1] + bin_edges[ii][1:]) / 2 for ii in range(n_bins.size)]

    # Array
    arr = np.array(data['fArray']['fData']).reshape(n_bins + 2)

    # Alternatively load with the stride
    # print(data['fArray']['_typename'])
    # arr = np.array(data["fArray"]['fData'])
    # index_strides = np.array(data['fArray']['fSizes'])
    # byte_strides = tuple(index_strides[1:])
    # arr = np.lib.stride_tricks.as_strided(arr, shape=n_bins + 2, strides=byte_strides)

    # Remove the extra dimensions that collect entries outside the histogram
    # print((arr[0] + arr[-1]) / np.sum(arr[1:-1]))
    arr = arr[(slice(1, -1),) * n_dim]
    # arr = arr.squeeze()

    # Remove the list if arr is 1D
    if len(arr.shape) == 1:
        bin_edges = bin_edges[0]
        bin_centers = bin_centers[0]

    return bin_edges, bin_centers, arr
