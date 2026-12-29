"""

"""
# Python libraries
import sys
from os.path import basename, dirname
import numpy as np
import matplotlib.pyplot as plt


def main():
    percentage = 1
    dir_name = '/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31'
    # header_file_lines, data = load_castor_data_file(dir_name, 'ALL_none.cdh')
    # header_file_lines, data = load_castor_data_file(dir_name, 'ALL_dmin.cdh')
    header_file_lines, data = load_castor_data_file(dir_name, 'ALL_dlut.cdh')

    t = data['t']
    # show_time_statistics(t)
    t_min = np.min(t)
    t_max = np.max(t)
    duration = t_max - t_min
    data_filtered = data[t < t_min + duration * percentage / 100]
    print(data_filtered.size / data.size)
    # show_time_statistics(data_filtered['t'])

    # save_castor_data_file(dir_name, header_file_lines, data_filtered, 'ALL_none_1')
    # save_castor_data_file(dir_name, header_file_lines, data_filtered, 'ALL_dmin_10')
    save_castor_data_file(dir_name, header_file_lines, data_filtered, 'ALL_dlut_1')



    return 0


def show_time_statistics(t):
    t_edges = np.linspace(np.min(t), np.max(t), 1000)
    h, _ = np.histogram(t, bins=t_edges)

    h_mu = t.size / (t_edges.size - 1)
    h_sigma = np.sqrt(h_mu)
    h_edges = np.linspace(h_mu - 5 * h_sigma, h_mu + 5 * h_sigma, 20)
    h_centers = (h_edges[:-1] + h_edges[1:]) / 2
    h_h, _ = np.histogram(h, bins=h_edges, density=True)

    fig, (ax0, ax1) = plt.subplots(1, 2)
    ax0.stairs(h, edges=t_edges)
    ax1.stairs(h_h, edges=h_edges)
    ax1.bar(h_centers, gaussian(h_centers, h_mu, h_sigma), width=np.diff(h_edges), facecolor='none',
            edgecolor='tab:orange')
    plt.show()
    return 0


def gaussian(x, mu, sigma):
    return 1 / np.sqrt(2 * np.pi * sigma ** 2) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


# def load_castor_data_file(file_name):
#     dtype = np.dtype([('t',  np.uint32), ('tof',  np.float32), ('c1', np.uint32), ('c2', np.uint32)])
#     data = np.fromfile(file_name, dtype=dtype)
#     # print(data.size)
#
#     return data


def load_castor_data_file(dir_name, header_file_name):
    header_file = open(dir_name + '/' + header_file_name, "r")
    header_file_lines = header_file.read().splitlines()
    header_file.close()

    data_file_name = None
    tof_information_flag = None

    for header_file_line in header_file_lines:
        if header_file_line.startswith('Data filename'):
            data_file_name = header_file_line.split(':')[-1].strip()

        if header_file_line.startswith('TOF information flag'):
            tof_information_flag = int(header_file_line.split(':')[-1].strip())

    if data_file_name is None:
        sys.exit('Data filename not found in header file.')

    if tof_information_flag is None:
        sys.exit('TOF information flag not found in header file.')

    if tof_information_flag:
        dtype = np.dtype([('t',  np.uint32), ('tof',  np.float32), ('c1', np.uint32), ('c2', np.uint32)])
    else:
        dtype = np.dtype([('t', np.uint32), ('c1', np.uint32), ('c2', np.uint32)])

    data = np.fromfile(dir_name + '/' + data_file_name, dtype=dtype)

    return header_file_lines, data


def save_castor_data_file(dir_name, old_header_file_lines, new_data, new_name):

    new_header_file_lines = old_header_file_lines.copy()

    set_header_entry(new_header_file_lines, 'Data filename', new_name + '.cdf')
    set_header_entry(new_header_file_lines, 'Number of events', new_data.size)
    set_header_entry(new_header_file_lines, 'Start time (s)', (np.floor(np.min(new_data['t'])) / 1e3).astype(int))
    set_header_entry(new_header_file_lines, 'Duration (s)', np.ceil((np.max(new_data['t']) - np.min(new_data['t'])) / 1e3).astype(int))

    # for header_file_line in new_header_file_lines:
    #     print(header_file_line)

    header_file = open(dir_name + '/' + new_name + '.cdh', 'w')
    header_file.write("\n".join(new_header_file_lines))
    header_file.close()

    binary_file = open(dir_name + '/' + new_name + '.cdf', 'wb')
    binary_file.write(new_data.tobytes())
    binary_file.close()

    return 0


def set_header_entry(header_file_lines, tag, value):
    for ii in range(len(header_file_lines)):
        if header_file_lines[ii].startswith(tag):
            header_file_lines[ii] = tag + ': ' + str(value)
    return 0


if __name__ == "__main__":
    main()
