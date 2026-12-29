"""
Convenience function to load the pixelated derenzo image

Author: Martin Rädler
"""
# Python libraries
import sys
import os
from glob import glob
from pathlib import Path
from natsort import natsorted
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Auxiliary functions
from CASToR.read_interfile import read_interfile


def get_ground_truth_derenzo_image(size_factor=3, show_plot=False):
    # path = "/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Ground_truth_3"
    path = "/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Ground_truth_%d" % size_factor

    x = np.load(path + "/x.npy")
    y = np.load(path + "/y.npy")

    x_grid = np.load(path + "/x_grid.npy")
    y_grid = np.load(path + "/y_grid.npy")

    x_peaks = np.load(path + "/x_peaks.npy", allow_pickle=True)
    y_peaks = np.load(path + "/y_peaks.npy", allow_pickle=True)

    radii = np.load(path + "/radii.npy")

    img_peaks = np.load(path + "/img_peaks.npy")

    k_corr = np.load(path + "/k_corr.npy")
    f_corr = np.load(path + "/f_corr.npy")

    if show_plot:
        # half_size = 20
        # center = (0, 37.5)

        half_size = 6.0
        center = (0, 39.1)

        plt.rcParams.update({'font.size': 16})
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4))
        ax0.imshow(np.sum(img_peaks, axis=-1).T, origin='lower', extent=[x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]])
        ax0.add_patch(Rectangle((center[0] - half_size, center[1] - half_size), 2 * half_size, 2 * half_size, edgecolor='tab:red', facecolor='none', linewidth=2))
        ax0.set_xlim(-65, 65)
        ax0.set_ylim(-65, 65)
        ax0.set_xlabel(r'$x$ [mm]')
        ax0.set_ylabel(r'$y$ [mm]')

        im = ax1.imshow(np.sum(img_peaks, axis=-1).T, origin='lower', extent=[x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]])

        ax1.set_xlim(center[0] - half_size, center[0] + half_size)
        ax1.set_ylim(center[1] - half_size, center[1] + half_size)

        ax1.set_xticks([])
        ax1.set_yticks([])

        for spine in ax1.spines.values():
            spine.set_color('tab:red')
            spine.set_linewidth(2)

        plt.colorbar(im, ax=ax1)

        plt.show()

    # return x, y, x_grid, y_grid, x_peaks, y_peaks, radii, img_peaks
    return x, y, x_grid, y_grid, x_peaks, y_peaks, radii, k_corr, f_corr, img_peaks


def load_derenzo_image(reconstruction_dir, return_coords=False, it=False, z_offset=-755, z_sel=True):
    castor_output_dir = '/home/martin/J-PET/CASToR_RECONS/RECONS'
    iterations = np.concatenate([np.arange(1, 10), np.arange(10, 100, 10), np.arange(100, 1000, 100), np.array([1000])])

    aa = natsorted(glob(castor_output_dir + reconstruction_dir + '/img_it*.hdr'))
    iterations_available = np.array([int(Path(entry).stem[6:]) for entry in aa])
    # print(iterations_available)
    iterations = iterations_available

    x, y, z, img_1 = read_interfile(castor_output_dir + reconstruction_dir + '/img_it1.hdr', return_grid=True)
    if z_sel:
        z_sel_idx = np.abs(z - z_offset) < 25.
    else:
        z_sel_idx = np.ones(z.shape, dtype=bool)

    if it:
        idx = np.argwhere(iterations == it)
        if idx.size == 1:
            img = read_interfile(castor_output_dir + reconstruction_dir + '/img_it%d.hdr' % iterations[idx])
            if return_coords:
                return x, y, z, img[:, :, z_sel_idx]
            else:
                return img[:, :, z_sel_idx]
            # return z[z_sel_idx], img[:, :, z_sel_idx]
            # return z, img[:, :, :]
        else:
            sys.exit("Iteration number %d not available." % it)

    imgs = np.zeros((x.size, y.size, np.sum(z_sel_idx), iterations.size))

    for ii in range(iterations.size):
        img = read_interfile(castor_output_dir + reconstruction_dir + '/img_it%d.hdr' % iterations[ii])
        imgs[:, :, :, ii] = img[:, :, z_sel_idx]

    if return_coords:
        return x, y, z, iterations, imgs
    else:
        return iterations, imgs


if __name__ == "__main__":
    get_ground_truth_derenzo_image(show_plot=True)
