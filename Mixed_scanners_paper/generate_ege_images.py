"""
Generate enhanced GE image
"""
# Python
import sys
import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_image import load_derenzo_image, get_ground_truth_derenzo_image
from scipy.ndimage import convolve1d, convolve
from CASToR.write_interfile import write_interfile_binary, write_interfile_header
from CASToR.vis import vis_3d


def main():
    # GE image
    # x, y, z, img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none', return_coords=True, it=500, z_offset=0., z_sel=False)
    x, y, z, img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none_CASToR_SENS_MAP', return_coords=True, it=500, z_offset=0., z_sel=False)
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    # vis_3d(img)

    # Derenzo ground truth image
    _, _, _, _, _, _, _, img_peaks = get_ground_truth_derenzo_image(show_plot=False)
    img_gt = np.zeros((x.size, y.size, z.size))
    img_gt[:, :, np.abs(z) < 25] = np.sum(img_peaks, axis=-1, keepdims=True)

    sigma_xy = 1.06786720787545
    sigma_z = 1.3414671228267543

    img_bgt = blur_img(x, y, z, img_gt, sigma_xy, sigma_z)
    alpha = np.sum(img * img_bgt) / np.sum(img_bgt ** 2)
    img_base = img - alpha * img_bgt
    # vis_3d(img_base)

    f = 2.0
    img_alt = img_base + alpha * blur_img(x, y, z, img_gt, f * sigma_xy, sigma_z)
    # vis_3d(img_alt)
    # vis_3d(img_alt < 0)

    # n_not_replaceable = img_alt.size
    # while n_not_replaceable > 0:
    #     img_alt, n_not_replaceable = remove_negatives(img_alt)
    #     print(n_not_replaceable)

    # vis_3d(img_alt)

    # print(np.sum(img == 0))
    # print(np.sum(img_alt == 0))
    #
    # bin_edges = np.logspace(-50, 10, 1000)
    #
    # h_img, _ = np.histogram(img, bins=bin_edges)
    # h_img_alt, _ = np.histogram(img_alt, bins=bin_edges)
    #
    # fig, ax = plt.subplots()
    # ax.stairs(h_img, edges=bin_edges)
    # ax.stairs(h_img_alt, edges=bin_edges)
    # ax.set_xscale('log')
    # plt.show()

    # fig, ax = plt.subplots()
    # ax.plot(z, np.sum(img, axis=(0, 1)))
    # ax.plot(z, np.sum(img_alt, axis=(0, 1)))
    # plt.show()
    # sys.exit()

    output_path = '/home/martin/PycharmProjects/J-PET_Python_tools/Mixed_scanners_paper/Images/EGE/'
    # output_path = '/home/martin/PycharmProjects/J-PET_Python_tools/Mixed_scanners_paper/Images/EGE_non_negative/'
    name = '%1.1f' % f

    write_interfile_header(output_path, name, 'GE_Discovery_MI', np.array(img_bgt.shape), np.array([dx, dy, dz]), np.array([0., 0., 0.]), num_bytes=8)
    write_interfile_binary(img_alt, output_path, name, num_bytes=8)

    return 0


def blur_img(x, y, z, image, sigma_xy, sigma_z):
    x_itg = 1 / 2 * (erf(x[1:] / np.sqrt(2) / sigma_xy) - erf(x[:-1] / np.sqrt(2) / sigma_xy))
    y_itg = 1 / 2 * (erf(y[1:] / np.sqrt(2) / sigma_xy) - erf(y[:-1] / np.sqrt(2) / sigma_xy))
    z_itg = 1 / 2 * (erf(z[1:] / np.sqrt(2) / sigma_z) - erf(z[:-1] / np.sqrt(2) / sigma_z))

    img_b = convolve1d(image, x_itg, axis=0, mode='constant')
    img_b = convolve1d(img_b, y_itg, axis=1, mode='constant')
    return convolve1d(img_b, z_itg, axis=2, mode='constant')


def remove_negatives(arr):
    mask = arr < 0

    kernel = np.ones((3, 3, 3))
    kernel[1, 1, 1] = 0
    # vis_3d(kernel)

    # Don't include negative values in the average
    valid = arr >= 0
    sums = convolve(np.where(valid, arr, 0), kernel, mode="constant", cval=0)
    counts = convolve(valid.astype(float), kernel, mode="constant", cval=0)

    result = arr.copy()

    # result[mask] = sums[mask] / counts[mask]

    replaceable = counts > 0
    n_not_replaceable = np.sum(~replaceable)

    mask &= replaceable
    result[mask] = sums[mask] / counts[mask]

    return result, n_not_replaceable


def get_histogram(img):

    return 0


if __name__ == "__main__":
    main()
