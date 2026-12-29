"""
Generate blurred ground truth images
"""
# Python libraries
import sys
import numpy as np
from scipy.special import erf, log_ndtr
from scipy.signal import fftconvolve, convolve2d
from scipy.ndimage import convolve, convolve1d
from torch.nn.functional import conv3d
from torch import from_numpy
from tqdm import trange
import matplotlib.pyplot as plt

# Auxiliary functions
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image
from Resolution_estimation_paper.geometry_tools import uniform_spacing
from CASToR.write_interfile import write_interfile_binary, write_interfile_header
from CASToR.vis import vis_3d


def main():
    x, y, x_grid, y_grid, _, _, _, img_peaks = get_ground_truth_derenzo_image(show_plot=False)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    dz = 1.0
    # z = uniform_spacing(80) * dz
    z, z_grid = uniform_spacing(80) * dz, uniform_spacing(81) * dz

    img_gt = np.zeros((x.size, y.size, z.size))
    img_gt[:, :, np.abs(z) < 25] = np.sum(img_peaks, axis=-1, keepdims=True)
    # np.save('img_gt.npy', img_gt)
    # vis_3d(img_gt)

    img_triangles_hull = np.load('/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Pixelated_ground_truth/img_triangles_hull.npy')
    img_gt_tri = np.zeros((x.size, y.size, z.size))
    img_gt_tri[:, :, np.abs(z) < 25] = np.sum(img_triangles_hull, axis=-1, keepdims=True)

    sigma_t_xy, sigma_t_z = 7., 7.

    x_itg = 1 / 2 * (erf(x[1:] / np.sqrt(2) / sigma_t_xy) - erf(x[:-1] / np.sqrt(2) / sigma_t_xy))
    y_itg = 1 / 2 * (erf(y[1:] / np.sqrt(2) / sigma_t_xy) - erf(y[:-1] / np.sqrt(2) / sigma_t_xy))
    z_itg = 1 / 2 * (erf(z[1:] / np.sqrt(2) / sigma_t_z) - erf(z[:-1] / np.sqrt(2) / sigma_t_z))

    img_bgt_tri = convolve1d(img_gt_tri, x_itg, axis=0, mode='constant')
    img_bgt_tri = convolve1d(img_bgt_tri, y_itg, axis=1, mode='constant')
    img_bgt_tri = convolve1d(img_bgt_tri, z_itg, axis=2, mode='constant')

    # f = 0.1
    f = 0.1

    sigma_xy = 1.06 * f
    sigma_z = 1.34 * f

    # sigma_scaled = np.sqrt(2) * sigma_xy

    # x_itg = 1 / 2 * (erf(x_grid[1:] / np.sqrt(2) / sigma_xy) - erf(x_grid[:-1] / np.sqrt(2) / sigma_xy)).reshape((x_grid.size - 1, 1, 1))
    # y_itg = 1 / 2 * (erf(y_grid[1:] / np.sqrt(2) / sigma_xy) - erf(y_grid[:-1] / np.sqrt(2) / sigma_xy)).reshape((1, y_grid.size - 1, 1))
    # z_itg = 1 / 2 * (erf(z_grid[1:] / np.sqrt(2) / sigma_z) - erf(z_grid[:-1] / np.sqrt(2) / sigma_z)).reshape((1, 1, z_grid.size - 1))

    # x_itg = 1 / 2 * (erf(x[1:] / np.sqrt(2) / sigma_xy) - erf(x[:-1] / np.sqrt(2) / sigma_xy)).reshape((x.size - 1, 1, 1))
    # y_itg = 1 / 2 * (erf(y[1:] / np.sqrt(2) / sigma_xy) - erf(y[:-1] / np.sqrt(2) / sigma_xy)).reshape((1, y.size - 1, 1))
    # z_itg = 1 / 2 * (erf(z[1:] / np.sqrt(2) / sigma_z) - erf(z[:-1] / np.sqrt(2) / sigma_z)).reshape((1, 1, z.size - 1))

    x_itg = 1 / 2 * (erf(x[1:] / np.sqrt(2) / sigma_xy) - erf(x[:-1] / np.sqrt(2) / sigma_xy))
    y_itg = 1 / 2 * (erf(y[1:] / np.sqrt(2) / sigma_xy) - erf(y[:-1] / np.sqrt(2) / sigma_xy))
    z_itg = 1 / 2 * (erf(z[1:] / np.sqrt(2) / sigma_z) - erf(z[:-1] / np.sqrt(2) / sigma_z))

    x_itg = np.exp(np.where(x[1:] <= 0,
        log_ndtr(x[1:] / sigma_xy) + np.log(-np.expm1(log_ndtr(x[:-1] / sigma_xy) - log_ndtr(x[1:] / sigma_xy))),
        log_ndtr(-x[:-1] / sigma_xy) + np.log(-np.expm1(log_ndtr(-x[1:] / sigma_xy) - log_ndtr(-x[:-1] / sigma_xy)))))

    y_itg = np.exp(np.where(y[1:] <= 0,
        log_ndtr(y[1:] / sigma_xy) + np.log(-np.expm1(log_ndtr(y[:-1] / sigma_xy) - log_ndtr(y[1:] / sigma_xy))),
        log_ndtr(-y[:-1] / sigma_xy) + np.log(-np.expm1(log_ndtr(-y[1:] / sigma_xy) - log_ndtr(-y[:-1] / sigma_xy)))))

    z_itg = np.exp(np.where(z[1:] <= 0,
        log_ndtr(z[1:] / sigma_z) + np.log(-np.expm1(log_ndtr(z[:-1] / sigma_z) - log_ndtr(z[1:] / sigma_z))),
        log_ndtr(-z[:-1] / sigma_z) + np.log(-np.expm1(log_ndtr(-z[1:] / sigma_z) - log_ndtr(-z[:-1] / sigma_z)))))

    # print(x_itg)
    x_itg[np.isnan(x_itg)] = 0
    y_itg[np.isnan(y_itg)] = 0
    z_itg[np.isnan(z_itg)] = 0

    # fig, ax = plt.subplots()
    # # ax.plot((x[:-1] + x[1:]) / 2, x_itg)
    # ax.plot((x[:-1] + x[1:]) / 2, np.log(x_itg))
    # ax.plot((y[:-1] + y[1:]) / 2, np.log(y_itg), '--')
    # ax.plot((z[:-1] + z[1:]) / 2, np.log(z_itg), ':')
    # plt.show()

    img_bgt = convolve1d(img_gt, x_itg, axis=0, mode='constant')
    img_bgt = convolve1d(img_bgt, y_itg, axis=1, mode='constant')
    img_bgt = convolve1d(img_bgt, z_itg, axis=2, mode='constant')
    # np.save('img_bgt.npy', img_bgt)

    #
    img_bgt = 3.68e-3 * img_bgt + 2e-4 * img_bgt_tri + 1.7e-7

    # vis_3d(img_bgt)
    # sys.exit()
    # print(img_bgt.dtype)
    # img_bgt = img_bgt.astype(np.float32)

    # psf = x_itg[:, None, None] * y_itg[None, :, None] * z_itg[None, None, :]

    # psf_2d = (x_itg * y_itg).squeeze()
    # img_bgt = np.zeros((x.size, y.size, z.size))
    # for ii in trange(z.size):
    #     img_bgt[:, :, ii] = convolve2d(img_gt[:, :, ii], psf_2d, mode='same')

    # convolve2d(img_peaks_original, psf, mode='same')
    # img_bgt2 = fftconvolve(img_gt, psf, mode='same')
    # img_bgt = convolve(img_gt, psf, mode='nearest')
    # img_bgt = conv3d(from_numpy(img_gt)[None, None], from_numpy(psf)[None, None], padding=(100, 100, 50)).squeeze().numpy()
    # print(img_bgt.shape)
    # vis_3d(img_bgt2 > 0)
    # vis_3d(img_bgt > 0)
    # vis_3d(img_bgt - result)

    # output_path = '/home/martin/PycharmProjects/J-PET_Python_tools/Mixed_scanners_paper/BGT_images/'
    output_path = '/home/martin/PycharmProjects/J-PET_Python_tools/Mixed_scanners_paper/BBGT_images/'
    name = '%1.1f' % f

    # write_interfile_header(output_path, name, 'GE_Discovery_MI', np.array(img_bgt.shape), np.array([dx, dy, dz]), np.array([0., 0., 0.]), num_bytes=4)
    # write_interfile_binary(img_bgt.astype(np.float32), output_path, name)
    write_interfile_header(output_path, name, 'GE_Discovery_MI', np.array(img_bgt.shape), np.array([dx, dy, dz]), np.array([0., 0., 0.]), num_bytes=8)
    write_interfile_binary(img_bgt, output_path, name, num_bytes=8)

    # print(np.sum(gaussian))
    # vis_3d(gaussian > 0)

    sys.exit()

    return 0


if __name__ == "__main__":
    main()
