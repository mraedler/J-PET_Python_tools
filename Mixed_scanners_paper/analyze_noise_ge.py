"""

"""
# Python libraries
import sys
from functools import partial

import numpy as np
from scipy.ndimage import convolve1d
from scipy.interpolate import RegularGridInterpolator
from scipy.special import erf
from scipy.optimize import fmin, minimize
from tqdm import trange
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Auxiliary functions
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from CASToR.vis import vis_3d


def main():
    # Get the image we try to approximate
    # it = 200
    it = 500
    # x, y, z, img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none', return_coords=True, it=it, z_offset=0., z_sel=False)
    x, y, z, img = load_derenzo_image('/Derenzo/2026-07-31_09-19-31/ALL_none_CASToR_SENS_MAP', return_coords=True, it=it, z_offset=0., z_sel=False)

    # Zeroth order approximation: the blurred ground truth image
    img_bgt = np.load('img_bgt.npy')
    # alpha = np.sum(img * img_bgt) / np.sum(img_bgt ** 2)
    alpha = 3.68e-3
    img_apr = alpha * img_bgt

    d = img - img_apr
    vis_3d(d)

    def blur_img(image, sigma_xy, sigma_z):
        x_itg = 1 / 2 * (erf(x[1:] / np.sqrt(2) / sigma_xy) - erf(x[:-1] / np.sqrt(2) / sigma_xy))
        y_itg = 1 / 2 * (erf(y[1:] / np.sqrt(2) / sigma_xy) - erf(y[:-1] / np.sqrt(2) / sigma_xy))
        z_itg = 1 / 2 * (erf(z[1:] / np.sqrt(2) / sigma_z) - erf(z[:-1] / np.sqrt(2) / sigma_z))
        # z_itg = np.where(z[1:] <= 0, 0.5 * (np.exp(z[1:] / sigma_z) - np.exp(z[:-1] / sigma_z)), np.where(z[:-1] >= 0, 0.5 * (np.exp(-z[:-1] / sigma_z) - np.exp(-z[1:] / sigma_z)), 1 - 0.5 * np.exp(z[:-1] / sigma_z) - 0.5 * np.exp(-z[1:] / sigma_z)))

        img_b = convolve1d(image, x_itg, axis=0, mode='constant')
        img_b = convolve1d(img_b, y_itg, axis=1, mode='constant')
        return convolve1d(img_b, z_itg, axis=2, mode='constant')

    # img_gt = np.load('img_gt.npy')
    img_triangles_hull = np.load('/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Pixelated_ground_truth/img_triangles_hull.npy')

    img_gt_tri = np.zeros((x.size, y.size, z.size))
    img_gt_tri[:, :, np.abs(z) < 25] = np.sum(img_triangles_hull, axis=-1, keepdims=True)

    def loss_function(params):
        return np.sum((d - params[0] * blur_img(img_gt_tri, params[1], params[1])) ** 2)

    def callback(intermediate_result):
        callback.iter += 1
        print(callback.iter)
        print(intermediate_result)
        return 0
    callback.iter = 0

    # p_opt = fmin(loss_function, x0=[2e-4, 7., 7.], maxiter=200, callback=callback)
    # p_opt = minimize(loss_function, x0=[2e-4, 7., 7.], options={'maxiter': 200}, bounds=((0., np.inf), (0., np.inf), (0., np.inf)), callback=callback)
    # print(p_opt)
    # sys.exit()

    # img_apr += 1.456e-4 * blur_img(img_gt_tri, 3.92, 7.28)
    # img_apr += 2.163e-4 * blur_img(img_gt_tri, 7, 7)
    # img_apr += 1.87e-4 * blur_img(img_gt_tri, 7., 7.)
    # img_apr += 1.96e-4 * blur_img(img_gt_tri, 7., 7.)
    img_apr += 2e-4 * blur_img(img_gt_tri, 7., 7.)

    img_apr += 1.7e-7
    vis_3d(img_apr)

    fig, ax = plt.subplots()
    ax.plot(z, np.sum(img, axis=(0, 1)))
    ax.plot(z, np.sum(img_apr, axis=(0, 1)))
    plt.show()

    vis_3d(img_apr)
    vis_3d(img)


    rbc, z, img_halo = get_halo(x, y, z, img)
    rbc, z, img_ggg_halo = get_halo(x, y, z, img_apr)

    colormap = plt.cm.viridis

    fig, ax = plt.subplots()

    # for ii in np.arange(1, z.size, 6):
    #     # ax0.plot(rbc, img_halo[:, ii], color=colormap(ii / z.size))
    #     # ax1.plot(rbc, img_ggg_halo[:, ii], linestyle='--', color=colormap(ii / z.size))
    #
    #     ax.plot(rbc, img_halo[:, ii], color=colormap(ii / z.size))
    #     ax.plot(rbc, img_ggg_halo[:, ii], linestyle='--', color=colormap(ii / z.size))

    ax.plot(z, img_halo.T)
    ax.plot(z, img_ggg_halo.T, '--')
    ax.set_yscale('log')
    # ax.set_ylim(1e-8, 1e-4)

    # ax.plot(z, aa.T)
    # ax.set_aspect('auto')
    plt.show()


    sys.exit()



    # scales = np.zeros(img.shape[2])
    # sigmas = np.zeros(img.shape[2])
    #
    # for idxx in trange(15):
    #     def cost_function(p):
    #         if p[1] < 0:
    #             return np.inf
    #         else:
    #             return np.sum((img[:, :, idxx] - p[0] * blur_img(p[1])) ** 2)
    #
    #     p_opt = fmin(cost_function, x0=[1e-5, 5])
    #     # p_opt = minimize(cost_function, x0=[1e-5, 5], bounds=((0, 0), (np.inf, np.inf)))
    #
    #     scales[idxx] = p_opt[0]
    #     sigmas[idxx] = p_opt[1]
    #
    # print(p_opt)
    #
    # fig, ax = plt.subplots()
    # ax.plot(sigmas)
    # ax.plot(scales)
    # plt.show()

    # fig, (ax0, ax1) = plt.subplots(1, 2)
    # ax0.imshow(img[:, :, 5].T, origin='lower')
    # # ax1.imshow(scales[5] * blur_img(sigmas[5]).T, origin='lower')
    # plt.show()


    # fig, ax = plt.subplots()
    # ax.imshow(np.mean(img, axis=-1).T, origin='lower', extent=(-100, 100, -100, 100))
    # plt.show()

    # ggg = blur_img(img_bgt, 7, 7) * 5e-4
    ggg = blur_img(img_gt, 7, 3.5) * 5e-4
    ggg += img_bgt * 4e-3 + 2e-7
    # ggg = img_bgt * 4e-3
    # vis_3d(ggg)
    # np.save('ggg.npy', ggg)
    # sys.exit()

    # vis_3d(img_bgt * 5e-3 * 0 + ggg)
    # vis_3d(img_bgt)
    # vis_3d(img)



    n_rho = 500
    n_phi = 360

    # todo: triangle noise, between noise, halo noise

    rho_max = np.sqrt(np.max(x) ** 2 + np.max(y) ** 2)
    rho = np.linspace(0, rho_max, n_rho)
    phi = np.arange(n_phi) / n_phi * 2 * np.pi
    rho_mesh, phi_mesh, z_mesh = np.meshgrid(rho, phi, z, indexing='ij')

    x_itp, y_itp, z_itp = rho_mesh * np.cos(phi_mesh), rho_mesh * np.sin(phi_mesh), z_mesh
    points = np.stack((x_itp, y_itp, z_itp), axis=-1)

    interpolator = RegularGridInterpolator((x, y, z), img, method='linear', bounds_error=False)

    img_log_min = np.floor(np.log10(np.min(img[img > 0]))).astype(int)
    img_log_max = np.ceil(np.log10(np.max(img))).astype(int)
    bin_edges = np.logspace(img_log_min, img_log_max, 1000)
    # bin_edges = np.linspace(0, 10, 100)

    rho_bins = np.linspace(0, rho_max, 20)
    rho_bin_centers = (rho_bins[:-1] + rho_bins[1:]) / 2

    img_itp = interpolator(points)

    fig, ax = plt.subplots()
    ax.plot(rho, img_itp[:, :, 40])
    plt.show()

    print(img_itp.shape)
    vis_3d(img_itp)

    rho_digi = np.digitize(rho, bins=rho_bins) - 1

    aa = np.zeros(rho_bins.size - 1)

    colormap = plt.cm.viridis

    fig, ax = plt.subplots()

    for ii in range(rho_bins.size - 1):
        gg = img_itp[rho_digi == ii, :, 30:80]
        # gg = img_itp[rho_digi == ii, :, 0:25]
        aa[ii] = np.mean(gg)

        h, _ = np.histogram(gg, bins=bin_edges, density=False)
        ax.stairs(h, edges=bin_edges, color=colormap(ii / (rho_bins.size - 1)))

    ax.set_xscale('log')
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(rho_bin_centers, aa)
    plt.show()


    # print(z)
    # vis_3d(img)

    return 0


def get_halo(x, y, z, img):

    n_rho = 500
    n_phi = 360

    # rho_min = 0
    # rho_min = 60
    rho_min = 62
    rho_max = np.sqrt(np.max(x) ** 2 + np.max(y) ** 2)
    # rho_max = 60
    rho = np.linspace(rho_min, rho_max, n_rho)
    phi = np.arange(n_phi) / n_phi * 2 * np.pi
    rho_mesh, phi_mesh, z_mesh = np.meshgrid(rho, phi, z, indexing='ij')

    x_itp, y_itp, z_itp = rho_mesh * np.cos(phi_mesh), rho_mesh * np.sin(phi_mesh), z_mesh
    points = np.stack((x_itp, y_itp, z_itp), axis=-1)

    interpolator = RegularGridInterpolator((x, y, z), img, method='linear', bounds_error=False)

    rho_bins = np.linspace(rho_min, rho_max+.1, 21)
    rho_bin_centers = (rho_bins[:-1] + rho_bins[1:]) / 2

    img_itp = interpolator(points)

    rho_digi = np.digitize(rho_mesh, bins=rho_bins) - 1

    halo = np.zeros((rho_bin_centers.size, img_itp.shape[-1]))

    for ii in range(img_itp.shape[-1]):
        itp_data = img_itp[:, :, ii]
        rho_digi_data = rho_digi[:, :, ii]
        rho_digi_data = rho_digi_data[~np.isnan(itp_data)]
        itp_data = itp_data[~np.isnan(itp_data)]

        counts = np.bincount(rho_digi_data, minlength=rho_bin_centers.size)
        sums = np.bincount(rho_digi_data, weights=itp_data, minlength=rho_bin_centers.size)
        halo[:, ii] = sums / counts

    return rho_bin_centers, z, halo


def analyze_star():

    return 0


if __name__ == '__main__':
    main()
