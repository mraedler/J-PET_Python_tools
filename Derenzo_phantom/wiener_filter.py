"""
Try and evaluate the Wiener filter for deconvolution

Author: Martin Rädler
"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Auxiliary functions
from Derenzo_phantom.get_derenzo_image import get_ground_truth_derenzo_image
from Derenzo_phantom.psf_mtf_regression import blur_ground_truth
from Derenzo_phantom.psf_mtf_library import mtf_hermite_gaussian
from Derenzo_phantom.get_derenzo_image import load_derenzo_image


def main():
    # Load
    _, _, x_grid, y_grid, x_peaks, y_peaks, radii, img_peaks = get_ground_truth_derenzo_image()
    img_derenzo = np.sum(img_peaks, axis=-1)
    x = (x_grid[1:] + x_grid[:-1]) / 2
    y = (y_grid[1:] + y_grid[:-1]) / 2

    iterations, imgs = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_energy')
    idx_it_200, = np.where(iterations == 200)[0]
    img_recon = np.mean(imgs[:, :, :, idx_it_200], axis=-1)

    model = 'hermite-gaussian'
    params = [1.60176445, 1.]

    kx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(x.size, x[1] - x[0]))
    ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(y.size, y[1] - y[0]))
    dkx = kx[1] - kx[0]
    dky = ky[1] - ky[0]
    extent = (kx[0] - dkx / 2, kx[-1] + dkx / 2, ky[0] - dky / 2, ky[-1] + dky / 2)

    kx_mesh, ky_mesh = np.meshgrid(kx, ky, indexing='ij')
    kr_mesh = np.sqrt(kx_mesh ** 2 + ky_mesh ** 2)

    filter_fourier = mtf_hermite_gaussian(kr_mesh, *params)
    filter_fourier[filter_fourier < 1e-10] = np.inf

    # fig, ax = plt.subplots()
    # ax.imshow(filter_fourier.T, origin='lower', norm=LogNorm(), extent=extent)
    # ax.contour(kx_mesh, ky_mesh, filter_fourier.T, levels=[1e-13], colors='tab:red')
    # plt.show()


    # img_recon_fft = np.fft.fftshift(np.fft.fft2(img_recon))






    img_derenzo_blurred = blur_ground_truth(x, y, img_derenzo, model, params, n_cut=0)
    # img_derenzo_fft = np.fft.fftshift(np.fft.fft2(img_derenzo))
    img_derenzo_blurred_fft = np.fft.fftshift(np.fft.fft2(img_derenzo_blurred))
    # img_derenzo_blurred_fft = np.fft.fftshift(np.fft.fft2(img_recon))

    img_derenzo_blurred[img_derenzo_blurred < 0] = 0.001

    fig, ax = plt.subplots()
    # ax.imshow(img_recon.T, origin='lower', clim=(0, 1))
    ax.imshow(np.log(img_recon).T - np.log(195 * img_derenzo_blurred.T), origin='lower')
    plt.show()


    img_deconv = img_derenzo_blurred_fft / filter_fourier

    img_deconv = np.fft.ifft2(np.fft.ifftshift(img_deconv))

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16, 4))
    im0 = ax0.imshow(img_derenzo.T, origin='lower', extent=extent)
    fig.colorbar(im0, ax=ax0)
    im1 = ax1.imshow(img_recon.T, origin='lower', extent=extent)
    fig.colorbar(im1, ax=ax1)
    im2 = ax2.imshow(np.abs(img_deconv).T, origin='lower', extent=extent)
    fig.colorbar(im2, ax=ax2)
    plt.show()

    return 0


if __name__ == "__main__":
    main()
