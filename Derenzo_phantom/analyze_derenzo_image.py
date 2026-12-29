"""

"""
# Python libraries
import sys
import numpy as np
from matplotlib import pyplot as plt

# Auxiliary functions
from CASToR.read_interfile import read_interfile
from CASToR.vis import vis_3d
from get_derenzo_image import get_ground_truth_derenzo_image, load_derenzo_image
from get_derenzo_contrast import get_derenzo_contrast_function


def main():
    # iterations, imgs = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/TB-BI_true/')
    # iterations, imgs = load_derenzo_image('/Derenzo_400_ps_4_18_mm_outside_non_collinearity/2026-02-21_20-22-47/TB-TB_true/', z_offset=755)
    # iterations, imgs = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_energy/', z_offset=-755)
    # iterations, imgs = load_derenzo_image('/Derenzo/2026-06-09_14-17-48/ALL_none/', z_offset=0.)
    # iterations, imgs = load_derenzo_image('/Derenzo_depth_5/2026-06-12_18-21-45/ALL_none/', z_offset=0.)
    iterations, imgs = load_derenzo_image('/Derenzo_depth_2/2026-06-15_09-39-01/ALL_none/', z_offset=0.)
    # iterations, imgs = load_derenzo_image('/Derenzo/2026-06-09_14-17-48/ALL_none_without_TOF/', z_offset=0)
    # iterations, imgs = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_true_test/', z_offset=-755)
    # iterations, imgs = load_derenzo_image('/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_energy_PSF/', z_offset=-755)


    vis_3d(imgs[:, :, :, iterations == 50].squeeze())

    # sys.exit()

    aa = np.mean(imgs[:, :, :, iterations == 200], axis=(2, 3))
    fig, ax = plt.subplots()
    im = ax.imshow(aa.T, origin='lower')
    plt.colorbar(im, ax=ax)
    plt.show()

    print(aa.shape)
    sys.exit()

    # print(imgs.shape)
    vis_3d(imgs[:, :, :, iterations == 100].squeeze())

    return 0


if __name__ == "__main__":
    main()
