"""

"""
import sys
import numpy as np
import matplotlib.pyplot as plt

# Auxiliary functions
from read_interfile import read_interfile
from vis import vis_3d


def main():
    n_voxels = (220, 220, 810)
    spacing = (2.4, 2.4, 2.4)

    # vol = np.fromfile(sys.path[0] + '/Baran_sensitivity_map/sensitivity_map_it1.img', dtype=np.float32)
    # vol = np.reshape(vol, n_voxels, order='F')

    # x, y, z, vol = read_interfile(sys.path[0] + '/Baran_sensitivity_map/Total_body/sensitivity_map_it1.hdr', return_grid=True)
    # x, y, z, vol = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Sensitivity_uniform_cuboid/2026-06-22_14-19-50/ALL_none/sens_it1.hdr', return_grid=True)
    # x, y, z, vol = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Sensitivity_uniform_cuboid/2026-06-22_14-19-50/ALL_none/sens_without_TOF_it1.hdr', return_grid=True)
    x, y, z, vol = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Sensitivity_uniform_cuboid/2026-07-28_12-11-04/ALL_none/sens_it1.hdr', return_grid=True)

    x_mid = int(x.size / 2)
    y_mid = int(y.size / 2)

    vis_3d(vol, spacing=spacing)

    fig, ax = plt.subplots()
    # ax.stairs(np.sum(vol, axis=(0, 1)))
    ax.plot(z, vol[x_mid, y_mid, :])
    plt.show()

    return 0


if __name__ == '__main__':
    main()
