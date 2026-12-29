"""

"""
# Python libraries
import sys
import numpy as np

# Auxiliary functions
from read_system_matrix_entries import load_system_matrix_entries, get_event_separator_indices, add_lor_to_volume
from Resolution_estimation_paper.geometry_tools import uniform_spacing
from CASToR.vis import vis_3d
from CASToR.read_interfile import read_interfile


def main():
    # img_sensitivity = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo/2026-07-31_09-19-31/ALL_none_10/img_sensitivity.hdr')
    # img_sensitivity = read_interfile('/home/martin/J-PET/CASToR_RECONS/SENS_MAPS/GE_Discovery_MI_3/sens_it1.hdr')
    img_sensitivity = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo/2026-07-31_09-19-31/ALL_none_10_CASToR_SENS_MAP/img_it500.hdr')
    vis_3d(img_sensitivity)
    sys.exit()

    # Load the system matrix data
    event_id, voxel_id, weight = load_system_matrix_entries('/home/martin/J-PET/CASToR_RECONS/GE_Sensitivity/system_matrix_thread_0.bin')
    idx_event_separator, event_id_unique = get_event_separator_indices(event_id)

    #
    x_edges, y_edges, z_edges = uniform_spacing(401) * 0.5, uniform_spacing(401) * 0.5, uniform_spacing(81) * 1.0
    x, y, z = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5, uniform_spacing(80) * 1.0

    image_volume = np.zeros(x.size * y.size * z.size)
    # add_lor_to_volume([200000], idx_event_separator, voxel_id, weight, image_volume)
    add_lor_to_volume(np.arange(idx_event_separator.size - 1), idx_event_separator, voxel_id, weight, image_volume)
    image_volume = np.reshape(image_volume, (x.size, y.size, z.size), order='F')
    vis_3d(image_volume)

    return 0


if __name__ == '__main__':
    main()