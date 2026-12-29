"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt

# from generate_lut_2 import visualize_lut_entries


def main():
    #
    # lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut')
    lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/TB_J-PET_7th_gen_brain_insert_WHR_4_18_1_mm.lut')

    visualize_lut_entries(lut, np.array([253440,253440,691200,691200,63360,63360]))

    # coincidences = read_coincidences_binary('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/2026-06-09_14-17-48/ALL_none.cdf')
    coincidences = read_coincidences_binary('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_true.cdf')

    c1 = coincidences['c1']
    c2 = coincidences['c2']

    pos_x = lut['Posx']
    pos_y = lut['Posy']
    pos_z = lut['Posz']

    print(coincidences)

    fig, ax = plt.subplots()
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    for ii in range(10000):
        # ax.plot([pos_x[c1[ii]], pos_x[c2[ii]]], [pos_y[c1[ii]], pos_y[c2[ii]]], [pos_z[c1[ii]], pos_z[c2[ii]]], color='k', alpha=0.5)
        ax.plot([pos_x[c1[ii]], pos_x[c2[ii]]], [pos_y[c1[ii]], pos_y[c2[ii]]], color='k', alpha=0.05)
    # ax.set_box_aspect([1, 1, 1])
    # ax.set_xlim3d([-400, 400])
    # ax.set_ylim3d([-400, 400])
    # ax.set_zlim3d([-400, 400])
    plt.show()
    return 0


def read_lut_binary(binary_file_path):
    d_type = np.dtype([('Posx', np.float32), ('Posy', np.float32), ('Posz', np.float32),
                       ('OrVx', np.float32), ('OrVy', np.float32), ('OrVz', np.float32)])
    return np.fromfile(binary_file_path, dtype=d_type)


def read_coincidences_binary(binary_file_path):
    d_type = np.dtype([('time_ms', np.uint32), ('delta_time_ps', np.float32),
                       ('c1', np.uint32), ('c2', np.uint32)])
    return np.fromfile(binary_file_path, dtype=d_type)


if __name__ == "__main__":
    main()
