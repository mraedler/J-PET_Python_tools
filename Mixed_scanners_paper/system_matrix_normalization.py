"""

"""
# Python libraries
import sys
import numpy as np
from tqdm import trange
import matplotlib.pyplot as plt

# Auxiliary functions
from generate_castor_data_file_subset import load_castor_data_file
from CASToR.analyze_coincidences import read_lut_binary


def main():
    idx = 18
    its = np.concatenate([np.arange(1, 10, 1), np.arange(10, 100, 10), np.arange(100, 1100, 100)])
    # These all ones without TOF information normalize with respect to the nubmer of sampled projection lines
    # fwd_proj_all = np.load('./Forward_projection/fwd_proj_all.npy') / 236881
    fwd_proj_all = np.load('./Forward_projection/fwd_proj_all_100.npy') / 236881


    # Load the input data file of CASToR
    _, data_all = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Sensitivity_GE/2026-09-13_15-44-49','ALL_all.cdh')
    # _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_none_1.cdh')
    # _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_none_10.cdh')
    _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_none.cdh')

    # Load the lookup table
    lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut')

    data_derenzo_idx = data_derenzo['c1'] + data_derenzo['c2'] * lut.size

    proj = np.bincount(data_derenzo_idx, minlength=lut.size ** 2 - 1)
    print(np.bincount(proj))
    proj_aligned = proj[data_all['t']]

    print(np.nansum(proj_aligned) / np.nansum(fwd_proj_all[idx, :]))
    # print(np.nansum(proj_aligned[proj_aligned > 0]) / np.nansum(fwd_proj_all_1[proj_aligned > 0]))

    # ssd = np.nansum((proj_aligned[None, :] - fwd_proj_all) ** 2, axis=1)

    ssd = np.zeros(fwd_proj_all.shape[0])
    print(ssd.shape)
    for ii in trange(ssd.size):
        ssd[ii] = np.nansum((proj_aligned - fwd_proj_all[ii, :] * 3.3849928458927905) ** 2)

    fig, ax = plt.subplots()
    ax.plot(its, ssd, 'x-')
    ax.set_xscale('log')
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(proj_aligned[proj_aligned > 0])
    # ax.plot(fwd_proj_all[idx, proj_aligned > 0] * 0.033767373132681425)
    # ax.plot(fwd_proj_all[idx, proj_aligned > 0] * 0.338498012618327)
    ax.plot(fwd_proj_all[idx, proj_aligned > 0] * 3.3849928458927905)
    plt.show()

    return 0


if __name__ == "__main__":
    main()
