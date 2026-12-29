"""

"""
# Python libraries
import sys
import numpy as np
from scipy.stats import pearsonr
from tqdm import trange
import matplotlib.pyplot as plt

# Auxiliary functions
from generate_castor_data_file_subset import load_castor_data_file
from CASToR.analyze_coincidences import read_lut_binary


def main():
    idx = 9
    fs = np.arange(0.1, 2.1, 0.1)
    # fwd_proj_all = np.load('./Forward_projection/fwd_proj_bgt_all.npy') / 236881
    fwd_proj_all = np.load('./Forward_projection/fwd_proj_bgt_all_100.npy') / 236881

    # Load the input data file of CASToR
    _, data_all = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Sensitivity_GE/2026-09-13_15-44-49', 'ALL_all.cdh')
    # _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_dmin_1.cdh')
    # _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_dmin_10.cdh')
    _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_dlut.cdh')
    # _, data_derenzo = load_castor_data_file('/home/martin/J-PET/CASToR_RECONS/DATA_FILES/Derenzo/2026-07-31_09-19-31', 'ALL_dmin.cdh')

    # Load the lookup table
    lut = read_lut_binary('/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut')

    data_derenzo_idx = data_derenzo['c1'] + data_derenzo['c2'] * lut.size

    proj = np.bincount(data_derenzo_idx, minlength=lut.size ** 2 - 1)
    print(np.bincount(proj))
    proj_aligned = proj[data_all['t']]

    f = np.nansum(proj_aligned) / np.nansum(fwd_proj_all[idx, :])
    # print(np.nansum(proj_aligned[proj_aligned > 0]) / np.nansum(fwd_proj_all_1[proj_aligned > 0]))
    print(f)

    metric = np.zeros(fwd_proj_all.shape[0])
    for ii in trange(metric.size):
        metric[ii] = np.nansum((proj_aligned - fwd_proj_all[ii, :] * f) ** 2)
        # metric[ii] = pearsonr(proj_aligned, fwd_proj_all[ii, :] * f).statistic

    fig, ax = plt.subplots()
    ax.plot(fs, metric)
    plt.show()

    #
    # print('%1.5e' % np.nansum((proj_aligned - fwd_proj_all[idx, :]) ** 2))

    fig, ax = plt.subplots()
    ax.plot(proj_aligned[proj_aligned > 0])
    ax.plot(fwd_proj_all[idx, proj_aligned > 0] * f)
    plt.show()


    return 0


if __name__ == "__main__":
    main()
