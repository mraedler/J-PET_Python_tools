"""
Visualize the tables of Moliner et al. (https://doi.org/10.1038/s41598-019-51898-z)
"""
# Python libraries
import sys
import numpy as np
from pandas import DataFrame
import matplotlib.pyplot as plt


def main():
    a = np.array([3.75, 3.0, 2.25, 1.875, 1.5, 1.2])
    print(a[1:] - a[:-1])
    print(a[1:]/a[:-1])
    sys.exit()

    scanner_specs = get_scanner_specs()
    scanner_resolutions_10, scanner_resolutions_100 = get_scanner_resolutions()

    scanner_resolutions = scanner_resolutions_10
    # scanner_resolutions = scanner_resolutions_100

    # print(scanner_resolutions_10['PET Name (company)'])

    scanner_names = scanner_resolutions['PET Name (company)']

    transaxial_crystal_size = scanner_specs.set_index('PET Name (company)').loc[scanner_names, 'Crystal Size transaxial (mm)'].to_numpy()
    axial_crystal_size = scanner_specs.set_index('PET Name (company)').loc[scanner_names, 'Crystal Size axial (mm)'].to_numpy()

    radial_resolutions = scanner_resolutions['FWHM radial (mm)'].to_numpy()
    tangential_resolutions = scanner_resolutions['FWHM tangential (mm)'].to_numpy()
    axial_resolutions = scanner_resolutions['FWHM axial (mm)'].to_numpy()
    algorithms = scanner_resolutions['Algorithm'].to_numpy()
    using_em = np.array(["EM" in str(x) for x in algorithms])
    scanner_names = scanner_names.to_numpy()

    limit = 8

    # plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    ax.scatter(transaxial_crystal_size[~using_em], radial_resolutions[~using_em], marker='o', color='none', edgecolors='tab:blue')
    ax.scatter(transaxial_crystal_size[using_em], radial_resolutions[using_em], marker='x', color='tab:blue')

    ax.scatter(transaxial_crystal_size[~using_em], tangential_resolutions[~using_em], marker='o', color='none', edgecolors='tab:orange')
    ax.scatter(transaxial_crystal_size[using_em], tangential_resolutions[using_em], marker='x', color='tab:orange')

    ax.scatter(axial_crystal_size[~using_em], axial_resolutions[~using_em], marker='o', color='none', edgecolors='tab:green')
    ax.scatter(axial_crystal_size[using_em], axial_resolutions[using_em], marker='x', color='tab:green')

    # #
    # crystal_size_fbp = np.concatenate([transaxial_crystal_size[~using_em], transaxial_crystal_size[~using_em], axial_crystal_size[~using_em]])
    # resolution_fbp = np.concatenate([radial_resolutions[~using_em], tangential_resolutions[~using_em], axial_resolutions[~using_em]])
    # include = ~np.isnan(resolution_fbp) & (crystal_size_fbp < 40)
    # aa = np.polyfit(crystal_size_fbp[include], resolution_fbp[include], deg=1)
    # x = np.linspace(0, 8, 100)
    # ax.plot(x, aa[0] * x + aa[1])
    #
    # crystal_size_mlem = np.concatenate([transaxial_crystal_size[using_em], transaxial_crystal_size[using_em], axial_crystal_size[using_em]])
    # resolution_mlem = np.concatenate([radial_resolutions[using_em], tangential_resolutions[using_em], axial_resolutions[using_em]])
    # include_mlem = ~np.isnan(resolution_mlem) & (crystal_size_mlem < 40)
    # aa = np.polyfit(crystal_size_mlem[include_mlem], resolution_mlem[include_mlem], deg=1)
    # x = np.linspace(0, 8, 100)
    # ax.plot(x, aa[0] * x + aa[1])

    ax.scatter(np.nan, np.nan, marker='o', color='none', edgecolors='k', label='Filtered back-projection')
    ax.scatter(np.nan, np.nan, marker='x', color='k', label='Iterative reconstruction')

    b1 = ax.bar(np.nan, np.nan, color='tab:blue')
    b2 = ax.bar(np.nan, np.nan, color='tab:orange')
    b3 = ax.bar(np.nan, np.nan, color='tab:green')

    # ax.scatter(axial_crystal_size, axial_resolutions)
    ax.plot([0, limit], [0, limit], linestyle='--', color='k')
    ax.plot([0, limit], [0, limit / 2], linestyle='--', color='k')
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect(1)
    ax.set_xlabel('Crystal size [mm]')
    ax.set_ylabel('FWHM resolution [mm]')
    ax.text(4.4, 4.4, 'FWHM resolution = Crystal size', rotation=45)
    ax.text(3, 3 / 2, 'FWHM resolution = (Crystal size) / 2', rotation=np.arctan(1/2) / (2 * np.pi) * 360)

    legend = ax.legend(loc='upper left', frameon=False)
    ax.legend([b1, b2, b3], ['Radial', 'Tangential', 'Axial'], loc='lower right', frameon=False)
    ax.add_artist(legend)

    # for ii in range(scanner_names.size):
    #     ax.text(crystal_size[ii], radial_resolutions[ii], scanner_names[ii])

    plt.show()

    # scanner_specs

    return 0


def get_scanner_specs():
    columns = ['PET Name (company)', 'Type', 'Number of layers', 'Scintillator', 'Crystal Size transaxial (mm)', 'Crystal Size axial (mm)', 'Crystal Size depth (mm)', 'Sensor', 'aFOV (mm)', 'tFOV (mm)', 'NEMA standard']
    rows = [
        ['CareMiBrain (Oncovision)', 'Brain PET', 1, 'LYSO', 50, 50, 12, 'SiPM', 154, 240, [2008, 2012]],
        ['BrainPET-4layers-MPPC-DOI', 'Brain PET', 4, 'LYSO', 1.2, 1.2, [3, 4, 5, 8], 'MPPC', 201.6, 330, [2008, 2012]],
        ['NeuroPET', 'Brain PET/CT', 1, 'LYSO:Ce', 2.3, 2.3, 10, 'SiPM', 220, 250, [2008, 2012]],
        ['Human Brain Insert (Siemens)', 'Brain PET Insert', 1, 'LSO', 2.5, 2.5, 20, 'APD', 191, 320, 2007],
        ['G-PET', 'Brain PET', 1, 'GSO', 4, 4, 10, 'PMT', 256, 300, [1994, 2001]],
        ['ECAT HRRT', 'Brain PET', 2, 'LSO/LYSO', 2, 2, 10, 'PMT', 230, 320, 2001],
        ['jPET-D4', 'Brain PET', 4, 'GSO', 2.9, 2.9, 7.5, 'PS-PMT', 312, 260, 2001],
        ['GAPD-PET', 'Brain PET', 1, 'LYSO', 3, 3, 20, 'GAPD', 60, 390, [2007, 2008]],
        ['PET-HAT', 'Brain PET', 2, 'GSO', 4.9, 5.9, [7, 8], 'PF-PMT', 48, 180, 2001],
        ['MB-PET', 'Brain PET', 1, 'LYSO:Ce', 1, 1, 10, None, 245, 310, 2008],
        ['MindView', 'Brain PET Insert', 1, 'LYSO', 50, 50, 20, 'SiPM', 154, 220, None],
        ['RF-penetrable PET insert', 'Brain PET Insert', 1, 'LYSO', 3.2, 3.2, 20, 'SiPM', 280, None, None],
        ['Rainbow VHD (PINGSENG)', 'Brain PET', 1, 'LYSO:Ce', 2.88, 2.88, 18, 'PMT', 119, 300, None],
        ['HelmetPET', 'Helmet brain PET', 1, 'LYSO:Ce',  1.5, 1.5, 10, 'MPPC', 48, 185, None],
        ['SBPET', 'Spherical brain PET', 1, 'Liquid Xenon', 32, 50, 100, None, 250, None, None],
        ['Helmet Jaw PET', 'Helmet-Jaw PET', 0, None, 3, 3, 3, None, None, None, None],
        ['Helmet-chin PET', 'Helmet-Chin PET', 4, 'GSO', 2.8, 2.8, 7.5, None, None, None, None],
        ['Neuro-PET', 'Brain PET', 1, 'LYSO', 3, 3, 20, 'SiPM', 60, None, None],
        ['Celestion (Toshiba)', ' PET/CT', 1, 'LYSO', 4, 4, 4, 'PMT', 196, 700, 2012],
        ['Biograph mCT flow (Siemens)', 'PET/CT', 1, 'LSO', 4, 4, 20, 'PMT', 221, 700, 2012],
        ['Biograph mCT (Siemens)', 'PET/CT', 1, 'LSO', 4, 4, 20, 'PMT', 221, 700, 2012],
        ['Biograph mMR (Siemens)', 'PET/MR', 1, 'LSO', 4, 4, 20, 'PMT', 258, 588, 2007],
        ['Vereos (Philips)', 'PET/CT', 1, 'LYSO', 4, 4, 19, 'DPC', 164, 764, 2012],
        ['Ingenuity TF (Philips)', 'PET/CT', 1, 'LYSO', 4, 4, 22, 'PMT', 180, [256, 576, 676], 2007],
        ['Ingenuity PET/MR (Philips)', 'PET/MR', 1, 'LYSO', 4, 4, 22, 'PMT', 180, 675, 2007],
        ['Geminity TF (Philips)', 'PET/CT', 1, 'LYSO', 4, 4, 22, 'PMT', 180, 675, 2007],
        ['SIGNA PET/MR (GE)', 'PET/MR', 1, 'LBS', 4, 5.3, 25, 'SiPM', 250, 600, 2012],
        ['Discovery MI (GE)', 'PET/CT', 1, 'LYSO', 4, 5.3, 25, 'SiPM', 200, 700, 2012],
        ['Discovery IQ (GE)', 'PET/CT', 1, 'BGO', 6.3, 6.3, 30, 'PMT', 200, 700, 2012]
    ]

    # print(len(columns))
    # print()
    # for ii in range(len(rows)):
    #     print(len(rows[ii]))

    scanner_specs = DataFrame(rows, columns=columns)

    return scanner_specs


def get_scanner_resolutions():
    columns = ['PET Name (company)', 'Algorithm', 'Isotope', 'FWHM radial (mm)', 'FWHM tangential (mm)', 'FWHM axial (mm)', 'FWTM radial (mm)', 'FWTM tangential (mm)', 'FWTM axial (mm)']
    rows_10 = [
        ['Celestion (Toshiba)', 'SSRB+FBP', '18-F', 4.5, 4.7, 4.4, 5.0, 5.1, 5.1],
        ['Biograph mCT flow (Siemens)', 'FORE+FBP', '18-F', 4.33, 4.33, 4.25, 8.60, 8.60, 8.55],
        ['Biograph mCT (Siemens)', 'FORE+FBP', '18-F', 5.0, 5.0, 6.4, 10.8, 10.8, 11.8],
        ['Biograph mMR (Siemens)', 'FORE+FBP', '18-F', 4.0, 4.0, 4.1, 8.0, 8.0, 8.2],
        ['Vereos (Philips)', '3DFRP', '18-F', 3.99, 3.99, 3.99, 8.29, None, None],
        ['Ingenuity TF (Philips)', '3DFRP', '18-F', 4.84, 4.84, 4.73, 9.79, 9.79, 9.67],
        ['Ingenuity PET/MR (Philips)', '3DFRP', '18-F', 4.7, 4.7, 4.6, 9.4, 9.4, 9.5],
        ['Geminity TF (Philips)', None, '18-F', 5.06, 4.84, 4.73, 9.7, 9.7, 9.6],
        ['SIGNA PET/MR (GE)', 'FBP', '18-F', 4.4, 4.10, 5.34, None, None, None],
        ['Discovery MI (GE)', 'FBP', '18-F', 4.02, 3.97, 4.39, 8.52, 8.19, 10.12],
        ['Discovery IQ (GE)', 'OSEM (VPHD)', '18-F', 4.2, 4.7, 4.8, 9.5, 9.8, 11.2],
        ['CareMiBrain (Oncovision)', 'SSRB+2DFBP', '22-Na', 1.72, 1.66, 1.71, 3.13, 3.02, 3.11],
        ['CareMiBrain (Oncovision)', 'SSRB+2DFBP', '18-F', 2.34, 1.93, 1.94, 4.27, 5.20, 2.51],
        ['BrainPET-4layers-MPPC-DOI', '2DFBP', '22-Na', 1.95, 1.95, 1.95, None, None, None],
        ['NeuroPET', 'FBP', '22-Na', 3.2, 3.2, 3.5, 6.0, 6.0, 6.8],
        ['Human Brain Insert (Siemens)', 'OP-3DOSEM', '18-F', 1.8, 2.9, 2.7, 5.8, 7.0, 11.0],
        ['G-PET', '3D-FRP', None, 4.2, 4.2, 5.2, 10.0, 10.0, 8.2],
        ['ECAT HRRT', '2DFBP', '18-F', 2.6, 2.7, 3.0, None, None, None],
        ['jPET-D4', 'SSRB+2DFBP', '18-F', 3.1, 3.1, 3.1, None, None, None],
        ['GAPD-PET', None, '22-Na', 3.0, 3.0, None, None, None, None],
        ['PET-HAT', 'SSRB+2DFBP', '22-Na', 4.3, 4.3, None, None, None, None],
        ['MB-PET', 'MLEM', '22-Na', 1.02, 1.21, 1.27, None, None, None]
    ]

    # ['PET-HAT', 'SSRB+2DFBP', '22-Na', 4.0, 4.0, None, None, None, None],

    # print(len(columns))
    # print()
    # for ii in range(len(rows_10)):
    #     print(len(rows_10[ii]))

    rows_100 = [
        ['Celestion (Toshiba)', 'SSRB+FBP', '18-F', 4.6, 4.8, 4.6, 5.4, 5.2, 5.1],
        ['Biograph mCT flow (Siemens)', 'FORE+FBP', '18-F', 5.16, 4.72, 5.85, 9.30, 9.68, 11.06],
        ['Biograph mCT (Siemens)', 'FORE+FBP', '18-F', 4.9, 4.9, 5.7, 9.3, 9.3, 10.7],
        ['Biograph mMR (Siemens)', 'FORE+FBP', '18-F', 4.4, 4.4, 4.4, 8.3, 8.3, 8.8],
        ['Vereos (Philips)', '3DFRP', '18-F', None, None, None, None, None, None],
        ['Ingenuity TF (Philips)', '3DFRP', '18-F', 5.25, 5.01, 5.23, 10.55, 10.08, 10.48],
        ['Ingenuity PET/MR (Philips)', '3DFRP', '18-F', 5.0, 5.3, 5.0, 9.9, 10.5, 9.7],
        ['Geminity TF (Philips)', None, '18-F', 5.03, 4.89, 5.2, 10.3, 10.2, 9.6],
        ['SIGNA PET/MR (GE)', 'FBP', '18-F', 5.78, 4.44, 6.74, None, None, None],
        ['Discovery MI (GE)', 'FBP', '18-F', 5.28, 4.23, 5.63, 9.95, 8.83, 11.80],
        ['Discovery IQ (GE)', 'OSEM (VPHD)', '18-F', 5.6, 5.1, 4.8, 11.4, 10.2, 11.1],
        ['CareMiBrain (Oncovision)', 'SSRB+2DFBP', '22-Na', 2.65, 2.20, 1.74, 5.90, 6.90, 4.80],
        ['CareMiBrain (Oncovision)', 'SSRB+2DFBP', '18-F', 4.26, 3.51, 3.54, 7.80, 9.40, 4.57],
        ['BrainPET-4layers-MPPC-DOI', '2DFBP', '22-Na', 1.95, 1.95, 1.95, None, None, None],
        ['NeuroPET', 'FBP', '22-Na', 5.2, 3.1, 4.0, 6.8, 4.8, 6.2],
        ['Human Brain Insert (Siemens)', 'OP-3DOSEM', '18-F', 3.6, 6.0, 4.4, 5.7, 11.5, 9.5],
        ['G-PET', '3D-FRP', None, 5.0, 5.0, 6.0, 12.2, 12.2, 10.2],
        ['ECAT HRRT', '2DFBP', '18-F', 3.0, 3.1, 5.1, None, None, None],
        ['jPET-D4', 'SSRB+2DFBP', '18-F', 3.7, 3.5, 3.1, None, None, None],
        ['GAPD-PET', None, '22-Na', 4.6, 3.3, None, None, None, None],
        ['PET-HAT', 'SSRB+2DFBP', '22-Na', 4.2, 4.2, None, None, None, None],
        ['MB-PET', 'MLEM', '22-Na', 1.28, 1.41, 2.05, None, None, None]
    ]

    # print(len(columns))
    # print()
    # for ii in range(len(rows_100)):
    #     print(len(rows_100[ii]))

    scanner_resolutions_10 = DataFrame(rows_10, columns=columns)
    scanner_resolutions_100 = DataFrame(rows_100, columns=columns)

    return scanner_resolutions_10, scanner_resolutions_100


if __name__ == "__main__":
    main()
