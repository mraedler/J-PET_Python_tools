"""

"""
# Python libraries
import sys
import numpy as np
from scipy.integrate import cumulative_simpson
from matplotlib import pyplot as plt

# Auxiliary functions
from theoretical_expectation_inside_outside import load_thnd


def main():
    output_dir = '/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output'

    simulation_dir = '/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48'

    _, _, d_min_tbtb = load_thnd(output_dir + simulation_dir + '/TBTB_d_min_plus_range.root')
    _, _, d_min_tbbi = load_thnd(output_dir + simulation_dir + '/TBBI_d_min_plus_range.root')
    bin_edges, bin_centers, d_min_bibi = load_thnd(output_dir + simulation_dir + '/BIBI_d_min_plus_range.root')

    d_min_tbtb /= np.trapezoid(d_min_tbtb, x=bin_centers)
    d_min_tbbi /= np.trapezoid(d_min_tbbi, x=bin_centers)
    d_min_bibi /= np.trapezoid(d_min_bibi, x=bin_centers)

    # simulation_dir = '/Derenzo_400_ps_4_18_mm_non_collinearity/2026-02-22_12-10-48'
    simulation_dir = '/Derenzo_400_ps_4_18_mm_non_collinearity_corrected/2026-04-15_16-02-07'

    _, _, d_min_nc_tbtb = load_thnd(output_dir + simulation_dir + '/TBTB_d_min.root')
    _, _, d_min_nc_tbbi = load_thnd(output_dir + simulation_dir + '/TBBI_d_min.root')
    bin_edges, bin_centers, d_min_nc_bibi = load_thnd(output_dir + simulation_dir + '/BIBI_d_min.root')

    d_min_nc_tbtb /= np.trapezoid(d_min_nc_tbtb, x=bin_centers)
    d_min_nc_tbbi /= np.trapezoid(d_min_nc_tbbi, x=bin_centers)
    d_min_nc_bibi /= np.trapezoid(d_min_nc_bibi, x=bin_centers)

    mu_nc_tbtb = np.trapezoid(d_min_nc_tbtb * bin_centers, x=bin_centers)
    mu_nc_tbbi = np.trapezoid(d_min_nc_tbbi * bin_centers, x=bin_centers)
    mu_nc_bibi = np.trapezoid(d_min_nc_bibi * bin_centers, x=bin_centers)

    sigma_nc_tbtb = np.sqrt(np.trapezoid(d_min_nc_tbtb * (bin_centers - mu_nc_tbtb) ** 2, x=bin_centers))
    sigma_nc_tbbi = np.sqrt(np.trapezoid(d_min_nc_tbbi * (bin_centers - mu_nc_tbbi) ** 2, x=bin_centers))
    sigma_nc_bibi = np.sqrt(np.trapezoid(d_min_nc_bibi * (bin_centers - mu_nc_bibi) ** 2, x=bin_centers))

    print()
    print(sigma_nc_tbtb)
    print(sigma_nc_tbbi)
    print(sigma_nc_bibi)

    simulation_dir = '/Derenzo_400_ps_4_18_mm_phantom_F18/2026-05-05_10-34-16'
    _, _, d_min_f18_tbtb = load_thnd(output_dir + simulation_dir + '/TBTB_d_min.root')
    _, _, d_min_f18_tbbi = load_thnd(output_dir + simulation_dir + '/TBBI_d_min.root')
    bin_edges, bin_centers, d_min_f18_bibi = load_thnd(output_dir + simulation_dir + '/BIBI_d_min.root')

    d_min_f18_tbtb /= np.trapezoid(d_min_f18_tbtb, x=bin_centers)
    d_min_f18_tbbi /= np.trapezoid(d_min_f18_tbbi, x=bin_centers)
    d_min_f18_bibi /= np.trapezoid(d_min_f18_bibi, x=bin_centers)

    mu_f18_tbtb = np.trapezoid(d_min_f18_tbtb * bin_centers, x=bin_centers)
    mu_f18_tbbi = np.trapezoid(d_min_f18_tbbi * bin_centers, x=bin_centers)
    mu_f18_bibi = np.trapezoid(d_min_f18_bibi * bin_centers, x=bin_centers)

    sigma_f18_tbtb = np.sqrt(np.trapezoid(d_min_f18_tbtb * (bin_centers - mu_f18_tbtb) ** 2, x=bin_centers))
    sigma_f18_tbbi = np.sqrt(np.trapezoid(d_min_f18_tbbi * (bin_centers - mu_f18_tbbi) ** 2, x=bin_centers))
    sigma_f18_bibi = np.sqrt(np.trapezoid(d_min_f18_bibi * (bin_centers - mu_f18_bibi) ** 2, x=bin_centers))

    print()
    print(sigma_f18_tbtb)
    print(sigma_f18_tbbi)
    print(sigma_f18_bibi)

    simulation_dir = '/Derenzo_400_ps_4_18_mm_phantom_F18_non_collinearity/2026-05-07_09-22-19'
    _, _, d_min_f18_nc_tbtb = load_thnd(output_dir + simulation_dir + '/TBTB_d_min.root')
    _, _, d_min_f18_nc_tbbi = load_thnd(output_dir + simulation_dir + '/TBBI_d_min.root')
    bin_edges, bin_centers, d_min_f18_nc_bibi = load_thnd(output_dir + simulation_dir + '/BIBI_d_min.root')

    d_min_f18_nc_tbtb /= np.trapezoid(d_min_f18_nc_tbtb, x=bin_centers)
    d_min_f18_nc_tbbi /= np.trapezoid(d_min_f18_nc_tbbi, x=bin_centers)
    d_min_f18_nc_bibi /= np.trapezoid(d_min_f18_nc_bibi, x=bin_centers)

    mu_f18_nc_tbtb = np.trapezoid(d_min_f18_nc_tbtb * bin_centers, x=bin_centers)
    mu_f18_nc_tbbi = np.trapezoid(d_min_f18_nc_tbbi * bin_centers, x=bin_centers)
    mu_f18_nc_bibi = np.trapezoid(d_min_f18_nc_bibi * bin_centers, x=bin_centers)

    sigma_f18_nc_tbtb = np.sqrt(np.trapezoid(d_min_f18_nc_tbtb * (bin_centers - mu_f18_nc_tbtb) ** 2, x=bin_centers))
    sigma_f18_nc_tbbi = np.sqrt(np.trapezoid(d_min_f18_nc_tbbi * (bin_centers - mu_f18_nc_tbbi) ** 2, x=bin_centers))
    sigma_f18_nc_bibi = np.sqrt(np.trapezoid(d_min_f18_nc_bibi * (bin_centers - mu_f18_nc_bibi) ** 2, x=bin_centers))

    print()
    print(sigma_f18_nc_tbtb)
    print(sigma_f18_nc_tbbi)
    print(sigma_f18_nc_bibi)

    print()
    print(np.sqrt(sigma_nc_tbtb ** 2 + sigma_f18_tbtb ** 2))
    print(np.sqrt(sigma_nc_tbbi ** 2 + sigma_f18_tbbi ** 2))
    print(np.sqrt(sigma_nc_bibi ** 2 + sigma_f18_bibi ** 2))


    # xxx = np.linspace(-5, 5, 10000)
    # bb = cumulative_simpson(positron_range_distribution(xxx), x=xxx, initial=0)
    # huh, _ = np.histogram(np.interp(np.random.rand(1000000), bb, xxx), bins=bin_edges, density=True)
    # huh2, _ = np.histogram(positron_range_sampling(1000000), bins=bin_edges, density=True)

    fig, ax = plt.subplots()
    # ax.stairs(d_min_nc_tbtb, edges=bin_edges, linestyle='-', color='tab:orange')
    # ax.stairs(d_min_nc_tbbi, edges=bin_edges, linestyle='-', color='tab:green')
    # ax.stairs(d_min_nc_bibi, edges=bin_edges, linestyle='-', color='tab:red')

    ax.stairs(d_min_tbtb, edges=bin_edges, linestyle='-', color='tab:orange')
    ax.stairs(d_min_tbbi, edges=bin_edges, linestyle='-', color='tab:green')
    ax.stairs(d_min_bibi, edges=bin_edges, linestyle='-', color='tab:red')

    ax.stairs(d_min_f18_tbtb, edges=bin_edges, linestyle=':', color='tab:orange')
    ax.stairs(d_min_f18_tbbi, edges=bin_edges, linestyle=':', color='tab:green')
    ax.stairs(d_min_f18_bibi, edges=bin_edges, linestyle=':', color='tab:red')

    # ax.stairs(d_min_f18_nc_tbtb, edges=bin_edges, linestyle='--', color='tab:orange')
    # ax.stairs(d_min_f18_nc_tbbi, edges=bin_edges, linestyle='--', color='tab:green')
    # ax.stairs(d_min_f18_nc_bibi, edges=bin_edges, linestyle='--', color='tab:red')

    # abc = np.zeros(bin_centers.size)
    #
    # for ii in range(bin_edges.size - 1):
    #     xx = np.linspace(bin_edges[ii], bin_edges[ii + 1], 1000)
    #     abc[ii] = np.trapezoid(positron_range_distribution(xx), x=xx)
    #
    # abc *= 2 / (bin_edges[1] - bin_edges[0])
    #
    # print(np.sum(abc) * (bin_edges[1] - bin_edges[0]))
    # print(np.sum(d_min_tbtb) * (bin_edges[1] - bin_edges[0]))
    #
    # ax.plot(bin_centers, abc, 'x')
    # ax.plot(bin_centers, huh, '*')
    # ax.plot(bin_centers, huh2, '.')

    plt.show()

    return 0


def positron_range_distribution(x):
    c = 0.516
    k_1 = 37.9  # [1/mm]
    k_2 = 3.10  # [1/mm]

    return 1 / 2 / (c / k_1 + (1 - c) / k_2) * (c * np.exp(-k_1 * np.abs(x)) + (1 - c) * np.exp(-k_2 * np.abs(x)))


def positron_range_sampling(n):
    c = 0.516
    k_1 = 37.9  # [1/mm]
    k_2 = 3.10  # [1/mm]

    tau_1 = 1. / k_1
    tau_2 = 1. / k_2

    w_1 = c / k_1 / (c / k_1 + (1 - c) / k_2)
    # w_2 = (1 - c) / k_2 / (c / k_1 + (1 - c) / k_2);  # w_2 = 1 - w_1

    samples = []

    for _ in range(n):
        sign = np.random.choice([-1, 1])

        if (np.random.rand() < w_1):
            samples.append(np.random.exponential(tau_1) * sign)
        else:
            samples.append(np.random.exponential(tau_2) * sign)

    return np.array(samples)


if __name__ == "__main__":
    main()
