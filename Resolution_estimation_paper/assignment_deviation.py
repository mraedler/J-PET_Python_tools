"""

"""
# Python libraries
import sys
import numpy as np
from scipy.optimize import curve_fit, fmin, minimize
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt

# Auxiliary functions
from Brain_insert_paper.load_root_hist import load_thnd
from CASToR.vis import vis_3d


def main():
    # bin_edges_ge, bin_centers_ge, d_ge \
    #     = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_depth_2/'
    #                 '2026-06-15_09-39-01_2/TBTB_lateral_deviation.root')

    # bin_edges_ge, bin_centers_ge, d_ge \
    #     = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/'
    #                 '2026-07-31_09-19-31/TBTB_lateral_deviation.root')
    bin_edges_ge, bin_centers_ge, d_ge1 \
        = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/'
                    '2026-07-31_09-19-31/TBTB_lateral_deviation1.root')
    bin_edges_ge, bin_centers_ge, d_ge2 \
        = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo/'
                    '2026-07-31_09-19-31/TBTB_lateral_deviation2.root')
    d_ge = d_ge1 + d_ge2

    # bin_edges_siemens, bin_centers_siemens, d_siemens \
    #     = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_phantom/'
    #                 '2026-08-31_14-44-31/TBTB_lateral_deviation.root')
    bin_edges_siemens, bin_centers_siemens, d_siemens1 \
        = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_phantom/'
                    '2026-08-31_14-44-31/TBTB_lateral_deviation1.root')
    bin_edges_siemens, bin_centers_siemens, d_siemens2 \
        = load_thnd('/home/martin/J-PET/Gate_Multi-detector_Post-processing/cmake-build-default/Output/Derenzo_phantom/'
                    '2026-08-31_14-44-31/TBTB_lateral_deviation2.root')
    d_siemens = d_siemens1 + d_siemens2

    # d_ge[np.abs(bin_centers_ge) > 2] = 0
    # d_siemens[np.abs(bin_centers_siemens) > 2] = 0

    # p = .20
    # p = .64
    # p = .69
    p = .75
    p_lower = (1 - p) / 2
    p_upper = 1 - p_lower

    eta_ge = d_ge / np.trapezoid(d_ge, x=bin_centers_ge)
    f_edge_ge, f_center_ge = get_f(bin_centers_ge, eta_ge)
    cdf_center_ge, cdf_lower_ge, cdf_upper_ge, fwhm_lower_ge, fwhm_upper_ge = estimate_uncertainty(bin_centers_ge, f_center_ge, p_lower=p_lower, p_upper=p_upper)

    eta_siemens = d_siemens / np.trapezoid(d_siemens, x=bin_centers_siemens)
    f_edge_siemens, f_center_siemens = get_f(bin_centers_siemens, eta_siemens)
    cdf_center_siemens, cdf_lower_siemens, cdf_upper_siemens, fwhm_lower_siemens, fwhm_upper_siemens = estimate_uncertainty(bin_centers_siemens, f_center_siemens, p_lower=p_lower, p_upper=p_upper)

    # s2 = np.trapezoid(eta_tbtb * bin_centers ** 2, x=bin_centers)

    # nn = np.linspace(-2, 2, 100)
    # out = np.zeros(nn.shape)
    # for ii in range(nn.size):
    #     out[ii] = (np.trapezoid(eta_tbtb * np.sqrt(bin_centers ** 2 + s2) ** nn[ii], x=bin_centers) / 4 * 6) ** (1 / 1)
    #
    # fig, ax = plt.subplots()
    # ax.plot(nn, out)
    # ax.set_ylim(0, 4)
    # plt.show()

    # print(np.sqrt(np.trapezoid(f_center_ge * q_ge ** 2, x=q_ge) * 6))
    # print(np.sqrt(np.trapezoid(f_center_ge * q_ge ** 2, x=q_ge) * 6))

    alpha = 0.75
    print(((alpha + 1) / 2) ** (1 / (1 - alpha)) * (np.trapezoid(f_center_ge ** alpha, x=bin_centers_ge)) ** (1 / (1-alpha)))
    print(((alpha + 1) / 2) ** (1 / (1 - alpha)) * (np.trapezoid(f_center_siemens ** alpha, x=bin_centers_ge)) ** (1 / (1-alpha)))
    # sys.exit()

    n = np.linspace(-2, 2, 100)
    continuous_moments(bin_centers_ge, f_center_ge, n)


    moments_ge = np.zeros(n.shape)
    moments_siemens = np.zeros(n.shape)
    for ii in range(n.size):
        moments_ge[ii] = np.trapezoid(f_center_ge * np.abs(bin_centers_ge) ** n[ii], x=bin_centers_ge) ** (1 / n[ii])
        moments_siemens[ii] = np.trapezoid(f_center_siemens * np.abs(bin_centers_siemens) ** n[ii], x=bin_centers_siemens) ** (1 / n[ii])

    def cost_function(point):
        location = point[0]
        multiplier = point[1]
        return (np.interp(location, n, multiplier * moments_ge) - 2.60327) ** 2 + (np.interp(location, n, multiplier * moments_siemens) - 2.31676) ** 2

    point_opt = minimize(cost_function, np.array([2, 2]), bounds=((-0.7, 2), (0., 10)))
    print(point_opt)

    loc = point_opt.x[0]
    mlt = point_opt.x[1]

    fig, ax = plt.subplots()
    ax.plot(n, mlt * moments_ge, color='tab:blue')
    ax.plot(n, mlt * moments_siemens, color='tab:orange')
    ax.plot(loc+0.01, 2.60327, 'x', color='tab:blue')
    ax.errorbar(loc+0.01, 2.60327, yerr=0.53697, capsize=4, color='tab:blue')
    ax.plot(loc-0.01, 2.31676, 'x', color='tab:orange')
    ax.errorbar(loc-0.01, 2.31676, yerr=0.33843, capsize=4, color='tab:orange')
    plt.show()

    x_lim = [-6, 6]
    x_ticks = [-6, -4, -2, 0, 2, 4, 6]
    y_lim = [0., 0.4]
    y_ticks = [0, 0.1, 0.2, 0.3, 0.4]

    plt.rcParams.update({'font.size': 16})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5))
    ax0.stairs(eta_ge, edges=bin_edges_ge, color='tab:blue', label='GE Discovery MI')
    ax0.stairs(eta_siemens, edges=bin_edges_siemens, color='tab:blue', linestyle='--', label='Siemens Biograph 40 mCT')
    # ax0.plot([3.95 / 2, 3.95 / 2], y_lim, color='k', linestyle='--')
    # ax0.plot([-3.95 / 2, -3.95 / 2], y_lim, color='k', linestyle='--')
    ax0.set_xlim(x_lim)
    ax0.set_ylim(y_lim)
    ax0.set_xticks(x_ticks)
    ax0.set_yticks(y_ticks)
    ax0.tick_params(axis='y', colors='tab:blue')
    ax0.spines['left'].set_color('tab:blue')
    ax0.set_xlabel(r'$q$ [mm]')
    ax0.set_ylabel(r'Probability Density Function (PDF)', color='tab:blue')
    ax0.set_title('Edge distribution (obtained)')
    ax0.legend(loc='upper center', frameon=False)

    ax1.stairs(f_center_ge, edges=bin_edges_ge, color='tab:blue')
    ax1.stairs(f_center_siemens, edges=bin_edges_siemens, linestyle='--', color='tab:blue')

    ax1.plot([fwhm_lower_ge, fwhm_lower_ge], [0, np.max(f_center_ge) / 2], color='tab:blue', linestyle='-')
    ax1.plot([fwhm_lower_ge, fwhm_upper_ge], [np.max(f_center_ge) / 2, np.max(f_center_ge) / 2], color='tab:blue', linestyle='-')
    ax1.plot([fwhm_upper_ge, fwhm_upper_ge], [0, np.max(f_center_ge) / 2], color='tab:blue', linestyle='-')

    ax1.plot([fwhm_lower_siemens, fwhm_lower_siemens], [0, np.max(f_center_siemens) / 2], color='tab:blue', linestyle='--')
    ax1.plot([fwhm_lower_siemens, fwhm_upper_siemens], [np.max(f_center_siemens) / 2, np.max(f_center_siemens) / 2], color='tab:blue', linestyle='--')
    ax1.plot([fwhm_upper_siemens, fwhm_upper_siemens], [0, np.max(f_center_siemens) / 2], color='tab:blue', linestyle='--')
    ax1.set_xlim(x_lim)
    ax1.set_ylim(y_lim)
    ax1.set_xticks(x_ticks)
    ax1.set_yticks(y_ticks)
    ax1.set_yticklabels([])
    ax1.tick_params(axis='y', colors='tab:blue')
    ax1.set_xlabel(r'$q$ [mm]')
    ax1.set_title('Center distribution (estimated)')

    ax1_twin = ax1.twinx()
    ax1_twin.stairs(cdf_center_ge, edges=bin_edges_ge, color='tab:orange')
    ax1_twin.stairs(cdf_center_siemens, edges=bin_edges_siemens, linestyle='--', color='tab:orange')
    ax1_twin.plot([cdf_lower_ge, bin_edges_ge[-1]], [p_lower, p_lower], color='tab:orange')
    ax1_twin.plot([cdf_lower_ge, cdf_lower_ge], [0, p_lower], color='tab:orange')
    ax1_twin.plot([cdf_upper_ge, bin_edges_ge[-1]], [p_upper, p_upper], color='tab:orange')
    ax1_twin.plot([cdf_upper_ge, cdf_upper_ge], [0, p_upper], color='tab:orange')
    ax1_twin.plot([cdf_lower_siemens, bin_edges_siemens[-1]], [p_lower, p_lower], color='tab:orange', linestyle='--')
    ax1_twin.plot([cdf_lower_siemens, cdf_lower_siemens], [0, p_lower], color='tab:orange', linestyle='--')
    ax1_twin.plot([cdf_upper_siemens, bin_edges_siemens[-1]], [p_upper, p_upper], color='tab:orange', linestyle='--')
    ax1_twin.plot([cdf_upper_siemens, cdf_upper_siemens], [0, p_upper], color='tab:orange', linestyle='--')
    ax1_twin.set_ylim(0, 1)
    ax1_twin.set_yticks([0, p_lower, 0.5, p_upper, 1])
    ax1_twin.set_ylabel('Cumulative Distribution Function (CDF)', color='tab:orange')
    ax1_twin.spines['left'].set_color('tab:blue')
    ax1_twin.spines['right'].set_color('tab:orange')
    ax1_twin.tick_params(axis='y', colors='tab:orange')
    plt.show()


    # ax0.annotate('', xy=(-p_opt[0], 0.01),  xytext=(p_opt[0], 0.01),
    #              arrowprops=dict(arrowstyle='<->', linestyle='--', color='tab:blue'))
    # ax0.text(0., 0.01, '%1.2f mm' % (2 * p_opt[0]), ha='center', va='bottom', color='tab:blue')

    ax0.annotate('', xy=(-3.95 / 2, 0.195),  xytext=(3.95 / 2, 0.195),
                 arrowprops=dict(arrowstyle='<->', linestyle='--', color='k'))
    ax0.text(0., 0.195, '3.95 mm\ncrystal size', ha='center', va='center', color='k')

    ax1.annotate('', xy=(lower_edge, 0.01),  xytext=(upper_edge, 0.01),
                 arrowprops=dict(arrowstyle='<->', linestyle='-', color='tab:orange'))
    ax1.text(0., 0.01, '%1.2f mm' % (upper_edge - lower_edge), ha='center', va='bottom', color='tab:orange')

    ax1.annotate('', xy=(lower_intersection, 0.11),  xytext=(upper_intersection, 0.11),
                 arrowprops=dict(arrowstyle='<->', linestyle='-', color='tab:blue'))
    ax1.text(0., 0.11, '%1.2f mm' % (upper_intersection - lower_intersection), ha='center', va='bottom', color='tab:blue')

    plt.show()

    return 0


def get_f(bin_centers, eta):
    p_tilde = np.linspace(-1, 1, 101)

    # # n_q = 400
    # # q_centers = np.linspace(bin_centers[0], bin_centers[-1], n_q)
    # q_centers = bin_centers.copy()
    # q_hat = bin_centers.copy()
    # dq = q_centers[1] - q_centers[0]
    # #
    # # print(dq)
    # # print(bin_centers[1] - bin_centers[0])

    # q_edges = np.append(q_centers - dq / 2, q_centers[-1] + dq / 2)
    # q_hat = np.linspace(bin_centers[0], bin_centers[-1], n_q)

    # p_tilde_mesh, q_mesh, q_hat_mesh = np.meshgrid(p_tilde, q_centers, q_hat, indexing='ij')
    p_tilde_mesh, q_mesh, q_hat_mesh = np.meshgrid(p_tilde, bin_centers, bin_centers, indexing='ij')
    # q_hat_mesh, q_mesh, p_tilde_mesh = np.meshgrid(q_hat, q_centers, p_tilde, indexing='ij')

    # integrand = 2 * (np.interp(q_mesh + (1 - p_tilde_mesh) * q_hat_mesh, bin_centers, eta) *
    #                  np.interp(q_mesh - (1 + p_tilde_mesh) * q_hat_mesh, bin_centers, eta))

    integrand = 2 * (np.interp(q_mesh + (1 - p_tilde_mesh) * q_hat_mesh, bin_centers, eta, left=0.0, right=0.0) *
                     np.interp(q_mesh - (1 + p_tilde_mesh) * q_hat_mesh, bin_centers, eta, left=0.0, right=0.0))
    # vis_3d(integrand, axis=0)

    f = np.trapezoid(integrand, x=bin_centers, axis=-1)

    # fig, ax = plt.subplots()
    # for y, c in zip(f, plt.cm.viridis(np.linspace(0, 1, p_tilde.size))):
    #     ax.plot(q_centers, y, linestyle='--', color=c)
    # # ax.imshow(f.T, origin='lower')
    # # ax.set_aspect('auto')
    # plt.show()

    f_edge = f.T[:, p_tilde == -1.].flatten()
    f_center = f.T[:, p_tilde == 0.].flatten()

    # print(np.trapezoid(f_edge, x=q_centers))
    # print(np.trapezoid(f_center, x=q_centers))

    return f_edge, f_center


def estimate_uncertainty(q, f1d, p_lower=.125, p_upper=.875):
    f1d_cdf = cumulative_trapezoid(f1d, x=q, initial=0)
    cdf_lower = np.interp(p_lower, f1d_cdf, q)
    cdf_upper = np.interp(p_upper, f1d_cdf, q)
    p_inside = p_upper - p_lower
    f = 2 * (1 - np.sqrt(1 - p_inside))
    print('CDF-based: %1.2f' % ((cdf_upper - cdf_lower) * f))

    idx_max = np.argmax(f1d)
    fwhm_lower = np.interp(f1d[idx_max] / 2, f1d[:idx_max+1], q[:idx_max+1])
    fwhm_upper = np.interp(f1d[idx_max] / 2, np.flip(f1d[idx_max:]), np.flip(q[idx_max:]))
    print('FWHM:      %1.2f' % (fwhm_upper - fwhm_lower))

    return f1d_cdf, cdf_lower, cdf_upper, fwhm_lower, fwhm_upper


def continuous_moments(x, y, n):

    y_normalized = y / np.trapezoid(y, x)

    mu = np.trapezoid(y_normalized * x, x)
    print(mu)

    fig, ax = plt.subplots()
    # ax.plot(x, y)
    # ax.plot(x, np.log(np.abs(x - mu)))
    ax.plot(x, y * np.log(np.abs(x - mu)))
    plt.show()

    return 0


if __name__ == "__main__":
    main()
