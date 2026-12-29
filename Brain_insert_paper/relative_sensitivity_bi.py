"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    #
    d_1 = 2 * 30  # [mm]
    d_2 = np.linspace(0, 60, 100)  # [mm]

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    ax.plot(100 * d_2 / 60, 100 * p_2(d_2) / p_2(d_1), linewidth=2, color='k')
    ax.plot(100 * 2 * 18 / 60, 100 * 0.462, marker='x', markersize=10, color='tab:red')
    ax.plot([60, 60], [0, 100 * 0.462], linewidth=2, linestyle='--', color='tab:red')
    ax.plot([0, 60], [100 * 0.462, 100 * 0.462], linewidth=2, linestyle='--', color='tab:red')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid()
    ax.set_ylabel(r'Relative BI-BI sensitivity [%]')
    ax.set_xlabel(r'Relative BI-BI scintillator depth [%]')
    # ax.legend()
    plt.show()
    return 0


def p_1(d):
    return 1 - np.exp(-0.00965 * d)


def p_2(d):
    return p_1(d) ** 2


if __name__ == '__main__':
    main()
