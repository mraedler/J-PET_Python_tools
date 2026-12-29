"""
Siemens Biograph 40 mCT geometry in GATE
"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt

# Auxiliary functions
from geometry_tools import (uniform_spacing, repeat_rectangles, add_horizontal_dimensions, add_vertical_dimensions,
                            add_small_horizontal_dimensions, add_small_vertical_dimensions)


def main():
    n_rep = 48
    angles = ((uniform_spacing(n_rep) + (n_rep-1) / 2) / n_rep - 4.28572 / 360) * 2 * np.pi
    # print(angles / (2 * np.pi) * 360)

    r = 438. - 20./2
    h = 52.0

    x_centers = np.cos(angles) * r
    y_centers = np.sin(angles) * r

    x_lower_edge = x_centers + h / 2 * np.sin(angles)
    x_upper_edge = x_centers - h / 2 * np.sin(angles)

    y_lower_edge = y_centers - h / 2 * np.cos(angles)
    y_upper_edge = y_centers + h / 2 * np.cos(angles)

    # fig, ax = plt.subplots()
    # ax.plot(np.vstack([np.zeros(x_centers.shape), x_centers]), np.vstack([np.zeros(x_centers.shape), y_centers]), color='k')
    # ax.plot(np.vstack([x_lower_edge, x_upper_edge]), np.vstack([y_lower_edge, y_upper_edge]), color='gray')
    # ax.plot(x_lower_edge, y_lower_edge, 'x')
    # ax.plot(x_upper_edge, y_upper_edge, 'x')
    # plt.show()

    d = np.sqrt((x_lower_edge[1] - x_upper_edge[0]) ** 2 + (y_lower_edge[1] - y_upper_edge[0]) ** 2)
    # print(d)

    v = 219 / 255

    colors = {
        "red": (v, 0, 0),
        "green": (0, v, 0),
        "blue": (0, 0, v),
        "cyan": (0, v, v),
        "magenta": (v, 0, v),
        "yellow": (v, v, 0),
        "white": (v, v, 1),
        "black": (0, 0, 0),
        "gray": (0.5, 0.5, 0.5),
    }

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(14, 7))

    repeat_rectangles(ax, [52, 52], [0, 0], [4, 3], [56, 52 + d], colors['blue'], 'none')
    repeat_rectangles(ax, [3.98, 3.98], [28, 0], [13, 13], [4, 4], colors['red'], colors['red'] + (0.25,))

    ax.bar(np.nan, np.nan, facecolor='none', edgecolor=colors['blue'], label='block\n(×4×48)')
    ax.bar(np.nan, np.nan, facecolor=colors['red'] + (0.25,), edgecolor=colors['red'], label='crystal\n(×13×13)')

    add_horizontal_dimensions(ax, -52-2, -2, 13, color=colors['blue'])
    add_small_horizontal_dimensions(ax, -58, -54, 0, color=colors['blue'])

    add_vertical_dimensions(ax, -97, -52./2, 52./2, color=colors['blue'])
    add_small_vertical_dimensions(ax, -84, -52/2-d, -52/2, color=colors['blue'])

    add_small_horizontal_dimensions(ax, 52-3.98/2, 52+3.98/2, 24, color=colors['red'])
    add_small_horizontal_dimensions(ax, 4+3.98/2, 8-3.98/2, 24, color=colors['red'])

    add_small_vertical_dimensions(ax, 4, -24-3.98/2, -24+3.98/2, color=colors['red'])
    add_small_vertical_dimensions(ax, 12, -24+3.98/2, -20-3.98/2, color=colors['red'])


    # ax.set_xlim(-120, 120)
    ax.set_xlim(-115, 115)
    # ax.set_ylim(-40, 40)
    ax.set_ylim(-35, 35)
    ax.set_aspect(1)
    ax.set_xlabel(r'$z$ [mm]')
    ax.set_ylabel(r'$y$ [mm]')

    ax.legend(loc='lower center', ncols=2)

    plt.show()


    return 0


if __name__ == "__main__":
    main()
