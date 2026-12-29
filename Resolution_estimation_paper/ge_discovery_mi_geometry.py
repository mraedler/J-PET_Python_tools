"""
GE Discovery MI geometry in GATE
"""
# Python libraries
import sys
import matplotlib.pyplot as plt
import numpy as np

# Auxiliary functions
from geometry_tools import (uniform_spacing, repeat_rectangles, add_horizontal_dimensions, add_vertical_dimensions,
                            add_small_horizontal_dimensions, add_small_vertical_dimensions)


def main():

    angles = (uniform_spacing(34) + (34-1) / 2) / 34 * 2 * np.pi
    # print(angles / (2 * np.pi) * 360)

    r = 368. - 25./2
    h = 64.5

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

    repeat_rectangles(ax, [200, 64.5], [0, 0], [1, 3], [0, 64.5 + d], colors['blue'], 'none')
    repeat_rectangles(ax, [47.84, 64.5], [0, 0], [4, 1], [50.64, 0], colors['cyan'], 'none')
    repeat_rectangles(ax, [47.84, 15.9], [25.32, 0], [1, 4], [0, 16.125], colors['green'], 'none')
    repeat_rectangles(ax, [5.3, 3.95], [25.32, 8.0625], [9, 4], [5.3155, 3.975], colors['magenta'], 'none')
    # repeat_rectangles(ax, [5.3, 3.95], [25.32, 8.0625], [1, 1], [0, 0], 'none', 'red')
    repeat_rectangles(ax, [5.3, 3.95], [41.2665, 10.05], [1, 1], [0, 0], 'none', colors['red'])

    ax.bar(np.nan, np.nan, facecolor='none', edgecolor=colors['blue'], label='rsector\n(×34)')
    ax.bar(np.nan, np.nan, facecolor='none', edgecolor=colors['cyan'], label='module\n(×4)')
    ax.bar(np.nan, np.nan, facecolor='none', edgecolor=colors['green'], label='submodule\n(×4)')
    ax.bar(np.nan, np.nan, facecolor='none', edgecolor=colors['magenta'], label='crystal\n(×9×4)')
    ax.bar(np.nan, np.nan, facecolor='red', edgecolor='none', label='layer0\n(×1)')

    # ax.annotate('', xy=(-3.95 / 2, 0.195),  xytext=(3.95 / 2, 0.195),
    #              arrowprops=dict(arrowstyle='<->', linestyle='--', color='k'))
    # ax.text(0., 0.195, '3.95 mm\ncrystal size', ha='center', va='center', color='k')

    add_horizontal_dimensions(ax, -100, 100, -42, color=colors['blue'])
    add_vertical_dimensions(ax, -75.96 - 47.84 / 4, -64.5/2, 64.5/2, color=colors['blue'])
    add_small_vertical_dimensions(ax, -75.96, -64.5/2-d, -64.5/2, color=colors['blue'])

    add_horizontal_dimensions(ax, -25.32 - 47.84/2, -25.32 + 47.84/2, 64.5/4, color=colors['cyan'])
    add_small_horizontal_dimensions(ax, -100 + 47.84, -100 + 50.64, 0, color=colors['cyan'])

    add_small_vertical_dimensions(ax, 25.32 - 47.84/4, -24.1875 - 15.9 / 2, -24.1875 + 15.9 / 2, color=colors['green'])
    add_small_vertical_dimensions(ax, 25.32, -24.1875 + 15.9 / 2, -8.0625 - 15.9 / 2, color=colors['green'])

    add_small_vertical_dimensions(ax, 35.951, 2.1 - 3.95 / 2, 2.1 + 3.95 / 2, color=colors['magenta'])
    add_small_vertical_dimensions(ax, 46.582, 2.1 + 3.95 / 2, 6.075 - 3.95 / 2 , color=colors['magenta'])

    add_small_horizontal_dimensions(ax, 46.582 - 5.3/2, 46.582 + 5.3/2, 14.025, color=colors['magenta'])
    add_small_horizontal_dimensions(ax, 9.3735 + 5.3/2, 14.689 - 5.3/2, 14.025, color=colors['magenta'])

    ax.set_xlim(-110, 110)
    ax.set_ylim(-50, 50)
    ax.set_aspect(1)
    ax.set_xlabel(r'$z$ [mm]')
    ax.set_ylabel(r'$y$ [mm]')
    ax.legend(loc='upper center', ncols=5)

    plt.show()

    return 0


if __name__ == "__main__":
    main()
