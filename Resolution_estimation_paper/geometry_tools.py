"""
Functions for the geometry visualization
"""
import numpy as np
from matplotlib.patches import Rectangle


def repeat_rectangles(ax, size, shift, n_repeat, d_repeat, edge_color, face_color):
    c_0 = uniform_spacing(n_repeat[0]) * d_repeat[0] + shift[0]
    c_1 = uniform_spacing(n_repeat[1]) * d_repeat[1] + shift[1]

    print(c_0)
    print(c_1)

    if c_0.size > 6:
        print(c_0[1])

    # if c_1.size > 3:
    #     print(c_1[3])

    cm_0, cm_1 = np.meshgrid(c_0, c_1, indexing='ij')
    cm_0, cm_1 = cm_0.flatten(), cm_1.flatten()

    for ii in range(np.prod(n_repeat)):
        ax.add_patch(Rectangle((cm_0[ii] - size[0] / 2, cm_1[ii] - size[1] / 2),
                               size[0], size[1],
                               edgecolor=edge_color, facecolor=face_color))

    return 0


def uniform_spacing(n):
    return np.arange(n, dtype=float) - (n - 1) / 2


def add_horizontal_dimensions(ax, x_0, x_1, y, color=(0., 0., 0.)):
    ax.annotate('', xy=(x_0, y),  xytext=(x_1, y), arrowprops=dict(arrowstyle='<->', linestyle='--', color=color))
    ax.text((x_1 + x_0) / 2, y, '%1.2f mm' % (x_1 - x_0), ha='center', va='center', color=color, backgroundcolor='white')
    return 0


def add_small_horizontal_dimensions(ax, x_0, x_1, y, arrow_length=5, color=(0., 0., 0.)):
    ax.annotate('', xy=(x_0, y),  xytext=(x_1, y), arrowprops=dict(arrowstyle='-', linestyle='--', color=color))
    ax.annotate('', xy=(x_0 - arrow_length, y), xytext=(x_0, y), arrowprops=dict(arrowstyle='<-', linestyle='--', color=color))
    ax.annotate('', xy=(x_1, y), xytext=(x_1 + arrow_length, y), arrowprops=dict(arrowstyle='->', linestyle='--', color=color))
    ax.text(x_1 + arrow_length, y, '%1.2f mm' % (x_1 - x_0), ha='left', va='bottom', color=color, backgroundcolor='white')
    return 0


def add_vertical_dimensions(ax, x, y_0, y_1, color=(0., 0., 0.)):
    ax.annotate('', xy=(x, y_0),  xytext=(x, y_1), arrowprops=dict(arrowstyle='<->', linestyle='--', color=color))
    ax.text(x, (y_0 + y_1) / 2, '%1.2f mm' % (y_1 - y_0), ha='center', va='center', color=color, backgroundcolor='white', rotation=90)
    return 0


def add_small_vertical_dimensions(ax, x, y_0, y_1, arrow_length=5, color=(0., 0., 0.)):
    ax.annotate('', xy=(x, y_0),  xytext=(x, y_1), arrowprops=dict(arrowstyle='-', linestyle='--', color=color))
    ax.annotate('', xy=(x, y_0 - arrow_length),  xytext=(x, y_0), arrowprops=dict(arrowstyle='<-', linestyle='--', color=color))
    ax.annotate('', xy=(x, y_1),  xytext=(x, y_1 + arrow_length), arrowprops=dict(arrowstyle='->', linestyle='--', color=color))
    ax.text(x, y_1 + arrow_length, '%1.2f mm' % (y_1 - y_0), ha='right', va='bottom', color=color, backgroundcolor='white', rotation=90)
    return 0