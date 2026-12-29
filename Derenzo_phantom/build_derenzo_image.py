"""
Build the pixelated derenzo image
"""
# Python libraries
import sys
import numpy as np
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree
from tqdm import trange
from pickle import dump
import matplotlib.pyplot as plt

# Auxiliary functions
from get_derenzo_parameters import get_derenzo_parameters
from CASToR.read_interfile import read_interfile


def main():
    # Coordinate system from the reconstruction
    # x, y, _, _ = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo_400_ps_4_18_mm/2026-02-11_15-37-48/ALL_true/img_it1.hdr', return_grid=True)
    # x, y, _, _ = read_interfile('/home/martin/J-PET/CASToR_RECONS/RECONS/Derenzo_2/2026-09-29_10-48-28/ALL_true/img_it1.hdr', return_grid=True)
    # 3
    # x, y = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5

    # 2
    # x, y = uniform_spacing(800) * 0.2, uniform_spacing(800) * 0.2
    # x, y = uniform_spacing(650) * 0.2, uniform_spacing(650) * 0.2

    # 1
    # x, y = uniform_spacing(325) * 0.2, uniform_spacing(325) * 0.2
    x, y = uniform_spacing(650) * 0.1, uniform_spacing(650) * 0.1

    x_grid = np.append(x - (x[1] - x[0]) / 2, 3 * x[-1] / 2 - x[-2] / 2)
    y_grid = np.append(y - (y[1] - y[0]) / 2, 3 * y[-1] / 2 - y[-2] / 2)

    print(x_grid[-1] - x_grid[0])

    boxes = polygonize_grid(x_grid, y_grid)
    boxes_tree = STRtree(boxes)

    # Get the Derenzo parameters
    # x_peaks, y_peaks, r_peaks, x_valleys, y_valleys, r_valleys = get_derenzo_parameters(scaling_factor=3., return_valleys=True, visualize=False)
    # x_peaks, y_peaks, r_peaks, x_valleys, y_valleys, r_valleys = get_derenzo_parameters(scaling_factor=2., return_valleys=True, visualize=False)
    x_peaks, y_peaks, r_peaks, x_valleys, y_valleys, r_valleys = get_derenzo_parameters(scaling_factor=1., return_valleys=True, visualize=False)
    radii = np.array([rr[0] for rr in r_peaks])

    # Construct the image
    img_peaks = np.zeros((x.size, y.size, len(x_peaks)))
    # img_valleys = np.zeros((x.size, y.size, len(x_peaks)))

    img_triangles_centers = np.zeros((x.size, y.size, len(x_peaks)))
    img_triangles_hull = np.zeros((x.size, y.size, len(x_peaks)))

    for ii in trange(0, len(x_peaks)):

        p_0 = [x_peaks[ii][0], y_peaks[ii][0]]
        p_1 = [x_peaks[ii][int((ii + 2) * (ii + 3) / 2)], y_peaks[ii][int((ii + 2) * (ii + 3) / 2)]]
        p_2 = [x_peaks[ii][-1], y_peaks[ii][-1]]
        r = r_peaks[ii][0]

        q_0 = expand_vertex(p_1, p_0, p_2, r)
        q_1 = expand_vertex(p_2, p_1, p_0, r)
        q_2 = expand_vertex(p_0, p_2, p_1, r)

        img_triangles_centers[:, :, ii] = pixelated_triangle(boxes, boxes_tree, x_grid, y_grid, p_0, p_1, p_2, vis=False)
        img_triangles_hull[:, :, ii] = pixelated_triangle(boxes, boxes_tree, x_grid, y_grid, q_0, q_1, q_2, vis=False)

        for jj in range(0, x_peaks[ii].size):
            img_peaks[:, :, ii] += pixelated_ellipse(boxes, boxes_tree, x_grid, y_grid, x_peaks[ii][jj], y_peaks[ii][jj], r_peaks[ii][jj], r_peaks[ii][jj], 0., vis=False)

        # for jj in range(0, x_valleys[ii].size):
        #     img_valleys[:, :, ii] += pixelated_ellipse(boxes, boxes_tree, x_grid, y_grid, x_valleys[ii][jj], y_valleys[ii][jj], r_peaks[ii][jj], r_peaks[ii][jj], 0., vis=False)

    fig, ax = plt.subplots()
    ax.imshow(np.sum(img_peaks, axis=-1).T, origin='lower', extent=(x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]))
    # ax.imshow(np.sum(img_triangles, axis=-1).T, origin='lower', extent=(x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]))

    # for ii in trange(0, len(x_peaks)):
    #
    #     x_0, y_0 = x_peaks[ii][0], y_peaks[ii][0]
    #     x_1, y_1 = x_peaks[ii][int((ii + 2) * (ii + 3) / 2)], y_peaks[ii][int((ii + 2) * (ii + 3) / 2)]
    #     x_2, y_2 = x_peaks[ii][-1], y_peaks[ii][-1]
    #
    #     ax.plot(x_0, y_0, 'x')
    #     ax.plot(x_1, y_1, 'x')
    #     ax.plot(x_2, y_2, 'x')
    plt.show()

    # output_path = "/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Ground_truth_1"
    # output_path = "/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Ground_truth_2"
    # output_path = "/home/martin/PycharmProjects/J-PET_Python_tools/Derenzo_phantom/Ground_truth_3"

    np.save(output_path + '/x_peaks.npy', np.array(x_peaks, dtype=object), allow_pickle=True)
    np.save(output_path + '/y_peaks.npy', np.array(y_peaks, dtype=object), allow_pickle=True)
    # np.save(output_path + '/x_valleys.npy', np.array(x_valleys, dtype=object), allow_pickle=True)
    # np.save(output_path + '/y_valleys.npy', np.array(y_valleys, dtype=object), allow_pickle=True)

    np.save(output_path + '/x.npy', x)
    np.save(output_path + '/y.npy', y)
    np.save(output_path + '/x_grid.npy', x_grid)
    np.save(output_path + '/y_grid.npy', y_grid)
    np.save(output_path + '/radii.npy', radii)

    np.save(output_path + '/img_peaks.npy', img_peaks)
    # np.save(output_path + '/img_valleys.npy', img_valleys)
    # np.save(output_path + '/img_valleys_parzych.npy', img_valleys)

    np.save(output_path + '/img_triangles_centers.npy', img_triangles_centers)
    np.save(output_path + '/img_triangles_hull.npy', img_triangles_hull)

    return 0


def uniform_spacing(n):
    return np.arange(n, dtype=float) - (n - 1) / 2


def polygonize_grid(x_grid, y_grid):
    boxes = []
    for ii in range(x_grid.size - 1):
        for jj in range(y_grid.size - 1):
            g = box(x_grid[ii], y_grid[jj], x_grid[ii + 1], y_grid[jj + 1])
            boxes.append(g)

    return boxes


def pixelated_ellipse(boxes, boxes_tree, x_grid, y_grid, x_c, y_c, a, b, theta, vis=False):
    # Accuracy
    n_samples = 1000000
    # n_samples = 1000
    t = np.arange(n_samples) / n_samples

    # Get the path and close it
    x_path, y_path = ellipse_parametrized(x_c, y_c, a, b, theta, t)
    x_path = np.append(x_path, x_path[0])
    y_path = np.append(y_path, y_path[0])

    # Define as shapely polygon
    poly = Polygon(np.column_stack([x_path, y_path]))
    assert poly.is_valid

    # Allocate
    img = np.zeros((x_grid.size - 1) * (y_grid.size - 1))

    # only pixels that intersect the polygon
    for kk in boxes_tree.query(poly, predicate="intersects"):
        intersection = poly.intersection(boxes[kk])
        if not intersection.is_empty:
            img[kk] = intersection.area
            # img[kk] = intersection.area / boxes[kk].area

    img = np.reshape(img, (x_grid.size - 1, y_grid.size - 1))

    area_regular_n_gon = n_samples / 2 * a * b * np.sin(2 * np.pi / n_samples)
    if np.abs(np.sum(img) - area_regular_n_gon) > 1e-12:
        print("Error above tolerance.")

    area_ellipse = np.pi * a * b
    print("Error with respect to the ellipse area: %1.2e." % np.abs(np.sum(img) - area_ellipse))

    # Normalize to one assuming uniform spacing
    img /= (x_grid[1] - x_grid[0]) * (y_grid[1] - y_grid[0])

    if vis:
        fig, ax = plt.subplots()
        ax.imshow(img.T, origin='lower', extent=(x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]))
        ax.plot(x_path, y_path, color='tab:red')
        ax.set_xticks(x_grid)
        ax.set_yticks(y_grid)
        ax.grid()
        ax.set_xlim(x_c - a - b, x_c + a + b)
        ax.set_ylim(y_c - a - b, y_c + a + b)
        ax.set_aspect(1)
        plt.show()

    return img


def ellipse_parametrized(x_c, y_c, a, b, theta, t):
    x = a * np.cos(theta) * np.cos(2 * np.pi * t) - b * np.sin(theta) * np.sin(2 * np.pi * t) + x_c
    y = a * np.sin(theta) * np.cos(2 * np.pi * t) + b * np.cos(theta) * np.sin(2 * np.pi * t) + y_c
    return x, y


def pixelated_triangle(boxes, boxes_tree, x_grid, y_grid, p_0, p_1, p_2, vis=False):
    # Define as shapely polygon
    poly = Polygon([p_0, p_1, p_2])
    assert poly.is_valid

    # Allocate
    img = np.zeros((x_grid.size - 1) * (y_grid.size - 1))

    # only pixels that intersect the polygon
    for kk in boxes_tree.query(poly, predicate="intersects"):
        intersection = poly.intersection(boxes[kk])
        if not intersection.is_empty:
            img[kk] = intersection.area
            # img[kk] = intersection.area / boxes[kk].area

    img = np.reshape(img, (x_grid.size - 1, y_grid.size - 1))

    area_triangle = 0.5 * np.abs(p_0[0] * (p_1[1] - p_2[1]) + p_1[0] * (p_2[1] - p_0[1]) + p_2[0] * (p_0[1] - p_1[1]))

    if np.abs(np.sum(img) - area_triangle) > 1e-12:
        print("Error above tolerance.")

    print("Error with respect to the triangle area: %1.2e." % np.abs(np.sum(img) - area_triangle))

    # Normalize to one assuming uniform spacing
    img /= (x_grid[1] - x_grid[0]) * (y_grid[1] - y_grid[0])

    if vis:
        fig, ax = plt.subplots()

        # Close the triangle for visualization
        x_path = [p_0[0], p_1[0], p_2[0], p_0[0]]
        y_path = [p_0[1], p_1[1], p_2[1], p_0[1]]

        ax.imshow(img.T, origin='lower', extent=(x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]))

        ax.plot(x_path, y_path, color='tab:red')

        ax.set_xticks(x_grid)
        ax.set_yticks(y_grid)
        ax.grid()

        ax.set_aspect(1)
        plt.show()

    return img


def expand_vertex(p0, p1, p2, r):
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))

    # Edge vectors
    e01 = p1 - p0
    e12 = p2 - p1

    # Outward normals (assuming CCW triangle)
    n01 = np.array([e01[1], -e01[0]]) / np.linalg.norm(e01)
    n12 = np.array([e12[1], -e12[0]]) / np.linalg.norm(e12)

    # Offset lines
    c01 = np.dot(n01, p1) + r
    c12 = np.dot(n12, p1) + r

    # Intersection of the two offset lines
    A = np.array([n01, n12])
    b = np.array([c01, c12])

    return np.linalg.solve(A, b)


if __name__ == "__main__":
    main()
