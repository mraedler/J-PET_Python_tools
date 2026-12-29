"""

"""
# Python libraries
import sys
from vtk import vtkBox, reference
import numpy as np
from scipy.spatial import ConvexHull
from tqdm import trange
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import pathpatch_2d_to_3d

# Auxiliary functions
from CASToR.analyze_coincidences import read_lut_binary
from Legacy.CASToR.root_to_cdf import castor_data_header_file
from Resolution_estimation_paper.geometry_tools import uniform_spacing
from read_system_matrix_entries import add_box_to_plot


def main():
    # Load the lookup table
    lut_path = '/home/martin/J-PET/CASToR/castor/config/scanner/GE_Discovery_MI.lut'
    lut = read_lut_binary(lut_path)

    # Coordinate system
    x_edges, y_edges, z_edges = uniform_spacing(401) * 0.5, uniform_spacing(401) * 0.5, uniform_spacing(81) * 1.0
    x, y, z = uniform_spacing(400) * 0.5, uniform_spacing(400) * 0.5, uniform_spacing(80) * 1.0
    bounds = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1], z_edges[0], z_edges[-1])

    DEPTH = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float32) * 0.5 * 25.
    TRANS = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float32) * 0.5 * 3.95
    AXIAL = np.array([-1, 1, -1, 1, -1, 1, -1, 1], dtype=np.float32) * 0.5 * 5.3

    def get_crystal_box_v2(pos_x, pos_y, pos_z, or_vx, or_vy, or_vz):
        return get_crystal_box_quickly(pos_x, pos_y, pos_z, or_vx, or_vy, or_vz, DEPTH, TRANS, AXIAL)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=-40, azim=-70, roll=75)

    add_box_to_plot(ax, x_edges[0], x_edges[-1], y_edges[0], y_edges[-1], z_edges[0], z_edges[-1])

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    ax.set_xlim(-400, 400)
    ax.set_xticks([-400, -200, 0, 200, 400])
    ax.set_ylim(-400, 400)
    ax.set_yticks([-400, -200, 0, 200, 400])
    ax.set_zlim(-100, 100)
    ax.set_zticks([-100, 0, 100])
    ax.set_aspect('equal')

    c1, c2, t_ms = [], [], []

    if lut.size * lut.size > 2 ** 32:
        sys.exit('Error: t_ms will have overflow.')

    ell_max = 0

    counter = 0
    counter_intersections = 0
    # for ii in trange(1):
    # for ii in trange(lut.size):
    for ii in trange(2412, lut.size):
        # ax.quiver(*lut[ii], length=10)
        box_ii_center = np.array([lut[ii]['Posx'], lut[ii]['Posy'], lut[ii]['Posz']])
        # box_ii = get_crystal_box(*lut[ii])
        # box_ii = get_crystal_box_v2(*lut[ii])
        # ax.scatter(*box_ii)
        for jj in range(ii + 1, lut.size):
            # ax.quiver(*lut[jj], length=10)
            box_jj_center = np.array([lut[jj]['Posx'], lut[jj]['Posy'], lut[jj]['Posz']])
            # box_jj = get_crystal_box(*lut[jj])
            # box_jj = get_crystal_box_v2(*lut[jj])
            # ax.scatter(*box_jj)

            # connecting_hull_lines(box_ii, box_jj, box_ii_center, box_jj_center)

            intersects, itc1, itc2 = check_image_volume_intersection(box_ii_center, box_jj_center, bounds)
            ell = np.sqrt((itc1[0] - itc2[0]) ** 2 + (itc1[1] - itc2[1]) ** 2 + (itc1[2] - itc2[2]) ** 2)

            if ell > ell_max:
                ell_max = ell
                print('ii = %d, jj = %d, ℓ = %1.2f' % (ii, jj, ell_max))

            if intersects:
                c1.append(ii)
                c2.append(jj)
                t_ms.append(ii + jj * lut.size)

                # ax.plot([box_ii_center[0], box_jj_center[0]], [box_ii_center[1], box_jj_center[1]], [box_ii_center[2], box_jj_center[2]])

            counter_intersections += intersects
            counter += 1

    plt.show()
    print(counter_intersections / counter)
    print(counter - lut.size * (lut.size - 1) // 2)

    c1 = np.array(c1, dtype=np.uint32)
    c2 = np.array(c2, dtype=np.uint32)
    t_ms = np.array(t_ms, dtype=np.uint32)
    num_entries = c1.size

    cdf_file = np.empty(num_entries, dtype=np.dtype([('t_ms', np.uint32), ('c1', np.uint32), ('c2', np.uint32)]))
    cdf_file['t_ms'] = t_ms
    cdf_file['c1'] = c1
    cdf_file['c2'] = c2

    # Save as binary file
    cdf_file_path = 'GE_ALL.cdf'
    binary_file = open(cdf_file_path, 'wb')
    binary_file.write(cdf_file.tobytes())
    binary_file.close()

    # Write the header file
    t_i = np.floor(np.min(t_ms) / 1000).astype(int)
    t_f = np.ceil(np.max(t_ms) / 1000).astype(int)
    castor_data_header_file(lut_path, cdf_file_path, num_entries, t_i, t_f, False, 0, 0)


    sys.exit()

    return 0


def check_image_volume_intersection(p1, p2, bounds):

    t1 = reference(0.0)
    t2 = reference(0.0)
    i1 = [0.0, 0.0, 0.0]
    i2 = [0.0, 0.0, 0.0]
    pcoords1 = reference(0)
    pcoords2 = reference(0)

    return vtkBox.IntersectWithLine(bounds, p1, p2, t1, t2, i1, i2, pcoords1, pcoords2), i1, i2


def get_crystal_box(pos_x, pos_y, pos_z, or_vx, or_vy, or_vz):
    d_depth = 25
    d_trans = 3.95
    d_axial = 5.3

    p = np.array([[pos_x], [pos_y], [pos_z]])
    v_depth = np.array([[or_vx], [or_vy], [or_vz]])
    v_trans = np.array([[-or_vy], [or_vx], [or_vz]])
    v_axial = np.array([[0], [0], [1]])

    vectors = []

    for depth_dir in (-.5, .5):
        for trans_dir in (-.5, .5):
            for axial_dir in (-.5, .5):
                vectors.append(p +
                               depth_dir * d_depth * v_depth +
                               trans_dir * d_trans * v_trans +
                               axial_dir * d_axial * v_axial)

    vectors = np.hstack(vectors)

    return vectors


def get_crystal_box_quickly(pos_x, pos_y, pos_z, or_vx, or_vy, or_vz, DEPTH, TRANS, AXIAL):
    # vectors = np.empty((3, 8), dtype=np.float64)
    #
    # vectors[0] = pos_x + DEPTH * or_vx - TRANS * or_vy
    # vectors[1] = pos_y + DEPTH * or_vy + TRANS * or_vx
    # # vectors[2] = pos_z + DEPTH * or_vz + TRANS * or_vz + AXIAL
    # vectors[2] = pos_z + AXIAL

    vectors = np.array([pos_x + DEPTH * or_vx - TRANS * or_vy,
                        pos_y + DEPTH * or_vy + TRANS * or_vx,
                        pos_z + AXIAL])

    return vectors


def connecting_hull_lines(A, B, center_A, center_B):
    d = center_B - center_A
    d /= np.linalg.norm(d)

    # Project all box vertices onto separation direction
    pa = d @ A
    pb = d @ B

    # Separating plane
    s = 0.5 * (pa.max() + pb.min())

    seg = B[:, None, :] - A[:, :, None]

    # d . (B-A), shape (8, 8)
    denom = np.einsum('k,kij->ij', d, seg)

    # d . A_i, shape (8, 1)
    da = d @ A

    # Intersection parameter t for every segment
    #
    # A + t(B-A)
    #
    # d . (...) = s
    t = (s - da[:, None]) / denom

    # Intersection points, shape (3, 8, 8)
    points = A[:, :, None] + seg * t[None, :, :]


    points = points.reshape(3, 64)

    # Pair indices corresponding to flattened points
    ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')

    pairs = np.column_stack((ii.ravel(), jj.ravel()))

    # ------------------------------------------------------------
    # Construct orthonormal basis of separating plane
    # ------------------------------------------------------------

    tmp = np.array([1., 0., 0.])

    if abs(d[0]) >= 0.9:
        tmp = np.array([0., 1., 0.])

    u = tmp - d * np.dot(tmp, d)
    u /= np.linalg.norm(u)

    v = np.cross(d, u)

    # ------------------------------------------------------------
    # Project 64 points into 2D
    # ------------------------------------------------------------

    points_2d = np.column_stack((u @ points, v @ points))

    fig, ax = plt.subplots()
    ax.plot(*points_2d.T, 'x')
    plt.show()

    # ------------------------------------------------------------
    # 2D convex hull
    # ------------------------------------------------------------

    hull = ConvexHull(points_2d)
    idx = hull.vertices
    print(idx)

    return pairs[idx], points[:, idx], points, hull


if __name__ == "__main__":
    main()
