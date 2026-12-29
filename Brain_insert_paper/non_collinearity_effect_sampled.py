"""

"""
import sys
from joblib import Parallel, delayed
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


def main():
    L = 400
    total_samples = 10000000000
    # total_samples = 10000
    n_jobs = -1  # use all cores
    n_chunks = 128  # or ~2–4× number of cores

    x_pixel = [-0.5, 0.5]
    y_pixel = [-0.5, 0.5]

    single_run(100000, L, x_pixel, y_pixel)
    sys.exit()

    samples_per_chunk = total_samples // n_chunks

    results = Parallel(n_jobs=n_jobs)(
        delayed(single_run)(samples_per_chunk, L, x_pixel, y_pixel)
        for _ in range(n_chunks)
    )

    # merge results
    x_zeros = []
    y_zeros = []

    for x_part, y_part in results:
        x_zeros.extend(x_part)
        y_zeros.extend(y_part)

    # if len(x_zeros) > 0:
    #     x_zeros = np.concatenate(x_zeros)
    #     y_zeros = np.concatenate(y_zeros)

    # x_edges = np.linspace(-10, 10, 20)
    # y_edges = np.linspace(-10, 10, 20)

    x_edges = np.linspace(-4, 4, 20)
    y_edges = np.linspace(-4, 4, 20)

    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    h, _, _ = np.histogram2d(x_zeros, y_zeros, bins=(x_edges, y_edges), density=True)

    h_x = np.trapezoid(h, x=x_centers, axis=1)
    h_y = np.trapezoid(h, x=y_centers, axis=0)

    p_opt_x, p_cov_x = curve_fit(gaussian, x_centers, h_x, p0=(0., 1.))
    p_opt_y, p_cov_y = curve_fit(gaussian, y_centers, h_y, p0=(0., 1.))

    print(2 * np.sqrt(2 * np.log(2)) * p_opt_x[1])
    print(2 * np.sqrt(2 * np.log(2)) * p_opt_y[1])

    fig, (ax0, ax1) = plt.subplots(1, 2)
    ax0.imshow(h, extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]])

    # ax1.stairs(h_x, edges=x_edges, color='tab:blue')
    # ax1.stairs(h_y, edges=y_edges, color='tab:orange')
    ax1.plot(x_centers, h_x, color='tab:blue')
    ax1.plot(x_centers, gaussian(x_centers, *p_opt_x), linestyle='--', color='tab:blue')
    ax1.plot(y_centers, h_y, color='tab:orange')
    ax1.plot(y_centers, gaussian(y_centers, *p_opt_y), linestyle='--', color='tab:orange')
    plt.show()

    return 0


def gaussian(x, mu, sigma):
    return 1 / np.sqrt(2 * np.pi * sigma ** 2) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


def single_run(n_samples, L, x_pixel, y_pixel):
    x_zeros, y_zeros = [], []
    deltas = []
    for ii in range(n_samples):
        p1, p2 = generate_pet_pair()

        if p1[-1] * p2[-1] > 0:
            continue

        # random emission point in square
        x0 = np.random.uniform(-3, 3)
        y0 = np.random.uniform(-3, 3)

        hit_up, hit_down = project_to_planes(p1, p2, L, x0, y0)

        # x_zeros.append(hit_up[0])
        # y_zeros.append(hit_up[1])

        if ((hit_up[0] > x_pixel[0]) & (hit_up[0] < x_pixel[1]) &
            (hit_up[1] > y_pixel[0]) & (hit_up[1] < y_pixel[1]) &
            (hit_down[0] > x_pixel[0]) & (hit_down[0] < x_pixel[1]) &
            (hit_down[1] > y_pixel[0]) & (hit_down[1] < y_pixel[1])):
            x_zeros.append(x0)
            y_zeros.append(y0)
            # pass

        cos_theta = np.dot(p1, p2)
        theta = np.arccos(cos_theta)
        delta = np.pi - theta
        deltas.append(delta)

    delta = np.array(deltas) / (2 * np.pi) * 360

    bin_edges = np.linspace(-1, 1, 101)
    h, _ = np.histogram(delta, bins=bin_edges)

    fig, ax = plt.subplots()
    ax.stairs(h, edges=bin_edges)
    plt.show()

    return x_zeros, y_zeros


def project_to_planes(p1, p2, L, x0, y0):
    # Identify which photon goes up/down
    if p1[2] > 0:
        p_up, p_down = p1, p2
    else:
        p_up, p_down = p2, p1

    # Starting point
    x_start = np.array([x0, y0, 0.0])

    # Upward photon → z = +L
    t_up = L / p_up[2]
    hit_up = x_start + t_up * p_up

    # Downward photon → z = -L
    t_down = -L / p_down[2]
    hit_down = x_start + t_down * p_down

    return hit_up, hit_down


def random_unit_vector():
    """Uniform direction on sphere."""
    z = 2*np.random.rand() - 1
    # sign = 2 * np.random.randint(0, 2) - 1
    # z = (0.99 + np.random.rand() * 0.01) * sign
    phi = 2*np.pi*np.random.rand()
    r = np.sqrt(1 - z**2)
    return np.array([r*np.cos(phi), r*np.sin(phi), z])


def rotate_to_axis(vec, axis):
    """Rotate vec so that z-axis maps to 'axis'."""
    axis = axis / np.linalg.norm(axis)

    # Handle special cases
    z = np.array([0, 0, 1.0])
    if np.allclose(axis, z):
        return vec
    if np.allclose(axis, -z):
        return np.array([vec[0], vec[1], -vec[2]])

    v = np.cross(z, axis)
    s = np.linalg.norm(v)
    c = np.dot(z, axis)

    vx = np.array([[0, -v[2], v[1]],
                   [v[2], 0, -v[0]],
                   [-v[1], v[0], 0]])

    R = np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)
    return R @ vec


def generate_pet_pair(fwhm_deg=0.5):
    # Convert FWHM → sigma
    sigma = np.deg2rad(fwhm_deg) / (2*np.sqrt(2*np.log(2)))

    # First photon: random direction
    gamma_dir = random_unit_vector()

    # Second photon base direction (opposite)
    base_dir = -gamma_dir

    # Small angular deviation
    dev = np.random.normal(0, sigma)

    #
    # phi = 1*np.pi*np.random.rand()

    # Proper azimuth (FIXED: full 2π)
    phi = 2*np.pi*np.random.rand()

    # Deviation vector in local frame (z-axis)
    local_vec = np.array([
        np.sin(dev) * np.cos(phi),
        np.sin(dev) * np.sin(phi),
        np.cos(dev)
    ])

    # Rotate to align with base_dir
    photon2_dir = rotate_to_axis(local_vec, base_dir)

    photon1_dir = gamma_dir

    return photon1_dir, photon2_dir


if __name__ == "__main__":
    main()
