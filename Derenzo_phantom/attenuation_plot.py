"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    bin_centers = np.load(sys.path[0] + '/Attenuation/bin_centers.npy')
    profile_without_phantom = np.load(sys.path[0] + '/Attenuation/profile_without_phantom.npy')
    profile_with_phantom = np.load(sys.path[0] + '/Attenuation/profile_with_phantom.npy')

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(6.4, 4.8/1.5))
    ax.scatter(bin_centers, profile_without_phantom / profile_without_phantom[-1], marker='^', facecolors='none', edgecolors='tab:blue', label='W/o phantom')
    ax.scatter(bin_centers, profile_with_phantom / profile_with_phantom[-1], marker='s', facecolors='none', edgecolors='tab:orange', label='W/ phantom')
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('Radial distance [mm]')
    ax.set_ylabel('Normalized activity')
    ax.legend(loc='lower right')
    plt.show()

    return 0


if __name__ == "__main__":
    main()
