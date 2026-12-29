"""
Compare the sensitivity of other brain PET inserts
"""
# Python libraries
import sys
import numpy as np


def main():
    horizontal_cylindrical = np.array([1.04, 11, 1, 7.5, 4.6])
    upright_cylindrical = np.array([2.14, 10, 2.59, 3.5, 16.2, 2.2, 6])
    unconventional = np.array([6.15, 16, 2.5, 5.2, 17, 24])
    all = np.concatenate([horizontal_cylindrical, upright_cylindrical, unconventional])

    percentile_rank = np.mean(all <= 4) * 100
    print(percentile_rank)

    return 0


if __name__ == "__main__":
    main()
