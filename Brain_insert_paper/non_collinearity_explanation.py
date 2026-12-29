"""

"""
# Python libraries
import sys
import numpy as np
import matplotlib.pyplot as plt


def main():
    p_hat = np.linspace(-2, 2, 10000)

    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots()
    ax.plot(p_hat, non_collinearity_error(p_hat, np.pi / 2), color='tab:blue')
    ax.plot(p_hat, non_collinearity_error_approximation(p_hat, np.pi / 2), linestyle='--', color='tab:blue')
    ax.plot(p_hat, non_collinearity_error(p_hat, np.pi / 4), color='tab:orange')
    ax.plot(p_hat, non_collinearity_error_approximation(p_hat, np.pi / 4), linestyle='--', color='tab:orange')
    ax.plot(p_hat, non_collinearity_error(p_hat, np.pi / 8), color='tab:green')
    ax.plot(p_hat, non_collinearity_error_approximation(p_hat, np.pi / 8), linestyle='--', color='tab:green')

    ax.plot([-1, 0 + 0.4], [0, non_collinearity_error(0, np.pi / 2) * 1.4], linestyle=':', color='tab:blue')
    ax.plot([0, 1], [non_collinearity_error(0, np.pi / 2), 0], linestyle=':', color='tab:blue')

    ax.plot([-1, 0 + 0.9], [0, non_collinearity_error(0, np.pi / 4) * 1.9], linestyle=':', color='tab:orange')
    ax.plot([0, 1], [non_collinearity_error(0, np.pi / 4), 0], linestyle=':', color='tab:orange')

    ax.plot([-1, 0 + 1], [0, non_collinearity_error(0, np.pi / 8) * 2], linestyle=':', color='tab:green')
    ax.plot([0, 1], [non_collinearity_error(0, np.pi / 8), 0], linestyle=':', color='tab:green')

    ax.plot([-2, 2], [0, 0], color='k')

    ax.plot(np.nan, color='tab:blue', label=r'$\alpha=90^{\!\!\circ}$')
    ax.plot(np.nan, color='tab:orange', label=r'$\alpha=45^{\!\!\circ}$')
    ax.plot(np.nan, color='tab:green', label=r'$\alpha=22.5^{\!\!\circ}$')

    p0, = ax.plot(np.nan, color='k')
    p1, = ax.plot(np.nan, linestyle='--', color='k')

    ax.set_xlim(-2, 2)
    # ax.set_ylim(-1, 1)
    ax.set_ylim(-1, 2)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-1, 0, 1, 2])
    ax.set_aspect(1)
    ax.set_xlabel(r'$\hat{p}=p/L$')
    ax.set_ylabel(r'$\hat{q}=q/L$')
    legend = ax.legend(loc='lower center', frameon=False)
    ax.legend([p0, p1], [r'$\sqrt{\csc^2(\alpha)-\hat{p}^2}-\cot(\alpha)$', r'$(1-\hat{p}^2)\alpha/2$'], loc='upper left', ncols=1, frameon=False)
    ax.add_artist(legend)
    plt.show()

    return 0


def non_collinearity_error(p_hat, alpha):
    return np.sqrt(1 / np.sin(alpha) ** 2 - p_hat ** 2) - 1 / np.tan(alpha)


def non_collinearity_error_approximation(p_hat, alpha):
    return (1 - p_hat ** 2) * alpha / 2


if __name__ == "__main__":
    main()
