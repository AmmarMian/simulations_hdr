# Cone of the 2x2 covariance matrices [[alpha, gamma], [gamma, beta]].
#
# The matrix is positive definite when alpha beta > gamma^2; the boundary
# alpha beta = gamma^2 holds the matrices of rank at most one. The surface is
# drawn up to a fixed trace, with alpha + beta the height along the axis.
import argparse
import os

import numpy as np


def cone(trace_max, n_trace, n_angle):
    """Boundary of the cone: trace s, angle t, alpha - beta = s cos t, 2 gamma = s sin t."""
    s, t = np.meshgrid(np.linspace(0, trace_max, n_trace), np.linspace(0, 2 * np.pi, n_angle))
    return s * (1 + np.cos(t)) / 2, s * (1 - np.cos(t)) / 2, s * np.sin(t) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Cone of the 2x2 covariance matrices.")
    parser.add_argument("--trace_max", type=float, default=2.0, help="Trace at which the cone is cut.")
    parser.add_argument("--n_trace", type=int, default=21, help="Number of points along the axis.")
    parser.add_argument("--n_angle", type=int, default=73, help="Number of points around the axis.")
    parser.add_argument("--storage_path", type=str, default="outputs/cone_spd", help="Output directory.")
    parser.add_argument("--show-interactive", action="store_true", help="Show the cone with matplotlib.")
    args = parser.parse_args()

    alpha, beta, gamma = cone(args.trace_max, args.n_trace, args.n_angle)
    os.makedirs(args.storage_path, exist_ok=True)
    np.savez(os.path.join(args.storage_path, "results.npz"), alpha=alpha, beta=beta, gamma=gamma, trace_max=args.trace_max)

    if args.show_interactive:
        import matplotlib.pyplot as plt

        from hdrlib.core.plot_style import apply_style
        apply_style()
        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
        ax.plot_surface(alpha, beta, gamma, color="gray", alpha=0.5)
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\beta$")
        ax.set_zlabel(r"$\gamma$")
        plt.show()
