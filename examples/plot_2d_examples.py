"""Generate 2D example figures for HDR Clustering.

Run from the repository root:

    python examples/plot_2d_examples.py
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from hdr_clustering import HDRPlusPlusMerge, HDRXMeans  # noqa: E402


FIGURE_DIR = ROOT / "docs" / "figures"
COLORS = ["#2f6fbb", "#d94f35", "#2f8f5b", "#8a55a2", "#d08b2f", "#4b8f8c"]


def make_overlapping_blobs(random_state: int = 7) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    means = np.array([[-3.2, -0.15], [-1.2, 0.18], [2.6, 0.05]])
    covariances = [
        [[0.55, 0.22], [0.22, 0.28]],
        [[0.62, -0.18], [-0.18, 0.35]],
        [[0.42, 0.05], [0.05, 0.24]],
    ]
    parts = [
        rng.multivariate_normal(mean, covariance, size=size)
        for mean, covariance, size in zip(means, covariances, [140, 130, 120])
    ]
    return np.vstack(parts)


def draw_hdr_ellipsoid(ax: plt.Axes, ellipsoid, color: str) -> None:
    covariance = ellipsoid.scaled_covariance()
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2.0 * np.sqrt(np.maximum(eigenvalues, 0.0))
    patch = Ellipse(
        xy=ellipsoid.center,
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=2.0,
        alpha=0.95,
    )
    ax.add_patch(patch)


def plot_model(ax: plt.Axes, X: np.ndarray, labels: np.ndarray, model, title: str) -> None:
    for label in np.unique(labels):
        color = COLORS[int(label) % len(COLORS)]
        points = X[labels == label]
        ax.scatter(points[:, 0], points[:, 1], s=22, color=color, alpha=0.72, linewidths=0)
    for i, ellipsoid in enumerate(model.ellipsoids_ or []):
        draw_hdr_ellipsoid(ax, ellipsoid, COLORS[i % len(COLORS)])
    ax.scatter(
        model.cluster_centers_[:, 0],
        model.cluster_centers_[:, 1],
        s=70,
        c="#111111",
        marker="x",
        linewidths=2,
        zorder=5,
    )
    ax.set_title(f"{title}: {model.n_clusters_} clusters", fontsize=12)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#e7e3d8", linewidth=0.8)


def save_comparison() -> None:
    X = make_overlapping_blobs()
    xmeans = HDRXMeans(kmax=8, confidence=0.90, random_state=0, n_jobs=1).fit(X)
    merge = HDRPlusPlusMerge(kmax=8, confidence=0.90, random_state=0, n_jobs=1).fit(X)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    plot_model(axes[0], X, xmeans.labels_, xmeans, "HDR X-Means")
    plot_model(axes[1], X, merge.labels_, merge, "HDR++ Merge")
    figure.suptitle("HDR clustering on overlapping 2D point clouds", fontsize=14)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / "hdr_2d_comparison.png", dpi=180)
    figure.savefig(FIGURE_DIR / "hdr_2d_comparison.svg")
    plt.close(figure)


if __name__ == "__main__":
    save_comparison()
