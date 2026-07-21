from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2

from ._ellipsoid import HDREllipsoid


def resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is None or n_jobs == -1:
        return max(1, os.cpu_count() or 1)
    return max(1, int(n_jobs))


def as_2d_array(X: ArrayLike, name: str = "X") -> np.ndarray:
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {array.shape}")
    return array


def pairwise_squared_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    distances = x2 + y2 - 2.0 * (X @ Y.T)
    return np.maximum(distances, 0.0)


def regularized_mean_covariance(
    X: np.ndarray,
    *,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    dim = X.shape[1]
    if X.shape[0] == 0:
        return np.zeros(dim), np.eye(dim) * ridge
    if X.shape[0] == 1:
        return X[0].copy(), np.eye(dim) * ridge

    center = X.mean(axis=0)
    covariance = np.cov(X, rowvar=False, ddof=0)
    covariance = np.atleast_2d(covariance)
    covariance = 0.5 * (covariance + covariance.T) + ridge * np.eye(dim)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1e-12)
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
    return center, covariance


def build_hdr_ellipsoids(
    X: np.ndarray,
    clusters: list[np.ndarray],
    *,
    confidence: float,
    ridge: float,
    n_jobs: int,
) -> list[HDREllipsoid]:
    dim = X.shape[1]
    quantile = float(np.maximum(chi2.ppf(confidence, dim), 1e-12))
    ellipsoids: list[HDREllipsoid | None] = [None] * len(clusters)

    def build_one(indices: np.ndarray) -> HDREllipsoid:
        center, covariance = regularized_mean_covariance(X[indices], ridge=ridge)
        return HDREllipsoid(center=center, covariance=covariance, quantile=quantile)

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        futures = {executor.submit(build_one, indices): i for i, indices in enumerate(clusters)}
        for future in as_completed(futures):
            ellipsoids[futures[future]] = future.result()

    return [ellipsoid for ellipsoid in ellipsoids if ellipsoid is not None]


def intersection_graph(
    ellipsoids: list[HDREllipsoid],
    *,
    n_jobs: int,
    tau: float = 1.0,
) -> tuple[np.ndarray, bool]:
    cluster_count = len(ellipsoids)
    adjacency = np.zeros((cluster_count, cluster_count), dtype=bool)
    pairs = [(i, j) for i in range(cluster_count) for j in range(i + 1, cluster_count)]
    any_intersection = False

    def test_pair(pair: tuple[int, int]) -> tuple[int, int, bool]:
        i, j = pair
        try:
            intersects = ellipsoids[i].intersects(ellipsoids[j], tau=tau)
        except Exception:
            intersects = True
        return i, j, intersects

    if not pairs:
        return adjacency, False

    chunk_size = max(1, len(pairs) // (n_jobs * 4 or 1))
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        for i, j, intersects in executor.map(test_pair, pairs, chunksize=chunk_size):
            if intersects:
                adjacency[i, j] = True
                adjacency[j, i] = True
                any_intersection = True

    return adjacency, any_intersection


def connected_components(adjacency: np.ndarray) -> list[np.ndarray]:
    cluster_count = adjacency.shape[0]
    seen = np.zeros(cluster_count, dtype=bool)
    components: list[np.ndarray] = []

    for start in range(cluster_count):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        component = [start]
        while stack:
            node = stack.pop()
            for neighbor in np.flatnonzero(adjacency[node]):
                if not seen[neighbor]:
                    seen[neighbor] = True
                    stack.append(neighbor)
                    component.append(neighbor)
        components.append(np.array(sorted(component), dtype=int))

    return components


def non_empty_label_clusters(labels: np.ndarray, n_clusters: int) -> list[np.ndarray]:
    return [indices for c in range(n_clusters) if (indices := np.flatnonzero(labels == c)).size > 0]


def labels_from_clusters(n_samples: int, clusters: Iterable[np.ndarray]) -> np.ndarray:
    labels = np.empty(n_samples, dtype=int)
    for cluster_id, indices in enumerate(clusters):
        labels[indices] = cluster_id
    return labels

