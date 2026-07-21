from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class HDREllipsoid:
    """Ellipsoidal high-density region for one cluster."""

    center: np.ndarray
    covariance: np.ndarray
    quantile: float

    @property
    def mu(self) -> np.ndarray:
        """Backward-compatible center alias."""
        return self.center

    @property
    def sigma(self) -> np.ndarray:
        """Backward-compatible covariance alias."""
        return self.covariance

    @property
    def q(self) -> float:
        """Backward-compatible chi-square quantile alias."""
        return self.quantile

    def scaled_covariance(self) -> np.ndarray:
        """Return the covariance scaled by the HDR chi-square quantile."""
        return self.covariance * float(self.quantile)

    def scaled_cov(self) -> np.ndarray:
        """Backward-compatible alias for :meth:`scaled_covariance`."""
        return self.scaled_covariance()

    def intersects(self, other: "HDREllipsoid", tau: float = 1.0) -> bool:
        """Return whether two HDR ellipsoids intersect or touch."""
        sigma_a = self.scaled_covariance()
        sigma_b = other.scaled_covariance()

        dim = sigma_a.shape[0]
        eps_ridge = 1e-10
        sigma_a = sigma_a + eps_ridge * np.eye(dim)
        sigma_b = sigma_b + eps_ridge * np.eye(dim)

        eigenvalues, eigenvectors = eigh(sigma_a, b=sigma_b, check_finite=False)
        eigenvalues = np.maximum(eigenvalues, 1e-12)

        diff = (self.center - other.center).reshape(-1, 1)
        projected_diff = eigenvectors.T @ diff
        projected_sq = (projected_diff * projected_diff).ravel()

        s_eps = 1e-9

        def objective(s: float) -> float:
            s = float(np.clip(s, s_eps, 1.0 - s_eps))
            denom = 1.0 + s * (eigenvalues - 1.0)
            denom = np.maximum(denom, 1e-15)
            frac = (s * (1.0 - s)) / denom
            return 1.0 - (np.sum(projected_sq * frac) / (tau * tau))

        try:
            result = minimize_scalar(objective, bounds=(s_eps, 1.0 - s_eps), method="bounded")
            value = result.fun
            if not np.isfinite(value):
                raise RuntimeError("non-finite ellipsoid intersection objective")
        except Exception:
            grid = np.linspace(s_eps, 1.0 - s_eps, 201)
            value = float(np.nanmin([objective(s) for s in grid]))

        return bool(value >= 0.0)

    def ellipsoid_intersection_test(self, other: "HDREllipsoid", tau: float = 1.0) -> bool:
        """Backward-compatible alias for :meth:`intersects`."""
        return self.intersects(other, tau=tau)


Ellipsoid = HDREllipsoid

