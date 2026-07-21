"""Compatibility module.

Prefer importing from `hdr_clustering.hdr_x_means` or directly from `hdr_clustering`.
"""

from .hdr_x_means import HDRXMeans, XMeansHDR

__all__ = ["HDRXMeans", "XMeansHDR"]

