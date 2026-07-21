"""Compatibility wrapper for the old module name.

Prefer importing `HDRXMeans` from `hdr_clustering`.
"""

from hdr_clustering import HDRXMeans, XMeansHDR

__all__ = ["HDRXMeans", "XMeansHDR"]

