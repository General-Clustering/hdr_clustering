"""Compatibility wrapper for the old module name.

Prefer importing `HDRPlusPlusMerge` from `hdr_clustering`.
"""

from hdr_clustering import HDRPlusPlusMerge, KMeansPPHDRMerge

__all__ = ["HDRPlusPlusMerge", "KMeansPPHDRMerge"]

