"""Compatibility module.

Prefer importing from `hdr_clustering.hdr_plus_plus_merge` or directly from
`hdr_clustering`.
"""

from .hdr_plus_plus_merge import HDRPlusPlusMerge, KMeansPPHDRMerge

__all__ = ["HDRPlusPlusMerge", "KMeansPPHDRMerge"]

