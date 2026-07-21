import numpy as np

from hdr_clustering import HDRPlusPlusMerge, HDRXMeans, KMeansPPHDRMerge, XMeansHDR
from hdr_clustering.hdr_plus_plus_merge import HDRPlusPlusMerge as ModuleHDRPlusPlusMerge
from hdr_clustering.hdr_x_means import HDRXMeans as ModuleHDRXMeans


def make_data():
    rng = np.random.default_rng(42)
    left = rng.normal(loc=(-4.0, 0.0), scale=0.35, size=(30, 2))
    right = rng.normal(loc=(4.0, 0.0), scale=0.35, size=(30, 2))
    return np.vstack([left, right])


def test_hdr_xmeans_fit_predict_predict():
    X = make_data()
    model = HDRXMeans(kmax=6, confidence=0.95, random_state=0, n_jobs=1).fit(X)

    assert model.labels_.shape == (X.shape[0],)
    assert model.cluster_centers_.shape[1] == X.shape[1]
    assert model.n_clusters_ >= 1
    assert model.predict(X[:5]).shape == (5,)


def test_hdrplusplus_merge_fit_predict_predict():
    X = make_data()
    model = HDRPlusPlusMerge(kmax=6, confidence=0.95, random_state=0, n_jobs=1).fit(X)

    assert model.labels_.shape == (X.shape[0],)
    assert model.cluster_centers_.shape[1] == X.shape[1]
    assert model.n_clusters_ >= 1
    assert model.predict(X[:5]).shape == (5,)


def test_backward_compatible_aliases():
    X = make_data()

    old_xmeans = XMeansHDR(X, kmax=4, random_state=0, n_jobs=1).fit()
    old_merge = KMeansPPHDRMerge(kmax=4, random_state=0, n_jobs=1).fit(X)

    assert old_xmeans.labels is old_xmeans.labels_
    assert old_merge.centroids is old_merge.cluster_centers_


def test_algorithm_named_modules_export_estimators():
    assert ModuleHDRXMeans is HDRXMeans
    assert ModuleHDRPlusPlusMerge is HDRPlusPlusMerge
