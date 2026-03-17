"""
Clustering pipeline for evaluating feature representations.

Adapted from ZSC methodology: z-score normalize, PCA, UMAP, then cluster
and measure alignment with ground truth labels via AMI and ARI.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def reduce_features(
    features: np.ndarray,
    pca_dim: int = 0,
    umap_dim: int = 50,
    umap_n_neighbors: int = 30,
    do_zscore: bool = None,
    seed: int = 0,
) -> np.ndarray:
    """
    Z-score normalize, then reduce dimensionality via PCA and optionally UMAP.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix of shape (N, D).
    pca_dim : int, default=0
        Number of PCA components. Set to 0 to skip PCA.
    umap_dim : int, default=50
        Number of UMAP components. Set to 0 to skip UMAP.
    umap_n_neighbors : int, default=30
        Number of neighbors for UMAP.
    seed : int, default=0
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Reduced feature matrix.
    """
    logger.info(f"Input features: {features.shape}")

    # Z-score normalization
    if do_zscore is None:
        do_zscore = pca_dim > 0
    if do_zscore:
        scaler = StandardScaler()
        features = scaler.fit_transform(features)

    # PCA
    if pca_dim > 0 and features.shape[1] > pca_dim:
        logger.info(f"Applying PCA: {features.shape[1]} -> {pca_dim}")
        pca = PCA(n_components=pca_dim, random_state=seed)
        features = pca.fit_transform(features)
        explained_var = pca.explained_variance_ratio_.sum()
        logger.info(f"PCA explained variance: {explained_var:.4f}")

    # UMAP
    if umap_dim > 0 and features.shape[1] > umap_dim:
        import umap

        logger.info(f"Applying UMAP: {features.shape[1]} -> {umap_dim}")
        reducer = umap.UMAP(
            n_components=umap_dim,
            n_neighbors=umap_n_neighbors,
            min_dist=0.0,
            random_state=seed,
            verbose=False,
        )
        features = reducer.fit_transform(features)

    logger.info(f"Reduced features: {features.shape}")
    return features


def run_clustering(
    features: np.ndarray,
    n_clusters: int,
    method: str = "kmeans",
    seed: int = 0,
    max_iter: int = 1000,
) -> np.ndarray:
    """
    Cluster features and return cluster assignments.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix of shape (N, d).
    n_clusters : int
        Number of clusters.
    method : str, default="kmeans"
        Clustering method: "kmeans" or "agglomerative".
    seed : int, default=0
        Random seed for reproducibility (used for KMeans).
    max_iter : int, default=1000
        Maximum iterations for KMeans (ignored for Agglomerative).

    Returns
    -------
    np.ndarray
        Cluster assignments of shape (N,).
    """
    if method == "kmeans":
        clusterer = KMeans(
            n_clusters=n_clusters,
            random_state=seed,
            max_iter=max_iter,
            init="k-means++",
            n_init=1,
        )
        labels = clusterer.fit_predict(features)
    elif method == "agglomerative":
        clusterer = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="euclidean",
            linkage="ward",
        )
        labels = clusterer.fit_predict(features)
    else:
        raise ValueError(f"Unknown clustering method: {method}. Use 'kmeans' or 'agglomerative'.")
    return labels


def _clustering_task(reduced, features_orig, labels_dict, k, method, seed, reduced_name):
    """Run clustering for a given k and compute all metrics."""
    pred_labels = run_clustering(reduced, n_clusters=k, method=method, seed=seed)
    metrics = {}

    # Extrinsic metrics (compare clusters to each ground truth label set)
    for label_name, gt_labels in labels_dict.items():
        homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(gt_labels, pred_labels)
        metrics[f"ami/{label_name}"] = float(adjusted_mutual_info_score(gt_labels, pred_labels))
        metrics[f"ari/{label_name}"] = float(adjusted_rand_score(gt_labels, pred_labels))
        metrics[f"nmi/{label_name}"] = float(normalized_mutual_info_score(gt_labels, pred_labels))
        metrics[f"v_measure/{label_name}"] = float(v_measure)
        metrics[f"homogeneity/{label_name}"] = float(homogeneity)
        metrics[f"completeness/{label_name}"] = float(completeness)
        metrics[f"fmi/{label_name}"] = float(fowlkes_mallows_score(gt_labels, pred_labels))

    # Intrinsic metrics (cluster quality; need >= 2 clusters)
    n_unique = len(np.unique(pred_labels))
    if 2 <= n_unique < len(pred_labels):
        metrics["silhouette/original"] = float(silhouette_score(features_orig, pred_labels))
        metrics["calinski_harabasz/original"] = float(calinski_harabasz_score(features_orig, pred_labels))
        metrics["davies_bouldin/original"] = float(davies_bouldin_score(features_orig, pred_labels))
        if reduced_name is not None:
            metrics[f"silhouette/{reduced_name}"] = float(silhouette_score(reduced, pred_labels))
            metrics[f"calinski_harabasz/{reduced_name}"] = float(calinski_harabasz_score(reduced, pred_labels))
            metrics[f"davies_bouldin/{reduced_name}"] = float(davies_bouldin_score(reduced, pred_labels))

    return pred_labels, metrics


def cluster_and_evaluate(
    features: np.ndarray,
    labels_dict: Dict[str, np.ndarray],
    pca_dim: int = 0,
    umap_dim: int = 50,
    umap_n_neighbors: int = 30,
    n_clusters: Optional[int] = None,
    methods: Optional[List[str]] = None,
    seed: int = 0,
    n_workers: int = 0,
) -> Dict[str, Dict[str, float]]:
    """
    Full pipeline: reduce features, cluster, compute metrics per k per method.

    For each unique k value (from label types or n_clusters), runs clustering
    once and evaluates extrinsic metrics against all label types and intrinsic
    metrics in both original and reduced feature spaces.

    Parameters
    ----------
    features : np.ndarray
        Feature matrix of shape (N, D).
    labels_dict : dict
        Mapping from label type name to ground-truth label array of shape (N,).
        E.g. {"class": ..., "rendition": ..., "joint": ...}.
    pca_dim : int, default=0
        Number of PCA components (0 to skip).
    umap_dim : int, default=50
        Number of UMAP components (0 to skip).
    umap_n_neighbors : int, default=30
        Number of neighbors for UMAP.
    n_clusters : int, optional
        Number of clusters. If None, uses the number of unique values in each
        label type (ground-truth k), producing one clustering per unique k.
    methods : list of str, optional
        Clustering methods to use. Defaults to ["kmeans", "agglomerative"].
    seed : int, default=0
        Random seed for reproducibility.

    Returns
    -------
    results : dict
        Nested dict: {method: {"k{k}/metric/label_or_space": score, ...}, ...}.
    pred_labels_dict : dict
        Nested dict: {method: {k: np.ndarray of shape (N,)}, ...}.
        Cluster assignments for each method and k value.
    """
    if methods is None:
        methods = ["kmeans", "agglomerative"]

    # Dimensionality reduction (shared across all methods and k values)
    reduced = reduce_features(
        features, pca_dim=pca_dim, umap_dim=umap_dim, umap_n_neighbors=umap_n_neighbors, seed=seed
    )

    # Determine reduced space name
    if reduced.shape[1] == features.shape[1]:
        reduced_name = None  # No reduction applied
    elif umap_dim > 0 and reduced.shape[1] == umap_dim:
        reduced_name = f"umap{umap_dim}"
    elif pca_dim > 0 and reduced.shape[1] == pca_dim:
        reduced_name = f"pca{pca_dim}"
    else:
        reduced_name = f"reduced{reduced.shape[1]}"

    # Collect unique k values
    k_values = set()
    if n_clusters is not None:
        k_values.add(n_clusters)
    else:
        for gt_labels in labels_dict.values():
            k_values.add(len(np.unique(gt_labels)))

    # Build task list: one per (method, k) pair
    tasks = []
    for method in methods:
        for k in sorted(k_values):
            tasks.append((method, k))

    # Determine effective number of workers
    effective_workers = min(n_workers, len(tasks))

    results = {method: {} for method in methods}
    pred_labels_dict = {method: {} for method in methods}

    def _store_result(method, k, pred_labels, metrics):
        for metric_key, value in metrics.items():
            results[method][f"k{k}/{metric_key}"] = value
        pred_labels_dict[method][k] = pred_labels
        logger.info(f"  {method}/k{k}: " + ", ".join(f"{mk}={mv:.4f}" for mk, mv in metrics.items()))

    if effective_workers <= 1:
        for method, k in tasks:
            logger.info(f"Clustering with {method}, k={k}")
            pred_labels, metrics = _clustering_task(
                reduced,
                features,
                labels_dict,
                k,
                method,
                seed,
                reduced_name,
            )
            _store_result(method, k, pred_labels, metrics)
    else:
        logger.info(f"Running {len(tasks)} clustering tasks with {effective_workers} workers")
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_key = {}
            for method, k in tasks:
                logger.info(f"Submitting: {method}, k={k}")
                future = executor.submit(
                    _clustering_task,
                    reduced,
                    features,
                    labels_dict,
                    k,
                    method,
                    seed,
                    reduced_name,
                )
                future_to_key[future] = (method, k)
            for future in as_completed(future_to_key):
                method, k = future_to_key[future]
                pred_labels, metrics = future.result()
                _store_result(method, k, pred_labels, metrics)

    return results, pred_labels_dict
