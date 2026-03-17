"""
Clustering pipeline for evaluating feature representations.

Adapted from ZSC methodology: z-score normalize, PCA, UMAP, then cluster
and measure alignment with ground truth labels via Adjusted Mutual Information.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score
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
        try:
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
        except ImportError:
            logger.warning("umap-learn not installed, skipping UMAP reduction")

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


def _clustering_task(reduced, gt_labels, k, method, seed):
    """Run clustering and compute AMI for a single (method, label_type) pair."""
    pred_labels = run_clustering(reduced, n_clusters=k, method=method, seed=seed)
    ami = adjusted_mutual_info_score(gt_labels, pred_labels)
    return pred_labels, float(ami)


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
    Full pipeline: reduce features, cluster, compute AMI per label type per method.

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
        label type (ground-truth k).
    methods : list of str, optional
        Clustering methods to use. Defaults to ["kmeans", "agglomerative"].
    seed : int, default=0
        Random seed for reproducibility.

    Returns
    -------
    results : dict
        Nested dict: {method: {label_type + "_ami": ami_score, ...}, ...}.
    pred_labels_dict : dict
        Nested dict: {method: {label_type: np.ndarray of shape (N,)}, ...}.
        Cluster assignments for each method and label type (since k may
        differ per label type when n_clusters is None).
    """
    if methods is None:
        methods = ["kmeans", "agglomerative"]

    # Dimensionality reduction (shared across all methods and label types)
    reduced = reduce_features(
        features, pca_dim=pca_dim, umap_dim=umap_dim, umap_n_neighbors=umap_n_neighbors, seed=seed
    )

    # Build task list: all (method, label_type) combinations
    tasks = []
    for method in methods:
        for label_name, gt_labels in labels_dict.items():
            k = n_clusters if n_clusters is not None else len(np.unique(gt_labels))
            tasks.append((method, label_name, gt_labels, k))

    # Determine effective number of workers
    effective_workers = min(n_workers, len(tasks))

    results = {method: {} for method in methods}
    pred_labels_dict = {method: {} for method in methods}

    if effective_workers <= 1:
        for method, label_name, gt_labels, k in tasks:
            logger.info(f"Clustering with {method}, k={k} for label type '{label_name}'")
            pred_labels, ami = _clustering_task(reduced, gt_labels, k, method, seed)
            results[method][f"{label_name}_ami"] = ami
            pred_labels_dict[method][label_name] = pred_labels
            logger.info(f"  {method}/{label_name}: AMI={ami:.4f}")
    else:
        logger.info(f"Running {len(tasks)} clustering tasks with {effective_workers} workers")
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_key = {}
            for method, label_name, gt_labels, k in tasks:
                logger.info(f"Submitting: {method}, k={k} for '{label_name}'")
                future = executor.submit(_clustering_task, reduced, gt_labels, k, method, seed)
                future_to_key[future] = (method, label_name)
            for future in as_completed(future_to_key):
                method, label_name = future_to_key[future]
                pred_labels, ami = future.result()
                results[method][f"{label_name}_ami"] = ami
                pred_labels_dict[method][label_name] = pred_labels
                logger.info(f"  {method}/{label_name}: AMI={ami:.4f}")

    return results, pred_labels_dict
