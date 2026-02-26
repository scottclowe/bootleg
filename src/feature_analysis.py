"""
Feature space analysis functions.

Each function takes extracted features and returns a dict of results.
All heavy computation uses torch tensors on CPU to avoid GPU memory pressure
(features are already extracted and moved to CPU before these are called).
"""

import logging
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _safe_histogram(data, bins):
    """np.histogram wrapper that handles zero- or near-zero-range data.

    When the data range is too small for the requested number of bins
    (e.g. L2-normalized features all having norm ~1.0), falls back to
    a single-bin histogram instead of raising ValueError.
    """
    data_range = np.ptp(data)
    if data_range == 0:
        return np.array([len(data)]), np.array([data.flat[0], data.flat[0]])
    try:
        return np.histogram(data, bins=bins)
    except ValueError:
        # Range is non-zero but too small for the requested number of bins
        return np.histogram(data, bins="auto")


def _build_faiss_index(features_np):
    """Build a FAISS inner-product index from L2-normalized features, or return None."""
    try:
        import faiss

        d = features_np.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(features_np)
        return index
    except ImportError:
        return None


def _batched_knn_search(query, gallery, k):
    """Fallback kNN via batched matmul for L2-normalized features.

    Returns (similarities, indices) with shape (N, k), highest similarity first.
    """
    n = query.shape[0]
    batch_size = min(1024, n)
    all_sims = []
    all_idxs = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = query[start:end] @ gallery.T  # (batch, M)
        topk_sims, topk_idxs = sims.topk(k, dim=1, largest=True)
        all_sims.append(topk_sims)
        all_idxs.append(topk_idxs)
    return torch.cat(all_sims, dim=0).numpy(), torch.cat(all_idxs, dim=0).numpy()


def compute_knn_distance_analysis(
    id_features: torch.Tensor,
    ood_features_dict: Dict[str, torch.Tensor],
    k_values: List[int] = (1, 10, 50, 100),
    normalize: bool = True,
    histogram_bins: int = 200,
) -> dict:
    """Compute kNN distance distributions for ID and OOD features.

    Parameters
    ----------
    id_features : torch.Tensor
        In-distribution features (N_id, D).
    ood_features_dict : dict
        Mapping from OOD dataset name to features tensor (N_ood, D).
    k_values : list of int
        k values to evaluate.
    normalize : bool
        Whether to L2-normalize features.
    histogram_bins : int
        Number of histogram bins.

    Returns
    -------
    dict
        Results with 'id', 'ood' sub-dicts per k, plus 'knn_indices' for hubness reuse.
    """
    t0 = time.time()
    max_k = max(k_values)

    features = id_features.float()
    if normalize:
        features = F.normalize(features, p=2, dim=1)
    features_np = features.numpy().astype(np.float32)

    # Build FAISS index
    faiss_index = _build_faiss_index(features_np)

    # ID self-search (exclude self-match at column 0)
    if faiss_index is not None:
        id_sims, id_indices = faiss_index.search(features_np, max_k + 1)
        # Column 0 is self-match (similarity ~1.0), skip it
        id_sims = id_sims[:, 1:]
        id_indices = id_indices[:, 1:]
        # Convert similarity to distance: for normalized vectors, dist = 1 - sim
        id_dists_all = 1.0 - id_sims
    else:
        logger.info("FAISS not available, using batched torch matmul for kNN")
        sims_all, id_indices = _batched_knn_search(features, features, max_k + 1)
        # Remove self-match
        id_dists_all = 1.0 - sims_all[:, 1:]
        id_indices = id_indices[:, 1:]

    # Per-k statistics for ID
    id_results = {}
    for k in k_values:
        dists_k = id_dists_all[:, k - 1]  # k-th neighbor distance (0-indexed)
        hist_counts, hist_edges = _safe_histogram(dists_k, bins=histogram_bins)
        id_results[k] = {
            "histogram": (hist_counts, hist_edges),
            "mean": float(np.mean(dists_k)),
            "std": float(np.std(dists_k)),
            "percentiles": {p: float(np.percentile(dists_k, p)) for p in [5, 25, 50, 75, 95]},
        }

    # OOD search
    ood_results = {}
    for ood_name, ood_feats in ood_features_dict.items():
        ood_feats = ood_feats.float()
        if normalize:
            ood_feats = F.normalize(ood_feats, p=2, dim=1)
        ood_np = ood_feats.numpy().astype(np.float32)

        if faiss_index is not None:
            ood_sims, _ = faiss_index.search(ood_np, max_k)
            ood_dists_all = 1.0 - ood_sims
        else:
            sims_all, _ = _batched_knn_search(ood_feats, features, max_k)
            ood_dists_all = 1.0 - sims_all

        ood_per_k = {}
        for k in k_values:
            dists_k = ood_dists_all[:, k - 1]
            hist_counts, hist_edges = _safe_histogram(dists_k, bins=histogram_bins)
            ood_per_k[k] = {
                "histogram": (hist_counts, hist_edges),
                "mean": float(np.mean(dists_k)),
                "std": float(np.std(dists_k)),
                "percentiles": {p: float(np.percentile(dists_k, p)) for p in [5, 25, 50, 75, 95]},
            }
        ood_results[ood_name] = ood_per_k

    logger.info(f"kNN distance analysis completed in {time.time() - t0:.1f}s")

    return {
        "id": id_results,
        "ood": ood_results,
        "knn_indices": id_indices,  # (N_id, max_k) for hubness reuse
    }


def compute_svd_analysis(
    id_features: torch.Tensor,
    normalize: bool = True,
) -> dict:
    """Compute SVD of feature matrix for dimensionality analysis.

    Parameters
    ----------
    id_features : torch.Tensor
        In-distribution features (N, D).
    normalize : bool
        Whether to L2-normalize features before SVD.

    Returns
    -------
    dict
        eigenvalues, explained_variance_ratio, effective_rank.
    """
    t0 = time.time()
    features = id_features.float()
    if normalize:
        features = F.normalize(features, p=2, dim=1)

    # Center features
    features = features - features.mean(dim=0, keepdim=True)

    # Covariance eigendecomposition (much faster than full SVD for N >> D)
    covariance = features.T @ features / (features.shape[0] - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance)  # ascending order
    eigenvalues = eigenvalues.flip(0)  # descending order
    eigenvalues = eigenvalues.clamp(min=0)  # numerical noise

    # Explained variance ratio
    total_variance = eigenvalues.sum()
    explained_variance_ratio = (eigenvalues / total_variance).numpy()

    # Effective rank: exp(entropy of normalized eigenvalues)
    p = eigenvalues / total_variance
    p = p[p > 0]  # Avoid log(0)
    entropy = -(p * torch.log(p)).sum()
    effective_rank = float(torch.exp(entropy))

    logger.info(
        f"SVD analysis completed in {time.time() - t0:.1f}s: "
        f"effective_rank={effective_rank:.1f}/{features.shape[1]}"
    )

    return {
        "eigenvalues": eigenvalues.numpy(),
        "explained_variance_ratio": explained_variance_ratio,
        "effective_rank": effective_rank,
    }


def compute_hubness_analysis(
    id_features: torch.Tensor,
    k_values: List[int] = (1, 10, 50, 100),
    normalize: bool = True,
    histogram_bins: int = 200,
    knn_indices: Optional[np.ndarray] = None,
) -> dict:
    """Compute hubness statistics (skewness of k-occurrence distribution).

    Parameters
    ----------
    id_features : torch.Tensor
        In-distribution features (N, D). Used only if knn_indices is None.
    k_values : list of int
        k values to evaluate.
    normalize : bool
        Whether to L2-normalize features. Used only if knn_indices is None.
    histogram_bins : int
        Number of histogram bins for occurrence counts.
    knn_indices : np.ndarray, optional
        Pre-computed kNN indices (N, max_k) from kNN distance analysis.
        If provided, avoids duplicate FAISS search.

    Returns
    -------
    dict
        Per-k hubness statistics: skewness, histogram, max_count, mean_count.
    """
    t0 = time.time()
    n = id_features.shape[0]

    if knn_indices is None:
        # Need to compute kNN indices from scratch
        max_k = max(k_values)
        features = id_features.float()
        if normalize:
            features = F.normalize(features, p=2, dim=1)
        features_np = features.numpy().astype(np.float32)

        faiss_index = _build_faiss_index(features_np)
        if faiss_index is not None:
            _, knn_indices = faiss_index.search(features_np, max_k + 1)
            knn_indices = knn_indices[:, 1:]  # Remove self-match
        else:
            _, knn_indices = _batched_knn_search(features, features, max_k + 1)
            knn_indices = knn_indices[:, 1:]

    results = {}
    for k in k_values:
        # Count how many times each point appears as a k-NN of another point
        neighbor_indices = knn_indices[:, :k].flatten()
        counts = np.bincount(neighbor_indices, minlength=n)

        # Skewness (manual computation to avoid scipy dependency)
        mean_count = float(np.mean(counts))
        std_count = float(np.std(counts))
        if std_count > 0:
            skewness = float(np.mean(((counts - mean_count) / std_count) ** 3))
        else:
            skewness = 0.0

        hist_counts, hist_edges = _safe_histogram(counts, bins=histogram_bins)

        results[k] = {
            "skewness": skewness,
            "histogram": (hist_counts, hist_edges),
            "max_count": int(np.max(counts)),
            "mean_count": mean_count,
            "std_count": std_count,
        }

    logger.info(
        f"Hubness analysis completed in {time.time() - t0:.1f}s: "
        + ", ".join(f"k={k} skew={results[k]['skewness']:.2f}" for k in k_values)
    )

    return results


def compute_class_separation_analysis(
    id_features: torch.Tensor,
    id_labels: torch.Tensor,
    normalize: bool = True,
) -> dict:
    """Compute class separation metrics (Fisher ratio, within/between-class distances).

    Parameters
    ----------
    id_features : torch.Tensor
        In-distribution features (N, D).
    id_labels : torch.Tensor
        Class labels (N,).
    normalize : bool
        Whether to L2-normalize features.

    Returns
    -------
    dict
        mean_within_cosine_dist, mean_between_cosine_dist, fisher_ratio, per_class_within_dist.
    """
    t0 = time.time()
    features = id_features.float()
    labels = id_labels.long()

    if normalize:
        features = F.normalize(features, p=2, dim=1)

    unique_classes = torch.unique(labels)
    num_classes = len(unique_classes)

    # Compute per-class means
    class_means = torch.zeros(num_classes, features.shape[1])
    class_sizes = torch.zeros(num_classes, dtype=torch.long)
    for i, c in enumerate(unique_classes):
        mask = labels == c
        class_means[i] = features[mask].mean(dim=0)
        class_sizes[i] = mask.sum()

    # Normalize class means for cosine distance computation
    class_means_normed = F.normalize(class_means, p=2, dim=1)

    # Within-class cosine distance: sample pairwise within each class
    max_samples_per_class = 50
    within_dists = []
    per_class_within = {}

    for _i, c in enumerate(unique_classes):
        mask = labels == c
        class_feats = features[mask]
        n_cls = class_feats.shape[0]

        if n_cls < 2:
            continue

        # Subsample if too many
        if n_cls > max_samples_per_class:
            perm = torch.randperm(n_cls)[:max_samples_per_class]
            class_feats = class_feats[perm]

        # Pairwise cosine similarity
        class_feats_normed = F.normalize(class_feats, p=2, dim=1)
        sim_matrix = class_feats_normed @ class_feats_normed.T

        # Extract upper triangle (exclude diagonal)
        n_sub = class_feats_normed.shape[0]
        triu_indices = torch.triu_indices(n_sub, n_sub, offset=1)
        pairwise_sims = sim_matrix[triu_indices[0], triu_indices[1]]
        pairwise_dists = 1.0 - pairwise_sims

        mean_dist = float(pairwise_dists.mean())
        within_dists.append(mean_dist)
        per_class_within[int(c)] = mean_dist

    mean_within = float(np.mean(within_dists)) if within_dists else 0.0

    # Between-class cosine distance: pairwise between class means
    sim_matrix = class_means_normed @ class_means_normed.T
    triu_indices = torch.triu_indices(num_classes, num_classes, offset=1)
    between_sims = sim_matrix[triu_indices[0], triu_indices[1]]
    between_dists = 1.0 - between_sims
    mean_between = float(between_dists.mean())

    # Fisher ratio
    fisher_ratio = mean_between / mean_within if mean_within > 0 else float("inf")

    logger.info(
        f"Class separation analysis completed in {time.time() - t0:.1f}s: "
        f"within={mean_within:.4f}, between={mean_between:.4f}, fisher={fisher_ratio:.2f}"
    )

    return {
        "mean_within_cosine_dist": mean_within,
        "mean_between_cosine_dist": mean_between,
        "fisher_ratio": fisher_ratio,
        "per_class_within_dist": per_class_within,
    }


def compute_feature_norm_analysis(
    id_features: torch.Tensor,
    histogram_bins: int = 200,
) -> dict:
    """Compute feature norm statistics and uniformity.

    Parameters
    ----------
    id_features : torch.Tensor
        In-distribution features (N, D).
    histogram_bins : int
        Number of histogram bins.

    Returns
    -------
    dict
        mean, std, min, max of L2 norms, histogram, and uniformity metric.
    """
    t0 = time.time()
    features = id_features.float()

    # L2 norms
    norms = torch.norm(features, p=2, dim=1)
    norms_np = norms.numpy()

    hist_counts, hist_edges = _safe_histogram(norms_np, bins=histogram_bins)

    # Uniformity (Wang & Isola 2020): log(mean(exp(-2 * ||zi - zj||^2)))
    # Subsample for computational feasibility
    n = features.shape[0]
    subsample_size = min(5000, n)
    if n > subsample_size:
        perm = torch.randperm(n)[:subsample_size]
        feat_sub = features[perm]
    else:
        feat_sub = features

    # Normalize for uniformity computation
    feat_sub_normed = F.normalize(feat_sub, p=2, dim=1)

    # Compute pairwise squared distances in batches to save memory
    uniformity_sum = 0.0
    n_pairs = 0
    batch_size = 1000
    for i in range(0, subsample_size, batch_size):
        end_i = min(i + batch_size, subsample_size)
        chunk = feat_sub_normed[i:end_i]
        # Compute distances to all other points
        sq_dists = 2.0 - 2.0 * (chunk @ feat_sub_normed.T)  # ||zi - zj||^2 for normalized vectors
        # Zero out self-distances
        for j in range(end_i - i):
            sq_dists[j, i + j] = 0.0
        # Accumulate exp(-2 * ||zi - zj||^2), excluding self-pairs
        exp_vals = torch.exp(-2.0 * sq_dists)
        for j in range(end_i - i):
            exp_vals[j, i + j] = 0.0
        uniformity_sum += float(exp_vals.sum())
        n_pairs += (end_i - i) * subsample_size - (end_i - i)  # Exclude self-pairs

    uniformity = float(np.log(uniformity_sum / n_pairs)) if n_pairs > 0 else 0.0

    logger.info(
        f"Feature norm analysis completed in {time.time() - t0:.1f}s: "
        f"mean_norm={float(norms.mean()):.4f}, uniformity={uniformity:.4f}"
    )

    return {
        "mean": float(norms.mean()),
        "std": float(norms.std()),
        "min": float(norms.min()),
        "max": float(norms.max()),
        "histogram": (hist_counts, hist_edges),
        "uniformity": uniformity,
    }


def compute_mahalanobis_diagnostics(
    id_features: torch.Tensor,
    id_labels: torch.Tensor,
    normalize: bool = True,
    regularization: float = 1e-5,
) -> dict:
    """Compute Mahalanobis covariance diagnostics matching MahalanobisDetector.fit().

    Replicates the covariance computation from ood_methods.py and analyzes
    the eigenspectrum to understand numerical conditioning.

    Parameters
    ----------
    id_features : torch.Tensor
        In-distribution features (N, D).
    id_labels : torch.Tensor
        Class labels (N,).
    normalize : bool
        Whether to L2-normalize features (should match detector setting).
    regularization : float
        Regularization added to covariance diagonal (should match detector setting).

    Returns
    -------
    dict
        covariance_eigenvalues, condition_number, effective_rank_cov.
    """
    t0 = time.time()
    features = id_features.float()
    labels = id_labels.long()

    if normalize:
        features = F.normalize(features, p=2, dim=1)

    unique_classes = torch.unique(labels)

    # Compute per-class means (matching MahalanobisDetector.fit)
    class_means = torch.zeros(len(unique_classes), features.shape[1])
    for i, c in enumerate(unique_classes):
        mask = labels == c
        class_means[i] = features[mask].mean(dim=0)

    # Compute shared covariance centered around class means
    centered = torch.zeros_like(features)
    for i, c in enumerate(unique_classes):
        mask = labels == c
        centered[mask] = features[mask] - class_means[i]

    covariance = centered.T @ centered / (len(features) - 1)

    # Eigenvalue analysis BEFORE regularization (to see raw conditioning)
    eigenvalues_raw = torch.linalg.eigvalsh(covariance)
    eigenvalues_raw_np = eigenvalues_raw.numpy()

    # Add regularization (matching detector)
    d = features.shape[1]
    covariance_reg = covariance + regularization * torch.eye(d)

    # Eigenvalue analysis AFTER regularization
    eigenvalues_reg = torch.linalg.eigvalsh(covariance_reg)
    eigenvalues_reg_np = eigenvalues_reg.numpy()

    # Condition number (ratio of largest to smallest eigenvalue)
    condition_number_raw = float(eigenvalues_raw[-1] / eigenvalues_raw[0]) if eigenvalues_raw[0] > 0 else float("inf")
    condition_number_reg = float(eigenvalues_reg[-1] / eigenvalues_reg[0]) if eigenvalues_reg[0] > 0 else float("inf")

    # Effective rank of covariance: exp(entropy of normalized eigenvalues)
    eig_pos = eigenvalues_reg[eigenvalues_reg > 0]
    p = eig_pos / eig_pos.sum()
    entropy = -(p * torch.log(p)).sum()
    effective_rank_cov = float(torch.exp(entropy))

    # Count near-zero eigenvalues (before regularization)
    threshold = eigenvalues_raw[-1] * 1e-10
    n_near_zero = int((eigenvalues_raw < threshold).sum())

    logger.info(
        f"Mahalanobis diagnostics completed in {time.time() - t0:.1f}s: "
        f"cond_raw={condition_number_raw:.2e}, cond_reg={condition_number_reg:.2e}, "
        f"eff_rank_cov={effective_rank_cov:.1f}/{d}, near_zero_eig={n_near_zero}"
    )

    return {
        "covariance_eigenvalues_raw": eigenvalues_raw_np,
        "covariance_eigenvalues_regularized": eigenvalues_reg_np,
        "condition_number_raw": condition_number_raw,
        "condition_number_regularized": condition_number_reg,
        "effective_rank_cov": effective_rank_cov,
        "n_near_zero_eigenvalues": n_near_zero,
        "regularization": regularization,
    }


# ---------------------------------------------------------------------------
# High-level runner: execute multiple analyses on pre-extracted features
# ---------------------------------------------------------------------------

_ANALYSIS_DISPATCH = {
    "svd": "_run_svd",
    "class_separation": "_run_class_separation",
    "feature_norms": "_run_feature_norms",
    "mahalanobis": "_run_mahalanobis",
    "hubness": "_run_hubness",
}

_DEFAULT_ANALYSES = ["svd", "class_separation", "feature_norms", "mahalanobis"]


def _run_svd(features, labels, log_dict, prefix):
    result = compute_svd_analysis(features, normalize=False)
    d = features.shape[1]
    log_dict[f"{prefix}/svd/effective_rank"] = result["effective_rank"]
    log_dict[f"{prefix}/svd/effective_rank_ratio"] = result["effective_rank"] / d
    evr = result["explained_variance_ratio"]
    cumvar = np.cumsum(evr)
    for pct in (50, 90, 95, 99):
        n_components = int(np.searchsorted(cumvar, pct / 100.0) + 1)
        log_dict[f"{prefix}/svd/components_for_{pct}pct_var"] = n_components


def _run_class_separation(features, labels, log_dict, prefix):
    result = compute_class_separation_analysis(features, labels, normalize=False)
    log_dict[f"{prefix}/class_sep/fisher_ratio"] = result["fisher_ratio"]
    log_dict[f"{prefix}/class_sep/mean_within_cosine_dist"] = result["mean_within_cosine_dist"]
    log_dict[f"{prefix}/class_sep/mean_between_cosine_dist"] = result["mean_between_cosine_dist"]


def _run_feature_norms(features, labels, log_dict, prefix):
    result = compute_feature_norm_analysis(features)
    log_dict[f"{prefix}/feature_norms/uniformity"] = result["uniformity"]
    log_dict[f"{prefix}/feature_norms/mean"] = result["mean"]
    log_dict[f"{prefix}/feature_norms/std"] = result["std"]
    log_dict[f"{prefix}/feature_norms/cv"] = result["std"] / result["mean"] if result["mean"] > 0 else 0.0


def _run_mahalanobis(features, labels, log_dict, prefix):
    result = compute_mahalanobis_diagnostics(features, labels, normalize=False)
    log_dict[f"{prefix}/mahalanobis/condition_number_raw"] = result["condition_number_raw"]
    log_dict[f"{prefix}/mahalanobis/condition_number_reg"] = result["condition_number_regularized"]
    log_dict[f"{prefix}/mahalanobis/effective_rank_cov"] = result["effective_rank_cov"]
    log_dict[f"{prefix}/mahalanobis/n_near_zero_eig"] = result["n_near_zero_eigenvalues"]


def _run_hubness(features, labels, log_dict, prefix):
    result = compute_hubness_analysis(features, k_values=[10, 50], normalize=False)
    for k, stats in result.items():
        log_dict[f"{prefix}/hubness/k{k}/skewness"] = stats["skewness"]


def run_feature_analysis(features_dict, analyses=None):
    """Run feature analysis metrics on pre-extracted features.

    Parameters
    ----------
    features_dict : dict[str, tuple[Tensor, Tensor]]
        {pool_name: (features, labels)} from extract_features().
        Features are expected to be L2-normalized.
    analyses : list[str], optional
        Which analyses to run. Default: ["svd", "class_separation",
        "feature_norms", "mahalanobis"]. Also supports "hubness"
        (expensive, O(N^2) without FAISS).

    Returns
    -------
    log_dict : dict[str, float]
        {f"{pool_name}/{metric_key}": value} for wandb logging.
    duration : float
        Total wall-clock time in seconds.
    """
    if analyses is None:
        analyses = list(_DEFAULT_ANALYSES)

    t0 = time.time()
    log_dict = {}

    for pool_name, (features, labels) in sorted(features_dict.items()):
        logger.info(f"Feature analysis [{pool_name}]: features {features.shape}, running {analyses}")
        prefix = pool_name
        for analysis_name in analyses:
            if analysis_name not in _ANALYSIS_DISPATCH:
                logger.warning(f"Unknown feature analysis: {analysis_name!r}, skipping")
                continue
            dispatch_name = _ANALYSIS_DISPATCH[analysis_name]
            fn = globals()[dispatch_name]
            try:
                fn(features, labels, log_dict, prefix)
            except Exception:
                logger.exception(f"Feature analysis [{pool_name}] {analysis_name} failed")

    # Filter out inf/nan values
    log_dict = {k: v for k, v in log_dict.items() if isinstance(v, (int, float)) and np.isfinite(v)}

    duration = time.time() - t0
    logger.info(f"Feature analysis completed in {duration:.1f}s, {len(log_dict)} metrics")
    return log_dict, duration
