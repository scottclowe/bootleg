"""
OOD detection methods.

Implements:
- MahalanobisDetector: Mahalanobis++ distance (L2-normalized features)
- KNNDetector: Deep k-NN distance
- EnergyDetector: Energy score from classifier logits
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class MahalanobisDetector:
    """
    Mahalanobis++ distance-based OOD detector.

    Uses L2-normalized features before computing Mahalanobis distance.
    Fits per-class means and a shared covariance matrix on ID training data.
    Score = minimum Mahalanobis distance to any class mean.

    References
    ----------
    - "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks"
      Lee et al., NeurIPS 2018
    - "Mahalanobis Distance-based Feature Extraction for Out-of-Distribution Detection"
      Ren et al., ICLR 2021 (Mahalanobis++ with L2 normalization)
    """

    def __init__(self, normalize: bool = True, regularization: float = 1e-5):
        """
        Parameters
        ----------
        normalize : bool, default=True
            Whether to L2-normalize features before computing Mahalanobis distance.
        regularization : float, default=1e-5
            Regularization added to covariance diagonal for numerical stability.
        """
        self.normalize = normalize
        self.regularization = regularization
        self.class_means = None
        self.precision = None
        self.is_fitted = False

    def fit(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Fit the detector on in-distribution training data.

        Parameters
        ----------
        features : torch.Tensor
            Feature vectors of shape (N, D).
        labels : torch.Tensor
            Class labels of shape (N,).
        """
        features = features.float()
        labels = labels.long()

        if self.normalize:
            features = F.normalize(features, p=2, dim=1)

        unique_classes = torch.unique(labels)
        num_classes = len(unique_classes)
        feature_dim = features.shape[1]

        # Compute per-class means
        class_means = torch.zeros(num_classes, feature_dim, dtype=features.dtype, device=features.device)
        for i, c in enumerate(unique_classes):
            mask = labels == c
            class_means[i] = features[mask].mean(dim=0)

        # Compute shared covariance (centered around class means)
        centered = torch.zeros_like(features)
        for i, c in enumerate(unique_classes):
            mask = labels == c
            centered[mask] = features[mask] - class_means[i]

        covariance = centered.T @ centered / (len(features) - 1)

        # Add regularization for numerical stability
        covariance += self.regularization * torch.eye(feature_dim, device=covariance.device, dtype=covariance.dtype)

        # Compute precision matrix (inverse covariance)
        try:
            precision = torch.linalg.inv(covariance)
        except RuntimeError:
            logger.warning("Covariance matrix is singular, using pseudo-inverse")
            precision = torch.linalg.pinv(covariance)

        self.class_means = class_means.cpu()
        self.precision = precision.cpu()
        self.is_fitted = True

    def score(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute OOD scores for samples.

        Parameters
        ----------
        features : torch.Tensor
            Feature vectors of shape (N, D).

        Returns
        -------
        torch.Tensor
            OOD scores of shape (N,). Higher = more likely OOD.
        """
        if not self.is_fitted:
            raise RuntimeError("Detector must be fitted before scoring")

        features = features.float().cpu()
        if self.normalize:
            features = F.normalize(features, p=2, dim=1)

        num_samples = features.shape[0]
        num_classes = self.class_means.shape[0]

        # Compute Mahalanobis distance to each class mean
        distances = torch.zeros(num_samples, num_classes)
        for i in range(num_classes):
            diff = features - self.class_means[i]
            # Mahalanobis distance: sqrt((x-mu)^T * P * (x-mu))
            maha = torch.sum(diff @ self.precision * diff, dim=1)
            distances[:, i] = maha

        # Return minimum distance (closest class)
        min_distances, _ = distances.min(dim=1)
        return min_distances


class KNNDetector:
    """
    Deep k-NN OOD detector.

    Uses k-th nearest neighbor distance in feature space.
    Distribution-free approach that doesn't assume Gaussian features.

    References
    ----------
    - "Deep Nearest Neighbor Anomaly Detection" Sun et al., 2022
    """

    def __init__(self, k: int = 50, normalize: bool = True, use_faiss: bool = True):
        """
        Parameters
        ----------
        k : int, default=50
            Number of nearest neighbors.
        normalize : bool, default=True
            Whether to L2-normalize features.
        use_faiss : bool, default=True
            Whether to use FAISS for efficient k-NN search (if available).
        """
        self.k = k
        self.normalize = normalize
        self.use_faiss = use_faiss
        self.train_features = None
        self.faiss_index = None
        self.is_fitted = False

    def fit(self, features: torch.Tensor, labels: Optional[torch.Tensor] = None) -> None:
        """
        Fit the detector on in-distribution training data.

        Parameters
        ----------
        features : torch.Tensor
            Feature vectors of shape (N, D).
        labels : torch.Tensor, optional
            Class labels (not used for k-NN, included for API consistency).
        """
        features = features.float()
        if self.normalize:
            features = F.normalize(features, p=2, dim=1)

        features_np = features.cpu().numpy().astype(np.float32)

        if self.use_faiss:
            try:
                import faiss

                # Create FAISS index
                d = features_np.shape[1]
                if self.normalize:
                    # Use inner product (equivalent to L2 distance for normalized vectors)
                    self.faiss_index = faiss.IndexFlatIP(d)
                else:
                    self.faiss_index = faiss.IndexFlatL2(d)

                self.faiss_index.add(features_np)
                self.train_features = None  # Don't need to store features when using FAISS
                logger.info(f"FAISS index created with {self.faiss_index.ntotal} vectors")
            except ImportError:
                logger.warning("FAISS not available, falling back to torch k-NN (slower)")
                self.use_faiss = False
                self.train_features = features.cpu()
        else:
            self.train_features = features.cpu()

        self.is_fitted = True

    def score(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute OOD scores for samples.

        Parameters
        ----------
        features : torch.Tensor
            Feature vectors of shape (N, D).

        Returns
        -------
        torch.Tensor
            OOD scores of shape (N,). Higher = more likely OOD.
        """
        if not self.is_fitted:
            raise RuntimeError("Detector must be fitted before scoring")

        features = features.float()
        if self.normalize:
            features = F.normalize(features, p=2, dim=1)

        features_np = features.cpu().numpy().astype(np.float32)

        if self.faiss_index is not None:
            # Use FAISS for k-NN search
            if self.normalize:
                # For inner product, FAISS returns similarity (higher = closer)
                # So we need to negate to get distance-like scores
                similarities, _ = self.faiss_index.search(features_np, self.k)
                distances = -similarities[:, -1]  # k-th nearest neighbor (highest distance)
            else:
                distances, _ = self.faiss_index.search(features_np, self.k)
                distances = distances[:, -1]  # k-th nearest neighbor distance

            return torch.from_numpy(distances)
        else:
            # Fallback to torch k-NN
            features_cpu = features.cpu()
            train_features = self.train_features

            # Compute all pairwise distances
            # For normalized vectors: ||a - b||^2 = 2 - 2*a.b
            if self.normalize:
                similarities = features_cpu @ train_features.T
                # Convert to distance-like: higher distance = more different
                dists = -similarities
            else:
                # Compute L2 distances: ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a.b
                a_sq = (features_cpu**2).sum(dim=1, keepdim=True)
                b_sq = (train_features**2).sum(dim=1).unsqueeze(0)
                dists = a_sq + b_sq - 2 * features_cpu @ train_features.T

            # Get k-th smallest distance (0-indexed, so k-1)
            kth_distances, _ = dists.topk(self.k, dim=1, largest=False)
            return kth_distances[:, -1]


class EnergyDetector:
    """
    Energy score OOD detector.

    Uses the energy score derived from classifier logits:
    E(x) = -T * log(sum_i exp(f_i(x) / T))

    Lower energy = more confident prediction = more likely in-distribution.
    Returns negative energy as OOD score (higher = more likely OOD).

    References
    ----------
    - "Energy-based Out-of-distribution Detection" Liu et al., NeurIPS 2020
    """

    def __init__(self, temperature: float = 1.0):
        """
        Parameters
        ----------
        temperature : float, default=1.0
            Temperature scaling for logits. Higher T = softer probabilities.
        """
        self.temperature = temperature

    def fit(self, features: torch.Tensor = None, labels: torch.Tensor = None) -> None:
        """
        Energy detector doesn't require fitting.

        Included for API consistency with other detectors.
        """
        pass

    def score(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute OOD scores from classifier logits.

        Parameters
        ----------
        logits : torch.Tensor
            Classifier logits of shape (N, num_classes).

        Returns
        -------
        torch.Tensor
            OOD scores of shape (N,). Higher = more likely OOD.
        """
        # Energy = -T * logsumexp(logits / T)
        # Return negative energy so higher = more OOD
        scaled_logits = logits.float() / self.temperature
        energy = -self.temperature * torch.logsumexp(scaled_logits, dim=1)
        return energy  # Already negative energy, so higher = more OOD
