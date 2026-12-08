"""
Representation-similarity primitives.

* ``compute_rdm`` / ``rsa_from_rdms`` / ``compute_rsa``: Spearman correlation between
  two (1 - Pearson) representational dissimilarity matrices built over a shared
  stimulus set.
* ``linear_cka``: Centered Kernel Alignment between two (N, D) matrices via the
  Gram-trace identity.

Both are invariant to orthogonal rotation of either representation.
"""

from typing import Dict

import numpy as np
import torch
from scipy.stats import spearmanr


def compute_rdm(x: np.ndarray) -> np.ndarray:
    """(1 - Pearson) RDM upper triangle, shape ``(n*(n-1)/2,)``.

    Built once per representation; reuse across pairwise RSA comparisons by
    composing with ``rsa_from_rdms``. This avoids the O(L^2) RDM rebuilds
    you'd get from calling ``compute_rsa`` in a layer-pair loop.
    """
    t = torch.from_numpy(x).double()
    t = t - t.mean(dim=1, keepdim=True)
    t = t / t.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim = t @ t.T
    rdm = 1.0 - sim
    iu = torch.triu_indices(rdm.shape[0], rdm.shape[0], offset=1)
    return rdm[iu[0], iu[1]].numpy()


def rsa_from_rdms(rdm_a: np.ndarray, rdm_b: np.ndarray) -> float:
    """Spearman correlation between two flattened upper-triangular RDMs."""
    rho, _ = spearmanr(rdm_a, rdm_b)
    return float(rho)


def compute_rsa(
    features: np.ndarray,
    responses: np.ndarray,
    max_stimuli: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Spearman correlation between two (1 - Pearson) RDMs over shared stimuli.

    RDMs are basis-invariant: any rotation of either feature space leaves
    pairwise distances unchanged, so this works for arbitrary model pairs
    without alignment.

    Parameters
    ----------
    features : (N, D)
    responses : (N, V)
    max_stimuli : int
        Cap on stimuli used (RDM construction is O(N^2) memory).
    seed : int
    """
    n = min(features.shape[0], responses.shape[0])
    if n < 10:
        return {"rsa_spearman": float("nan"), "n_stimuli": n}
    if n > max_stimuli:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_stimuli, replace=False)
        features = features[idx]
        responses = responses[idx]
        n = max_stimuli

    rdm_a = compute_rdm(features)
    rdm_b = compute_rdm(responses)
    return {"rsa_spearman": rsa_from_rdms(rdm_a, rdm_b), "n_stimuli": n}


def linear_cka(X, Y, eps: float = 1e-10) -> float:
    """Linear CKA between two (N, D) matrices via the Gram-trace identity.

    Avoids materialising the N x N kernel; works for either ``np.ndarray`` or
    ``torch.Tensor`` inputs. Result is in [0, 1].
    """
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    if isinstance(Y, np.ndarray):
        Y = torch.from_numpy(Y)
    X = X.float()
    Y = Y.float()
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    YtX = Yc.T @ Xc
    hsic_xy = (YtX * YtX).sum()
    hsic_xx = (XtX * XtX).sum()
    hsic_yy = (YtY * YtY).sum()
    return float(hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + eps))
