"""
OOD detection metrics.

Implements standard metrics for evaluating OOD detection performance:
- AUROC: Area under ROC curve
- FPR@95%TPR: False positive rate at 95% true positive rate
- AUPR: Area under precision-recall curve (for both in and out)
"""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve


def compute_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """
    Compute Area Under the ROC Curve (AUROC).

    Parameters
    ----------
    id_scores : np.ndarray
        OOD scores for in-distribution samples. Higher = more likely OOD.
    ood_scores : np.ndarray
        OOD scores for out-of-distribution samples. Higher = more likely OOD.

    Returns
    -------
    float
        AUROC score in [0, 1]. Higher is better.
    """
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    return roc_auc_score(labels, scores)


def compute_fpr_at_tpr(id_scores: np.ndarray, ood_scores: np.ndarray, tpr_target: float = 0.95) -> float:
    """
    Compute False Positive Rate at a specified True Positive Rate.

    Parameters
    ----------
    id_scores : np.ndarray
        OOD scores for in-distribution samples. Higher = more likely OOD.
    ood_scores : np.ndarray
        OOD scores for out-of-distribution samples. Higher = more likely OOD.
    tpr_target : float, default=0.95
        Target true positive rate (OOD recall).

    Returns
    -------
    float
        FPR at the specified TPR. Lower is better.
    """
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    fpr, tpr, _ = roc_curve(labels, scores)

    # Find threshold where TPR >= target, then get corresponding FPR
    # We want the lowest FPR where TPR is still >= target
    idx = np.argmax(tpr >= tpr_target)
    if tpr[idx] >= tpr_target:
        return fpr[idx]
    else:
        # If we can't achieve target TPR, return 1.0
        return 1.0


def compute_aupr(id_scores: np.ndarray, ood_scores: np.ndarray, positive_class: str = "ood") -> float:
    """
    Compute Area Under the Precision-Recall Curve (AUPR).

    Parameters
    ----------
    id_scores : np.ndarray
        OOD scores for in-distribution samples.
    ood_scores : np.ndarray
        OOD scores for out-of-distribution samples.
    positive_class : str, default="ood"
        Which class to treat as positive. Either "ood" or "in".

    Returns
    -------
    float
        AUPR score in [0, 1]. Higher is better.
    """
    if positive_class == "ood":
        labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        scores = np.concatenate([id_scores, ood_scores])
    elif positive_class == "in":
        labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
        scores = np.concatenate([-id_scores, -ood_scores])  # Flip scores for "in" as positive
    else:
        raise ValueError(f"positive_class must be 'ood' or 'in', got '{positive_class}'")

    precision, recall, _ = precision_recall_curve(labels, scores)
    return auc(recall, precision)


def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    """
    Compute all OOD detection metrics.

    Parameters
    ----------
    id_scores : np.ndarray
        OOD scores for in-distribution samples. Higher = more likely OOD.
    ood_scores : np.ndarray
        OOD scores for out-of-distribution samples. Higher = more likely OOD.

    Returns
    -------
    dict
        Dictionary containing:
        - auroc: Area under ROC curve
        - fpr95: False positive rate at 95% true positive rate
        - aupr_out: AUPR with OOD as positive class
        - aupr_in: AUPR with in-distribution as positive class
    """
    id_scores = np.asarray(id_scores)
    ood_scores = np.asarray(ood_scores)

    return {
        "auroc": compute_auroc(id_scores, ood_scores),
        "fpr95": compute_fpr_at_tpr(id_scores, ood_scores, tpr_target=0.95),
        "aupr_out": compute_aupr(id_scores, ood_scores, positive_class="ood"),
        "aupr_in": compute_aupr(id_scores, ood_scores, positive_class="in"),
    }
