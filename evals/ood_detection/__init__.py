"""
OOD (Out-of-Distribution) Detection Evaluation for Bootleg.

This module implements OOD detection evaluation comparing Bootleg (hidden layer self-distillation)
against I-JEPA (final layer self-distillation), MAE (pixel reconstruction), and supervised ViTs.

Key hypothesis: Bootleg's multi-layer hidden targets create embeddings better suited for OOD
detection, especially when using hidden layer representations.

Methods implemented:
- Mahalanobis++ Distance: L2-normalized Mahalanobis distance with per-class means + shared covariance
- Deep k-NN: k-th nearest neighbor distance (distribution-free)
- Energy Score: Temperature-scaled logsumexp of logits (requires classifier)

Metrics:
- AUROC: Area under ROC curve (primary)
- FPR@95%TPR: False positive rate at 95% true positive rate
- AUPR: Area under precision-recall curve
"""

from . import eval as ood_eval
from .metrics import compute_ood_metrics
from .ood_methods import EnergyDetector, KNNDetector, MahalanobisDetector
