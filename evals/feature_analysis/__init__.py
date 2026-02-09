"""
Feature Space Analysis for investigating OOD detection behavior.

Computes geometric and statistical properties of encoder feature spaces to
understand why kNN-based OOD detection degrades at higher k for certain
self-supervised methods (Bootleg, I-JEPA) while Mahalanobis remains stable.

Analyses:
- kNN distance distributions (ID vs OOD, across k values)
- SVD / effective rank of feature space
- Hubness (skewness of k-occurrence distribution)
- Class separation (Fisher ratio, within/between-class cosine distances)
- Feature norms and uniformity
- Mahalanobis covariance diagnostics (eigenspectrum, condition number)
"""
