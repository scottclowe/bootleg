import torch.nn.functional as F


def apply_standardization(tensors, method, eps=1e-05):
    """Apply standardization to a list of tensors.

    Args:
        tensors: List of tensors to standardize, each with shape (..., features)
        method: Standardization method to use. Options:
            - "layer_norm": Layer normalization across the last dimension
            - "instance_norm": Instance normalization across the token dimension
            - "vector_norm": L2 normalize each vector to unit length
            - "vector_norm_scale_sqrt": L2 normalize then scale by sqrt(dim)
            - "noop": No standardization
        eps: Small constant for numerical stability

    Returns:
        List of standardized tensors
    """
    if method == "layer_norm":
        return [F.layer_norm(h, (h.size(-1),), eps=eps) for h in tensors]
    elif method == "instance_norm":
        # Instance norm: normalize each sample's features independently
        # Shape: (batch, tokens, features) -> transpose to (batch, features, tokens)
        return [F.instance_norm(h.transpose(-1, -2)).transpose(-1, -2) for h in tensors]
    elif method == "vector_norm":
        return [F.normalize(h, dim=-1, eps=eps) for h in tensors]
    elif method == "vector_norm_scale_sqrt":
        return [F.normalize(h, dim=-1, eps=eps) * (h.size(-1) ** 0.5) for h in tensors]
    elif method == "noop":
        return tensors
    else:
        raise ValueError(f"Unknown standardization method: {method}")
