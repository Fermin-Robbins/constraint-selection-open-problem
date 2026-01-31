import numpy as np
from typing import Optional

def apply_mask(pi: np.ndarray, mask: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Apply multiplicative mask to a discrete policy.
    pi: shape (n_actions,) or (n_states, n_actions), sums to 1 along last axis
    mask: same shape as pi, values in (0, 1]
    Returns masked policy with full support (>= eps) and sums to 1.
    """
    pi = np.asarray(pi, dtype=float)
    mask = np.asarray(mask, dtype=float)
    masked = pi * mask
    masked = np.clip(masked, eps, None)
    masked = masked / masked.sum(axis=-1, keepdims=True)
    return masked


def softban_mask(cost: np.ndarray, lam: float) -> np.ndarray:
    """
    Soft ban mask: m_lam = exp(-lam * cost).
    cost: array of costs in [0, +inf), shape (n_actions,) or (n_states, n_actions)
    lam: constraint intensity parameter >= 0
    """
    cost = np.asarray(cost, dtype=float)
    return np.exp(-np.clip(lam * cost, 0, 700))


def topk_cost(pi: np.ndarray, k: int) -> np.ndarray:
    """
    Top-k discouragement cost: c(a) = 1 if a in top-k actions by pi, else 0.
    pi: shape (n_actions,) or (n_states, n_actions)
    k: number of top actions to penalize
    Returns cost array of same shape as pi.
    """
    pi = np.asarray(pi, dtype=float)
    if pi.ndim == 1:
        threshold = np.partition(pi, -k)[-k] if k < len(pi) else pi.min()
        return (pi >= threshold).astype(float)
    else:
        n_states, n_actions = pi.shape
        cost = np.zeros_like(pi)
        k = min(k, n_actions)
        for s in range(n_states):
            threshold = np.partition(pi[s], -k)[-k]
            cost[s] = (pi[s] >= threshold).astype(float)
        return cost


def topk_discouragement_mask(pi: np.ndarray, k: int, lam: float) -> np.ndarray:
    """
    Top-k discouragement mask: discourage the top-k most likely actions.
    Combines topk_cost with softban_mask.
    """
    cost = topk_cost(pi, k)
    return softban_mask(cost, lam)


def combined_mask(
    pi: np.ndarray,
    cost: Optional[np.ndarray] = None,
    topk: Optional[int] = None,
    lam: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Combine multiple mask types into a single mask.
    pi: baseline policy
    cost: explicit cost array (used with softban)
    topk: if set, add top-k discouragement
    lam: intensity parameter for all mask components
    Returns combined mask in (0, 1].
    """
    mask = np.ones_like(pi)
    if cost is not None:
        mask = mask * softban_mask(cost, lam)
    if topk is not None:
        mask = mask * topk_discouragement_mask(pi, topk, lam)
    return np.clip(mask, eps, 1.0)
