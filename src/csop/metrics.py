import numpy as np
from typing import Optional, Union

def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """D_KL(p || q) for discrete distributions with smoothing."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0)
    q = np.clip(np.asarray(q, dtype=float), eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def novelty_kl(pi_c: np.ndarray, pi: np.ndarray, eps: float = 1e-12) -> float:
    """
    Compute KL divergence novelty for single state.
    N(C;s) = D_KL(pi_C(·|s) || pi(·|s))
    """
    return kl_divergence(pi_c, pi, eps)


def novelty_per_state(
    pi_c: np.ndarray, pi: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Compute novelty for each state.
    pi_c, pi: shape (n_states, n_actions)
    Returns: shape (n_states,) array of per-state KL divergences.
    """
    pi_c = np.asarray(pi_c, dtype=float)
    pi = np.asarray(pi, dtype=float)

    if pi_c.ndim == 1:
        return np.array([novelty_kl(pi_c, pi, eps)])

    n_states = pi_c.shape[0]
    novelties = np.zeros(n_states)
    for s in range(n_states):
        novelties[s] = novelty_kl(pi_c[s], pi[s], eps)
    return novelties


def aggregate_novelty(
    pi_c: np.ndarray,
    pi: np.ndarray,
    d: Optional[np.ndarray] = None,
    eps: float = 1e-12,
) -> float:
    """
    Aggregate novelty over state distribution d.
    N_bar(C) = E_{s~d}[N(C;s)]

    pi_c, pi: shape (n_states, n_actions) or (n_actions,)
    d: state distribution, shape (n_states,). If None, uniform.
    Returns: scalar aggregate novelty.
    """
    pi_c = np.asarray(pi_c, dtype=float)
    pi = np.asarray(pi, dtype=float)

    if pi_c.ndim == 1:
        return novelty_kl(pi_c, pi, eps)

    n_states = pi_c.shape[0]
    if d is None:
        d = np.ones(n_states) / n_states
    else:
        d = np.asarray(d, dtype=float)
        d = d / d.sum()

    per_state = novelty_per_state(pi_c, pi, eps)
    return float(np.dot(d, per_state))


def selection_score(
    A: float,
    N: float,
    A_bar: float,
    novelty: float,
    alpha: float = 1.0,
) -> float:
    """
    Recommended selection score instance (v1):
    S(o,C) = (A/A_bar) * log(1+N) * exp(-alpha * novelty)

    A: assembly proxy for output o
    N: repeatability proxy for output o
    A_bar: baseline expected assembly under pi
    novelty: aggregate novelty N_bar(C)
    alpha: novelty penalty coefficient
    """
    A_bar = max(float(A_bar), 1e-12)
    return (float(A) / A_bar) * np.log1p(float(N)) * np.exp(-alpha * float(novelty))


def selection_score_family(
    A: float,
    N: float,
    A_bar: float,
    novelty: float,
    variant: str = "v1",
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """
    Selection score family with multiple variants.

    Variants:
    - "v1": (A/A_bar) * log(1+N) * exp(-alpha * novelty)  [default]
    - "v2": (A/A_bar) * N^beta * exp(-alpha * novelty)
    - "linear": (A/A_bar) * (1 + beta*N) * (1 - alpha*novelty)
    """
    A_bar = max(float(A_bar), 1e-12)
    A_ratio = float(A) / A_bar

    if variant == "v1":
        return A_ratio * np.log1p(float(N)) * np.exp(-alpha * float(novelty))
    elif variant == "v2":
        return A_ratio * (float(N) ** beta) * np.exp(-alpha * float(novelty))
    elif variant == "linear":
        novelty_term = max(0.0, 1.0 - alpha * float(novelty))
        return A_ratio * (1.0 + beta * float(N)) * novelty_term
    else:
        raise ValueError(f"Unknown variant: {variant}")
