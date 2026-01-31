"""
Repeatability proxy library N(o).

Repeatability measures how often a particular output appears across trials.
Higher N indicates the output is reliably produced, not accidental.
"""

import hashlib
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class RepeatabilityEstimator(ABC):
    """Abstract base class for repeatability estimators."""

    @abstractmethod
    def fit(self, outputs: List[Any]) -> "RepeatabilityEstimator":
        """Fit the estimator to a collection of outputs."""
        pass

    @abstractmethod
    def score(self, output: Any) -> float:
        """Compute repeatability score for a single output."""
        pass

    @abstractmethod
    def score_all(self, outputs: List[Any]) -> np.ndarray:
        """Compute repeatability scores for all outputs."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Estimator name."""
        pass


class HashCountEstimator(RepeatabilityEstimator):
    """
    Repeatability via hashing and counting.
    N(o) = count of outputs that hash to same value.
    """

    def __init__(self, hash_func: Optional[callable] = None):
        self.hash_func = hash_func or self._default_hash
        self.counts: Counter = Counter()
        self.total: int = 0

    @property
    def name(self) -> str:
        return "hash_count"

    def _default_hash(self, output: Any) -> str:
        """Default hash function using repr and SHA256."""
        s = repr(output)
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    def fit(self, outputs: List[Any]) -> "HashCountEstimator":
        self.counts = Counter(self.hash_func(o) for o in outputs)
        self.total = len(outputs)
        return self

    def score(self, output: Any) -> float:
        h = self.hash_func(output)
        return float(self.counts.get(h, 0))

    def score_all(self, outputs: List[Any]) -> np.ndarray:
        return np.array([self.score(o) for o in outputs])


class ClusterEstimator(RepeatabilityEstimator):
    """
    Repeatability via distance-based clustering.
    N(o) = size of cluster containing o.

    For numeric vectors, uses Euclidean distance.
    Falls back to equality for non-numeric types.
    """

    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
        self.clusters: List[Tuple[Any, List[int]]] = []
        self.outputs: List[Any] = []

    @property
    def name(self) -> str:
        return "cluster"

    def _distance(self, a: Any, b: Any) -> float:
        """Compute distance between two outputs."""
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            return float(np.linalg.norm(a - b))
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            try:
                return float(np.linalg.norm(np.array(a) - np.array(b)))
            except (ValueError, TypeError):
                return 0.0 if a == b else float("inf")
        return 0.0 if a == b else float("inf")

    def fit(self, outputs: List[Any]) -> "ClusterEstimator":
        self.outputs = outputs
        self.clusters = []

        for i, o in enumerate(outputs):
            assigned = False
            for centroid, members in self.clusters:
                if self._distance(o, centroid) <= self.threshold:
                    members.append(i)
                    assigned = True
                    break
            if not assigned:
                self.clusters.append((o, [i]))

        return self

    def score(self, output: Any) -> float:
        for centroid, members in self.clusters:
            if self._distance(output, centroid) <= self.threshold:
                return float(len(members))
        return 1.0

    def score_all(self, outputs: List[Any]) -> np.ndarray:
        return np.array([self.score(o) for o in outputs])


class BinomialEstimator(RepeatabilityEstimator):
    """
    Repeatability with confidence intervals via binomial model.
    Assumes outputs are binary success/fail or match/no-match.

    Provides N(o) as count plus confidence interval.
    """

    def __init__(self, confidence: float = 0.95):
        self.confidence = confidence
        self.hash_func = lambda o: repr(o)
        self.counts: Counter = Counter()
        self.total: int = 0

    @property
    def name(self) -> str:
        return "binomial"

    def fit(self, outputs: List[Any]) -> "BinomialEstimator":
        self.counts = Counter(self.hash_func(o) for o in outputs)
        self.total = len(outputs)
        return self

    def score(self, output: Any) -> float:
        h = self.hash_func(output)
        return float(self.counts.get(h, 0))

    def score_all(self, outputs: List[Any]) -> np.ndarray:
        return np.array([self.score(o) for o in outputs])

    def confidence_interval(self, output: Any) -> Tuple[float, float]:
        """Compute Wilson score confidence interval for proportion."""
        n = self.total
        if n == 0:
            return (0.0, 0.0)

        k = self.score(output)
        p_hat = k / n

        # Wilson score interval
        z = self._z_score(self.confidence)
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        spread = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n) / denom

        return (max(0, center - spread), min(1, center + spread))

    def _z_score(self, confidence: float) -> float:
        """Approximate z-score for given confidence level."""
        # Common values
        z_table = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        return z_table.get(confidence, 1.96)


class BootstrapEstimator(RepeatabilityEstimator):
    """
    Repeatability with bootstrap confidence intervals.
    More robust for small samples and arbitrary distributions.
    """

    def __init__(self, n_bootstrap: int = 1000, confidence: float = 0.95):
        self.n_bootstrap = n_bootstrap
        self.confidence = confidence
        self.hash_func = lambda o: repr(o)
        self.counts: Counter = Counter()
        self.outputs: List[Any] = []

    @property
    def name(self) -> str:
        return "bootstrap"

    def fit(self, outputs: List[Any]) -> "BootstrapEstimator":
        self.outputs = outputs
        self.counts = Counter(self.hash_func(o) for o in outputs)
        return self

    def score(self, output: Any) -> float:
        h = self.hash_func(output)
        return float(self.counts.get(h, 0))

    def score_all(self, outputs: List[Any]) -> np.ndarray:
        return np.array([self.score(o) for o in outputs])

    def confidence_interval(
        self, output: Any, rng: Optional[np.random.Generator] = None
    ) -> Tuple[float, float]:
        """Compute bootstrap confidence interval for count."""
        if rng is None:
            rng = np.random.default_rng()

        n = len(self.outputs)
        if n == 0:
            return (0.0, 0.0)

        h = self.hash_func(output)
        bootstrap_counts = []

        # Convert to numpy array for efficient sampling
        outputs_arr = np.array(self.outputs, dtype=object)

        for _ in range(self.n_bootstrap):
            indices = rng.choice(n, size=n, replace=True)
            sample = [outputs_arr[i] for i in indices]
            sample_counts = Counter(self.hash_func(o) for o in sample)
            bootstrap_counts.append(sample_counts.get(h, 0))

        alpha = 1 - self.confidence
        lower = np.percentile(bootstrap_counts, 100 * alpha / 2)
        upper = np.percentile(bootstrap_counts, 100 * (1 - alpha / 2))

        return (float(lower), float(upper))


# Registry
ESTIMATOR_REGISTRY: Dict[str, type] = {
    "hash_count": HashCountEstimator,
    "cluster": ClusterEstimator,
    "binomial": BinomialEstimator,
    "bootstrap": BootstrapEstimator,
}


def get_estimator(name: str, **kwargs) -> RepeatabilityEstimator:
    """Factory function to get an estimator by name."""
    if name not in ESTIMATOR_REGISTRY:
        raise ValueError(
            f"Unknown estimator: {name}. Available: {list(ESTIMATOR_REGISTRY.keys())}"
        )
    return ESTIMATOR_REGISTRY[name](**kwargs)


def compute_repeatability(
    outputs: List[Any], estimator: str = "hash_count", **kwargs
) -> np.ndarray:
    """Convenience function to compute repeatability scores."""
    est = get_estimator(estimator, **kwargs)
    est.fit(outputs)
    return est.score_all(outputs)


def summarize_repeatability(
    outputs: List[Any], estimator: str = "hash_count", **kwargs
) -> Dict[str, float]:
    """Compute summary statistics for repeatability."""
    scores = compute_repeatability(outputs, estimator, **kwargs)
    return {
        "mean_N": float(np.mean(scores)),
        "std_N": float(np.std(scores)),
        "max_N": float(np.max(scores)),
        "unique_count": len(set(repr(o) for o in outputs)),
        "total_count": len(outputs),
    }
