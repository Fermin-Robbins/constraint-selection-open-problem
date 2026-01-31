import numpy as np
import pytest
from csop.repeatability import (
    HashCountEstimator,
    ClusterEstimator,
    BinomialEstimator,
    BootstrapEstimator,
    get_estimator,
    compute_repeatability,
    summarize_repeatability,
    ESTIMATOR_REGISTRY,
)


class TestHashCountEstimator:
    def test_identical_outputs(self):
        est = HashCountEstimator()
        outputs = ["a", "a", "a", "b"]
        est.fit(outputs)
        assert est.score("a") == 3.0
        assert est.score("b") == 1.0

    def test_all_unique(self):
        est = HashCountEstimator()
        outputs = ["a", "b", "c", "d"]
        est.fit(outputs)
        scores = est.score_all(outputs)
        assert all(s == 1.0 for s in scores)

    def test_unknown_output(self):
        est = HashCountEstimator()
        est.fit(["a", "b"])
        assert est.score("c") == 0.0

    def test_custom_hash(self):
        est = HashCountEstimator(hash_func=lambda x: x[0])  # first char only
        outputs = ["abc", "axy", "bcd"]
        est.fit(outputs)
        assert est.score("abc") == 2.0  # matches "axy" by first char
        assert est.score("bcd") == 1.0


class TestClusterEstimator:
    def test_exact_matches(self):
        est = ClusterEstimator(threshold=0.0)
        outputs = [[1, 0], [1, 0], [0, 1]]
        est.fit(outputs)
        assert est.score([1, 0]) == 2.0
        assert est.score([0, 1]) == 1.0

    def test_threshold_clustering(self):
        est = ClusterEstimator(threshold=0.5)
        outputs = [[0.0], [0.1], [0.2], [1.0]]
        est.fit(outputs)
        # First three should cluster together
        assert est.score([0.0]) >= 2.0
        assert est.score([1.0]) == 1.0

    def test_non_numeric_fallback(self):
        est = ClusterEstimator()
        outputs = ["hello", "hello", "world"]
        est.fit(outputs)
        assert est.score("hello") == 2.0
        assert est.score("world") == 1.0


class TestBinomialEstimator:
    def test_basic_counting(self):
        est = BinomialEstimator()
        outputs = ["success"] * 8 + ["fail"] * 2
        est.fit(outputs)
        assert est.score("success") == 8.0
        assert est.score("fail") == 2.0

    def test_confidence_interval(self):
        est = BinomialEstimator(confidence=0.95)
        outputs = ["success"] * 80 + ["fail"] * 20
        est.fit(outputs)
        lower, upper = est.confidence_interval("success")
        # True proportion is 0.8, CI should contain it
        assert lower < 0.8 < upper
        assert 0 <= lower <= upper <= 1

    def test_empty_fit(self):
        est = BinomialEstimator()
        est.fit([])
        lower, upper = est.confidence_interval("anything")
        assert lower == 0.0
        assert upper == 0.0


class TestBootstrapEstimator:
    def test_basic_counting(self):
        est = BootstrapEstimator()
        outputs = ["a"] * 5 + ["b"] * 3
        est.fit(outputs)
        assert est.score("a") == 5.0
        assert est.score("b") == 3.0

    def test_confidence_interval(self):
        rng = np.random.default_rng(42)
        est = BootstrapEstimator(n_bootstrap=500, confidence=0.95)
        outputs = ["success"] * 70 + ["fail"] * 30
        est.fit(outputs)
        lower, upper = est.confidence_interval("success", rng=rng)
        # CI should be reasonable (lower > 0 since there are many successes)
        # and upper should be <= total count
        assert lower >= 0
        assert upper <= 100
        # Width should be reasonable for this sample size
        assert upper - lower > 0

    def test_deterministic_with_seed(self):
        outputs = ["x"] * 10 + ["y"] * 10
        est1 = BootstrapEstimator(n_bootstrap=100)
        est1.fit(outputs)
        ci1 = est1.confidence_interval("x", rng=np.random.default_rng(123))

        est2 = BootstrapEstimator(n_bootstrap=100)
        est2.fit(outputs)
        ci2 = est2.confidence_interval("x", rng=np.random.default_rng(123))

        assert ci1 == ci2


class TestRegistry:
    def test_all_estimators_registered(self):
        assert "hash_count" in ESTIMATOR_REGISTRY
        assert "cluster" in ESTIMATOR_REGISTRY
        assert "binomial" in ESTIMATOR_REGISTRY
        assert "bootstrap" in ESTIMATOR_REGISTRY

    def test_get_estimator(self):
        est = get_estimator("hash_count")
        assert isinstance(est, HashCountEstimator)

    def test_get_estimator_with_kwargs(self):
        est = get_estimator("cluster", threshold=0.5)
        assert est.threshold == 0.5

    def test_get_unknown_estimator(self):
        with pytest.raises(ValueError):
            get_estimator("nonexistent")


class TestConvenienceFunctions:
    def test_compute_repeatability(self):
        outputs = ["a", "a", "b", "c", "c", "c"]
        scores = compute_repeatability(outputs)
        assert len(scores) == 6
        assert scores[0] == 2.0  # "a"
        assert scores[2] == 1.0  # "b"
        assert scores[3] == 3.0  # "c"

    def test_summarize_repeatability(self):
        outputs = ["a", "a", "b", "c", "c", "c"]
        summary = summarize_repeatability(outputs)
        assert "mean_N" in summary
        assert "std_N" in summary
        assert "max_N" in summary
        assert "unique_count" in summary
        assert summary["unique_count"] == 3
        assert summary["total_count"] == 6
        assert summary["max_N"] == 3.0
