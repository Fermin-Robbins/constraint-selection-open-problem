import os
import tempfile
import numpy as np
import pytest
from csop.conjectures import (
    probe_monotonicity,
    mine_c2_counterexample,
    probe_controller_stability,
    mine_c3_counterexample,
    save_conjecture_results,
    run_conjecture_suite,
    MonotonicityResult,
    StabilityProbeResult,
)


class TestMonotonicityProbe:
    def test_simple_monotonic_case(self):
        # Uniform policy, single cost dimension
        pi = np.array([0.5, 0.5])
        cost = np.array([1.0, 0.0])
        result = probe_monotonicity(pi, cost)

        assert isinstance(result, MonotonicityResult)
        assert result.is_monotonic == True
        assert len(result.violations) == 0

    def test_multistate_case(self):
        pi = np.array([[0.5, 0.5], [0.3, 0.7]])
        cost = np.array([[1.0, 0.0], [0.5, 0.5]])
        result = probe_monotonicity(pi, cost)

        assert len(result.lambda_grid) > 0
        assert len(result.novelty_values) == len(result.lambda_grid)

    def test_custom_lambda_grid(self):
        pi = np.array([0.5, 0.5])
        cost = np.array([1.0, 0.0])
        grid = np.linspace(0, 2, 10)
        result = probe_monotonicity(pi, cost, lambda_grid=grid)

        assert len(result.lambda_grid) == 10

    def test_result_to_dict(self):
        pi = np.array([0.5, 0.5])
        cost = np.array([1.0, 0.0])
        result = probe_monotonicity(pi, cost)
        d = result.to_dict()

        assert "is_monotonic" in d
        assert "violations" in d
        assert "lambda_grid" in d


class TestC2CounterexampleMining:
    def test_mine_runs_without_error(self):
        # Just verify it runs; may or may not find counterexample
        result = mine_c2_counterexample(n_trials=10, seed=42)
        # Result is either None or CounterexampleResult
        if result is not None:
            assert result.found == True
            assert result.conjecture == "C2"

    def test_deterministic_with_seed(self):
        r1 = mine_c2_counterexample(n_trials=5, seed=123)
        r2 = mine_c2_counterexample(n_trials=5, seed=123)

        # Same seed should produce same result
        if r1 is None:
            assert r2 is None
        else:
            assert r1.parameters == r2.parameters


class TestControllerStabilityProbe:
    def test_convergent_case(self):
        # Simple linear novelty that converges
        def linear_nov(lam):
            return 0.05 * lam

        result = probe_controller_stability(
            linear_nov, novelty_target=0.15, k=0.1, max_steps=100
        )

        assert isinstance(result, StabilityProbeResult)
        assert len(result.trajectory) == 100

    def test_saturating_novelty(self):
        # Bounded novelty function
        def bounded_nov(lam):
            return 0.3 * (1 - np.exp(-lam))

        result = probe_controller_stability(bounded_nov, novelty_target=0.15)

        # Should converge since novelty is bounded and monotonic
        assert result.final_novelty >= 0
        assert result.final_lambda >= 0

    def test_result_to_dict(self):
        def simple(lam):
            return 0.1

        result = probe_controller_stability(simple)
        d = result.to_dict()

        assert "converged" in d
        assert "oscillating" in d
        assert "trajectory" in d


class TestC3CounterexampleMining:
    def test_mine_runs_without_error(self):
        # Should find at least one unstable case with wavy/discontinuous functions
        result = mine_c3_counterexample(n_trials=5, seed=42)

        # May or may not find counterexample
        if result is not None:
            assert result.found == True
            assert result.conjecture == "C3"


class TestSaveResults:
    def test_save_creates_file(self):
        results = [
            {"type": "test", "value": 42},
            {"type": "test", "value": 43},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_conjecture_results(results, output_dir=tmpdir, prefix="test")
            assert os.path.exists(path)
            assert path.endswith("results.json")


class TestConjecutreSuite:
    def test_suite_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = run_conjecture_suite(
                output_dir=tmpdir,
                c2_trials=5,
                c3_trials=2,
                seed=42,
            )

            assert "total_probes" in summary
            assert "counterexamples_found" in summary
            assert summary["total_probes"] > 0
