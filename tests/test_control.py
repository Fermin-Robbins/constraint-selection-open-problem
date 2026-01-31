import numpy as np
import pytest
from csop.control import (
    update_lambda,
    ControllerConfig,
    ControllerState,
    GoldilocksController,
    run_controller_experiment,
)


class TestBasicControl:
    def test_update_lambda_increases_when_novelty_low(self):
        lam = 0.5
        new_lam = update_lambda(lam, novelty=0.05, novelty_target=0.15, k=0.1)
        assert new_lam > lam

    def test_update_lambda_decreases_when_novelty_high(self):
        lam = 0.5
        new_lam = update_lambda(lam, novelty=0.25, novelty_target=0.15, k=0.1)
        assert new_lam < lam

    def test_update_lambda_stable_at_target(self):
        lam = 0.5
        new_lam = update_lambda(lam, novelty=0.15, novelty_target=0.15, k=0.1)
        assert new_lam == lam


class TestControllerState:
    def test_record_appends_history(self):
        state = ControllerState(lam=1.0)
        state.record(novelty=0.1)
        state.record(novelty=0.2)
        assert len(state.novelty_history) == 2
        assert len(state.lambda_history) == 2
        assert state.novelty_history == [0.1, 0.2]


class TestGoldilocksController:
    def test_step_updates_lambda(self):
        controller = GoldilocksController()
        initial_lam = controller.state.lam
        controller.step(novelty=0.05)  # Below target
        assert controller.state.lam > initial_lam

    def test_step_records_history(self):
        controller = GoldilocksController()
        controller.step(novelty=0.1)
        controller.step(novelty=0.15)
        controller.step(novelty=0.2)
        assert len(controller.state.novelty_history) == 3

    def test_in_band(self):
        config = ControllerConfig(novelty_band=(0.1, 0.2))
        controller = GoldilocksController(config)
        assert controller.in_band(0.15) is True
        assert controller.in_band(0.05) is False
        assert controller.in_band(0.25) is False

    def test_reset_clears_state(self):
        controller = GoldilocksController()
        controller.step(novelty=0.1)
        controller.step(novelty=0.2)
        controller.reset()
        assert len(controller.state.novelty_history) == 0
        assert controller.state.lam == 0.0

    def test_lambda_bounds(self):
        config = ControllerConfig(lambda_min=0.0, lambda_max=1.0, k_p=10.0)
        controller = GoldilocksController(config)
        # Try to push lambda way up
        for _ in range(20):
            controller.step(novelty=0.0)  # Way below target
        assert controller.state.lam <= config.lambda_max

        # Reset and push down
        controller.reset()
        controller.state.lam = 1.0
        for _ in range(20):
            controller.step(novelty=1.0)  # Way above target
        assert controller.state.lam >= config.lambda_min

    def test_p_mode(self):
        controller = GoldilocksController()
        lam = controller.step(novelty=0.1, mode="p")
        assert np.isfinite(lam)

    def test_pi_mode(self):
        controller = GoldilocksController()
        for _ in range(5):
            controller.step(novelty=0.1, mode="pi")
        # Integral should accumulate
        assert controller._integral != 0

    def test_pid_mode(self):
        controller = GoldilocksController()
        for _ in range(5):
            controller.step(novelty=0.1, mode="pid")
        assert len(controller.state.error_history) == 5


class TestOscillationDetection:
    def test_no_oscillation_monotonic(self):
        controller = GoldilocksController()
        # Monotonically approaching target
        for n in [0.05, 0.08, 0.11, 0.13, 0.14, 0.145, 0.148, 0.149, 0.15, 0.15]:
            controller.step(n)
        assert controller.detect_oscillation() == False

    def test_oscillation_detected(self):
        config = ControllerConfig(oscillation_window=10)
        controller = GoldilocksController(config)
        # Oscillating around target
        for i in range(15):
            n = 0.15 + (0.1 if i % 2 == 0 else -0.1)
            controller.step(n)
        assert controller.detect_oscillation() == True


class TestDivergenceDetection:
    def test_no_divergence_near_target(self):
        controller = GoldilocksController()
        for _ in range(15):
            controller.step(novelty=0.14)  # Close to target
        assert controller.detect_divergence(threshold=0.1) == False

    def test_divergence_far_from_target(self):
        controller = GoldilocksController()
        for _ in range(15):
            controller.step(novelty=0.5)  # Far from target
        assert controller.detect_divergence(threshold=0.1) == True


class TestConvergenceStats:
    def test_convergence_stats_structure(self):
        controller = GoldilocksController()
        controller.step(novelty=0.15)
        stats = controller.convergence_stats()

        assert "converged" in stats
        assert "mean_error" in stats
        assert "final_error" in stats
        assert "final_lambda" in stats
        assert "oscillating" in stats
        assert "diverging" in stats
        assert "steps" in stats

    def test_empty_controller_stats(self):
        controller = GoldilocksController()
        stats = controller.convergence_stats()
        assert stats["converged"] is False
        assert np.isnan(stats["mean_error"])


class TestExperimentRunner:
    def test_run_experiment(self):
        # Simple environment: novelty increases with lambda
        def env_fn(lam):
            return 0.1 + 0.05 * lam + np.random.normal(0, 0.01)

        controller, stats = run_controller_experiment(
            env_fn,
            config=ControllerConfig(novelty_target=0.15),
            max_steps=50,
        )

        assert "converged" in stats
        assert len(controller.state.novelty_history) > 0
        assert len(controller.state.lambda_history) > 0

    def test_early_termination_on_convergence(self):
        # Environment that quickly converges
        def env_fn(lam):
            return 0.15  # Always at target

        config = ControllerConfig(novelty_band=(0.10, 0.20))
        controller, stats = run_controller_experiment(
            env_fn, config=config, max_steps=100
        )

        # Should terminate early due to convergence
        assert stats["steps"] < 100
