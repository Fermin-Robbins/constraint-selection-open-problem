from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


def update_lambda(
    lam: float, novelty: float, novelty_target: float, k: float = 0.1
) -> float:
    """Proportional controller update."""
    return lam + k * (novelty_target - novelty)


@dataclass
class ControllerState:
    """State of the Goldilocks controller."""

    lam: float = 0.0
    novelty_history: List[float] = field(default_factory=list)
    lambda_history: List[float] = field(default_factory=list)
    error_history: List[float] = field(default_factory=list)

    def record(self, novelty: float) -> None:
        """Record current state."""
        self.novelty_history.append(novelty)
        self.lambda_history.append(self.lam)


@dataclass
class ControllerConfig:
    """Configuration for Goldilocks controller."""

    novelty_target: float = 0.15
    novelty_band: Tuple[float, float] = (0.05, 0.30)
    k_p: float = 0.2  # Proportional gain
    k_i: float = 0.01  # Integral gain
    k_d: float = 0.05  # Derivative gain
    lambda_min: float = 0.0
    lambda_max: float = 10.0
    oscillation_window: int = 10
    oscillation_threshold: float = 0.1


class GoldilocksController:
    """
    Goldilocks novelty controller.

    Maintains novelty in a target band by adjusting constraint intensity lambda.
    Supports P, PI, and PID control modes.
    """

    def __init__(self, config: Optional[ControllerConfig] = None):
        self.config = config or ControllerConfig()
        self.state = ControllerState()
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self) -> None:
        """Reset controller state."""
        self.state = ControllerState()
        self._integral = 0.0
        self._prev_error = 0.0

    def step(self, novelty: float, mode: str = "pid") -> float:
        """
        Update lambda based on observed novelty.

        Args:
            novelty: Current observed novelty N_bar(C)
            mode: Control mode - "p", "pi", or "pid"

        Returns:
            Updated lambda value.
        """
        error = self.config.novelty_target - novelty
        self.state.error_history.append(error)
        self.state.record(novelty)

        # Proportional term
        p_term = self.config.k_p * error

        # Integral term
        self._integral += error
        i_term = self.config.k_i * self._integral if mode in ("pi", "pid") else 0.0

        # Derivative term
        d_term = 0.0
        if mode == "pid" and len(self.state.error_history) > 1:
            d_term = self.config.k_d * (error - self._prev_error)

        self._prev_error = error

        # Update lambda
        delta = p_term + i_term + d_term
        new_lam = np.clip(
            self.state.lam + delta, self.config.lambda_min, self.config.lambda_max
        )
        self.state.lam = new_lam

        return new_lam

    def in_band(self, novelty: float) -> bool:
        """Check if novelty is within target band."""
        low, high = self.config.novelty_band
        return low <= novelty <= high

    def detect_oscillation(self) -> bool:
        """
        Detect if controller is oscillating.

        Returns True if recent novelty values show sign-alternating pattern.
        """
        window = self.config.oscillation_window
        if len(self.state.error_history) < window:
            return False

        recent = self.state.error_history[-window:]
        signs = np.sign(recent)

        # Count sign changes
        changes = np.sum(np.abs(np.diff(signs)) > 0)
        return changes >= window * 0.7  # 70%+ sign changes = oscillation

    def detect_divergence(self, threshold: float = 1.0) -> bool:
        """
        Detect if novelty is diverging from target.

        Returns True if recent errors are consistently large.
        """
        window = self.config.oscillation_window
        if len(self.state.error_history) < window:
            return False

        recent = np.abs(self.state.error_history[-window:])
        return np.mean(recent) > threshold

    def convergence_stats(self) -> dict:
        """Compute convergence statistics."""
        if not self.state.novelty_history:
            return {"converged": False, "mean_error": float("nan")}

        errors = np.array(self.state.error_history)
        novelties = np.array(self.state.novelty_history)

        # Check if settled into band
        n_in_band = sum(self.in_band(n) for n in novelties[-10:]) if len(novelties) >= 10 else 0

        return {
            "converged": n_in_band >= 8,
            "mean_error": float(np.mean(np.abs(errors))),
            "final_error": float(errors[-1]) if errors.size > 0 else float("nan"),
            "final_lambda": self.state.lam,
            "final_novelty": float(novelties[-1]) if novelties.size > 0 else float("nan"),
            "oscillating": self.detect_oscillation(),
            "diverging": self.detect_divergence(),
            "steps": len(self.state.novelty_history),
            "in_band_ratio": n_in_band / min(10, len(novelties)) if novelties.size > 0 else 0.0,
        }


def run_controller_experiment(
    env_step_fn,
    config: Optional[ControllerConfig] = None,
    max_steps: int = 100,
    mode: str = "pid",
) -> Tuple[GoldilocksController, dict]:
    """
    Run a controller experiment.

    Args:
        env_step_fn: Callable that takes lambda and returns novelty
        config: Controller configuration
        max_steps: Maximum number of steps
        mode: Control mode ("p", "pi", "pid")

    Returns:
        Tuple of (controller, convergence_stats)
    """
    controller = GoldilocksController(config)

    for _ in range(max_steps):
        novelty = env_step_fn(controller.state.lam)
        controller.step(novelty, mode=mode)

        # Early termination if converged
        stats = controller.convergence_stats()
        if stats["converged"] and not stats["oscillating"]:
            break

    return controller, controller.convergence_stats()
