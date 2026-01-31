"""
Conjecture support tools.

Provides numerical probes and counterexample miners for the CSOP conjectures.
"""

import os
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .policies import apply_mask, softban_mask
from .metrics import aggregate_novelty


@dataclass
class MonotonicityResult:
    """Result of monotonicity probe."""

    is_monotonic: bool
    violations: List[Tuple[float, float, float, float]]  # (lam1, lam2, nov1, nov2)
    lambda_grid: List[float] = field(default_factory=list)
    novelty_values: List[float] = field(default_factory=list)
    max_violation: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CounterexampleResult:
    """Result of counterexample search."""

    found: bool
    conjecture: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def probe_monotonicity(
    pi: np.ndarray,
    cost: np.ndarray,
    lambda_grid: Optional[np.ndarray] = None,
    d: Optional[np.ndarray] = None,
    tolerance: float = 1e-9,
) -> MonotonicityResult:
    """
    Probe C2: Tail-shift monotonicity.

    Check if N_bar(lambda) is nondecreasing in lambda for softban masks.

    Args:
        pi: Baseline policy, shape (n_states, n_actions) or (n_actions,)
        cost: Cost array, same shape as pi
        lambda_grid: Grid of lambda values to test. Default: linspace(0, 5, 50)
        d: State distribution. Default: uniform
        tolerance: Numerical tolerance for violation detection

    Returns:
        MonotonicityResult with violation details.
    """
    if lambda_grid is None:
        lambda_grid = np.linspace(0, 5, 50)

    pi = np.asarray(pi, dtype=float)
    cost = np.asarray(cost, dtype=float)

    # Ensure 2D for consistency
    if pi.ndim == 1:
        pi = pi.reshape(1, -1)
        cost = cost.reshape(1, -1)

    novelty_values = []
    for lam in lambda_grid:
        mask = softban_mask(cost, lam)
        pi_c = apply_mask(pi, mask)
        nov = aggregate_novelty(pi_c, pi, d=d)
        novelty_values.append(nov)

    # Check monotonicity
    violations = []
    max_violation = 0.0
    for i in range(len(lambda_grid) - 1):
        if novelty_values[i + 1] < novelty_values[i] - tolerance:
            violation_mag = novelty_values[i] - novelty_values[i + 1]
            violations.append((
                float(lambda_grid[i]),
                float(lambda_grid[i + 1]),
                novelty_values[i],
                novelty_values[i + 1],
            ))
            max_violation = max(max_violation, violation_mag)

    return MonotonicityResult(
        is_monotonic=len(violations) == 0,
        violations=violations,
        lambda_grid=[float(x) for x in lambda_grid],
        novelty_values=[float(x) for x in novelty_values],
        max_violation=max_violation,
    )


def mine_c2_counterexample(
    n_trials: int = 1000,
    n_actions_range: Tuple[int, int] = (2, 10),
    n_states_range: Tuple[int, int] = (1, 5),
    seed: Optional[int] = None,
) -> Optional[CounterexampleResult]:
    """
    Search for C2 (monotonicity) counterexamples via random search.

    Args:
        n_trials: Number of random environments to test
        n_actions_range: Range for number of actions
        n_states_range: Range for number of states
        seed: Random seed

    Returns:
        CounterexampleResult if found, else None.
    """
    rng = np.random.default_rng(seed)

    for trial in range(n_trials):
        n_actions = rng.integers(n_actions_range[0], n_actions_range[1] + 1)
        n_states = rng.integers(n_states_range[0], n_states_range[1] + 1)

        # Random policy (Dirichlet)
        pi = rng.dirichlet(np.ones(n_actions), size=n_states)

        # Random costs
        cost = rng.uniform(0, 2, size=(n_states, n_actions))

        # Random state distribution
        d = rng.dirichlet(np.ones(n_states))

        result = probe_monotonicity(pi, cost, d=d)

        if not result.is_monotonic:
            return CounterexampleResult(
                found=True,
                conjecture="C2",
                description=f"Found monotonicity violation at trial {trial}",
                parameters={
                    "pi": pi.tolist(),
                    "cost": cost.tolist(),
                    "d": d.tolist(),
                    "n_states": n_states,
                    "n_actions": n_actions,
                },
                evidence={
                    "violations": result.violations,
                    "max_violation": result.max_violation,
                },
            )

    return None


@dataclass
class StabilityProbeResult:
    """Result of controller stability probe."""

    converged: bool
    oscillating: bool
    diverging: bool
    final_lambda: float
    final_novelty: float
    trajectory: List[Tuple[float, float]]  # (lambda, novelty) pairs

    def to_dict(self) -> dict:
        return asdict(self)


def probe_controller_stability(
    novelty_fn: Callable[[float], float],
    novelty_target: float = 0.15,
    k: float = 0.1,
    max_steps: int = 200,
    convergence_threshold: float = 0.01,
    lambda_init: float = 0.0,
) -> StabilityProbeResult:
    """
    Probe C3: Controller stability.

    Test if proportional controller converges for given novelty function.

    Args:
        novelty_fn: Function mapping lambda to novelty
        novelty_target: Target novelty
        k: Proportional gain
        max_steps: Maximum iterations
        convergence_threshold: Error threshold for convergence
        lambda_init: Initial lambda

    Returns:
        StabilityProbeResult with trajectory and diagnostics.
    """
    lam = lambda_init
    trajectory = []

    for _ in range(max_steps):
        nov = novelty_fn(lam)
        trajectory.append((lam, nov))
        error = novelty_target - nov
        lam = lam + k * error

    # Analyze trajectory
    novelties = [t[1] for t in trajectory]
    lambdas = [t[0] for t in trajectory]

    # Convergence: last 10% of trajectory has small error
    tail_start = int(0.9 * len(trajectory))
    tail_errors = [abs(novelty_target - n) for n in novelties[tail_start:]]
    converged = all(e < convergence_threshold for e in tail_errors)

    # Oscillation: sign changes in error
    errors = [novelty_target - n for n in novelties]
    sign_changes = sum(
        1 for i in range(1, len(errors)) if errors[i] * errors[i - 1] < 0
    )
    oscillating = sign_changes > len(errors) * 0.5

    # Divergence: lambda or novelty growing unbounded
    diverging = abs(lambdas[-1]) > 1000 or abs(novelties[-1]) > 100

    return StabilityProbeResult(
        converged=converged,
        oscillating=oscillating,
        diverging=diverging,
        final_lambda=lambdas[-1],
        final_novelty=novelties[-1],
        trajectory=trajectory,
    )


def mine_c3_counterexample(
    n_trials: int = 100,
    seed: Optional[int] = None,
) -> Optional[CounterexampleResult]:
    """
    Search for C3 (controller stability) counterexamples.

    Tests various novelty functions that might cause instability.

    Args:
        n_trials: Number of random novelty functions to test
        seed: Random seed

    Returns:
        CounterexampleResult if found, else None.
    """
    rng = np.random.default_rng(seed)

    # Test different pathological novelty functions
    test_cases = []

    # Discontinuous novelty
    def discontinuous(lam):
        return 0.1 if lam < 1.0 else 0.3

    test_cases.append(("discontinuous", discontinuous))

    # Non-monotonic novelty
    def wavy(lam):
        return 0.15 + 0.1 * np.sin(lam * 2)

    test_cases.append(("wavy", wavy))

    # Saturating novelty
    def saturating(lam):
        return 0.3 * (1 - np.exp(-lam))

    test_cases.append(("saturating", saturating))

    # Random polynomial novelty functions
    for i in range(n_trials):
        coeffs = rng.uniform(-0.5, 0.5, size=4)

        def poly_nov(lam, c=coeffs):
            return np.clip(0.1 + c[0] * lam + c[1] * lam**2 + c[2] * np.sin(lam), 0, 1)

        test_cases.append((f"random_poly_{i}", poly_nov))

    for name, nov_fn in test_cases:
        for k in [0.1, 0.5, 1.0, 2.0]:
            result = probe_controller_stability(nov_fn, k=k)

            if result.diverging or (result.oscillating and not result.converged):
                return CounterexampleResult(
                    found=True,
                    conjecture="C3",
                    description=f"Found instability with novelty function '{name}' and k={k}",
                    parameters={
                        "novelty_function": name,
                        "k": k,
                        "novelty_target": 0.15,
                    },
                    evidence={
                        "converged": result.converged,
                        "oscillating": result.oscillating,
                        "diverging": result.diverging,
                        "final_lambda": result.final_lambda,
                        "final_novelty": result.final_novelty,
                        "trajectory_length": len(result.trajectory),
                    },
                )

    return None


def save_conjecture_results(
    results: List[Dict[str, Any]],
    output_dir: str = "runs",
    prefix: str = "conjecture",
) -> str:
    """
    Save conjecture probe/mining results to a timestamped directory.

    Args:
        results: List of result dictionaries
        output_dir: Base output directory
        prefix: Filename prefix

    Returns:
        Path to saved results file.
    """
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(output_dir, f"{prefix}_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    output_path = os.path.join(run_dir, "results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Saved conjecture results to: {output_path}")
    return output_path


def run_conjecture_suite(
    output_dir: str = "runs",
    c2_trials: int = 500,
    c3_trials: int = 50,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run full conjecture probe suite.

    Args:
        output_dir: Output directory for results
        c2_trials: Number of C2 counterexample search trials
        c3_trials: Number of C3 counterexample search trials
        seed: Random seed

    Returns:
        Summary of results.
    """
    results = []

    # C2: Monotonicity probe on standard test cases
    print("Probing C2 (monotonicity)...")
    standard_cases = [
        ("uniform_2action", np.array([0.5, 0.5]), np.array([1.0, 0.0])),
        ("skewed_2action", np.array([0.8, 0.2]), np.array([1.0, 0.0])),
        ("uniform_3action", np.array([1/3, 1/3, 1/3]), np.array([1.0, 0.5, 0.0])),
    ]

    for name, pi, cost in standard_cases:
        mono_result = probe_monotonicity(pi, cost)
        results.append({
            "type": "monotonicity_probe",
            "case": name,
            **mono_result.to_dict(),
        })

    # C2: Random counterexample search
    print(f"Mining C2 counterexamples ({c2_trials} trials)...")
    c2_counter = mine_c2_counterexample(n_trials=c2_trials, seed=seed)
    if c2_counter:
        results.append({"type": "counterexample", **c2_counter.to_dict()})

    # C3: Stability probes
    print("Probing C3 (stability)...")

    def simple_linear(lam):
        return 0.05 * lam

    def bounded_linear(lam):
        return min(0.3, 0.05 * lam)

    stability_cases = [
        ("simple_linear", simple_linear),
        ("bounded_linear", bounded_linear),
    ]

    for name, nov_fn in stability_cases:
        stab_result = probe_controller_stability(nov_fn)
        results.append({
            "type": "stability_probe",
            "case": name,
            **stab_result.to_dict(),
        })

    # C3: Random counterexample search
    print(f"Mining C3 counterexamples ({c3_trials} trials)...")
    c3_counter = mine_c3_counterexample(n_trials=c3_trials, seed=seed)
    if c3_counter:
        results.append({"type": "counterexample", **c3_counter.to_dict()})

    # Save results
    save_conjecture_results(results, output_dir)

    # Summary
    n_violations = sum(1 for r in results if r.get("type") == "counterexample")
    n_monotonic = sum(
        1 for r in results
        if r.get("type") == "monotonicity_probe" and r.get("is_monotonic")
    )
    n_stable = sum(
        1 for r in results
        if r.get("type") == "stability_probe" and r.get("converged")
    )

    return {
        "total_probes": len(results),
        "counterexamples_found": n_violations,
        "monotonic_cases": n_monotonic,
        "stable_cases": n_stable,
    }
