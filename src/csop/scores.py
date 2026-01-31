"""
Selection score family API.

Provides configurable Phi/Psi functionals and comparison harness.
"""

import os
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .metrics import selection_score_family


class PhiFunctional(ABC):
    """
    Abstract Phi functional: maps (A, N) to score component.
    Phi should be increasing in assembly A and repeatability N.
    """

    @abstractmethod
    def __call__(self, A: float, N: float, A_bar: float) -> float:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class PsiFunctional(ABC):
    """
    Abstract Psi functional: maps novelty to penalty factor.
    Psi should be decreasing in novelty.
    """

    @abstractmethod
    def __call__(self, novelty: float) -> float:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


# Concrete Phi implementations
class PhiLogN(PhiFunctional):
    """Phi = (A/A_bar) * log(1+N)"""

    @property
    def name(self) -> str:
        return "log_n"

    def __call__(self, A: float, N: float, A_bar: float) -> float:
        A_bar = max(A_bar, 1e-12)
        return (A / A_bar) * np.log1p(N)


class PhiPowerN(PhiFunctional):
    """Phi = (A/A_bar) * N^beta"""

    def __init__(self, beta: float = 0.5):
        self.beta = beta

    @property
    def name(self) -> str:
        return f"power_n_{self.beta}"

    def __call__(self, A: float, N: float, A_bar: float) -> float:
        A_bar = max(A_bar, 1e-12)
        return (A / A_bar) * (N ** self.beta)


class PhiLinearN(PhiFunctional):
    """Phi = (A/A_bar) * (1 + beta*N)"""

    def __init__(self, beta: float = 1.0):
        self.beta = beta

    @property
    def name(self) -> str:
        return f"linear_n_{self.beta}"

    def __call__(self, A: float, N: float, A_bar: float) -> float:
        A_bar = max(A_bar, 1e-12)
        return (A / A_bar) * (1.0 + self.beta * N)


class PhiAssemblyOnly(PhiFunctional):
    """Phi = A/A_bar (ignores N)"""

    @property
    def name(self) -> str:
        return "assembly_only"

    def __call__(self, A: float, N: float, A_bar: float) -> float:
        A_bar = max(A_bar, 1e-12)
        return A / A_bar


# Concrete Psi implementations
class PsiExponential(PsiFunctional):
    """Psi = exp(-alpha * novelty)"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    @property
    def name(self) -> str:
        return f"exp_{self.alpha}"

    def __call__(self, novelty: float) -> float:
        return np.exp(-self.alpha * novelty)


class PsiLinear(PsiFunctional):
    """Psi = max(0, 1 - alpha * novelty)"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    @property
    def name(self) -> str:
        return f"linear_{self.alpha}"

    def __call__(self, novelty: float) -> float:
        return max(0.0, 1.0 - self.alpha * novelty)


class PsiSigmoid(PsiFunctional):
    """Psi = 1 / (1 + exp(alpha * (novelty - threshold)))"""

    def __init__(self, alpha: float = 5.0, threshold: float = 0.3):
        self.alpha = alpha
        self.threshold = threshold

    @property
    def name(self) -> str:
        return f"sigmoid_{self.alpha}_{self.threshold}"

    def __call__(self, novelty: float) -> float:
        return 1.0 / (1.0 + np.exp(self.alpha * (novelty - self.threshold)))


class PsiConstant(PsiFunctional):
    """Psi = 1 (ignores novelty)"""

    @property
    def name(self) -> str:
        return "constant"

    def __call__(self, novelty: float) -> float:
        return 1.0


@dataclass
class ScoreVariant:
    """A selection score variant with Phi and Psi."""

    phi: PhiFunctional
    psi: PsiFunctional

    @property
    def name(self) -> str:
        return f"S_{self.phi.name}_{self.psi.name}"

    def compute(self, A: float, N: float, A_bar: float, novelty: float) -> float:
        return self.phi(A, N, A_bar) * self.psi(novelty)


# Default score variants
DEFAULT_VARIANTS = [
    ScoreVariant(PhiLogN(), PsiExponential(alpha=1.0)),
    ScoreVariant(PhiLogN(), PsiExponential(alpha=2.0)),
    ScoreVariant(PhiPowerN(beta=0.5), PsiExponential(alpha=1.0)),
    ScoreVariant(PhiLinearN(beta=1.0), PsiLinear(alpha=2.0)),
    ScoreVariant(PhiAssemblyOnly(), PsiExponential(alpha=1.0)),
    ScoreVariant(PhiLogN(), PsiConstant()),
    ScoreVariant(PhiLogN(), PsiSigmoid(alpha=5.0, threshold=0.3)),
]


def compute_all_variants(
    A: float,
    N: float,
    A_bar: float,
    novelty: float,
    variants: Optional[List[ScoreVariant]] = None,
) -> Dict[str, float]:
    """Compute all score variants for a single observation."""
    if variants is None:
        variants = DEFAULT_VARIANTS

    return {v.name: v.compute(A, N, A_bar, novelty) for v in variants}


def add_score_columns(
    df: pd.DataFrame,
    variants: Optional[List[ScoreVariant]] = None,
    A_col: str = "A",
    N_col: str = "N",
    A_bar: Optional[float] = None,
    novelty_col: str = "novelty",
) -> pd.DataFrame:
    """
    Add score variant columns to a DataFrame.

    Args:
        df: DataFrame with A, N, novelty columns
        variants: Score variants to compute
        A_col: Column name for assembly
        N_col: Column name for repeatability
        A_bar: Baseline assembly (if None, use mean of A_col)
        novelty_col: Column name for novelty

    Returns:
        DataFrame with added score columns.
    """
    if variants is None:
        variants = DEFAULT_VARIANTS

    if A_bar is None:
        A_bar = df[A_col].mean()

    df = df.copy()
    for variant in variants:
        df[variant.name] = df.apply(
            lambda row: variant.compute(
                row[A_col], row[N_col], A_bar, row[novelty_col]
            ),
            axis=1,
        )

    return df


def compute_correlations(
    df: pd.DataFrame,
    target_col: str = "utility",
    score_cols: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute correlations between score variants and target.

    Args:
        df: DataFrame with score columns and target
        target_col: Target column to correlate with
        score_cols: Score column names (if None, auto-detect S_* columns)

    Returns:
        Dict mapping score name to correlation coefficient.
    """
    if score_cols is None:
        score_cols = [c for c in df.columns if c.startswith("S_")]

    correlations = {}
    for col in score_cols:
        if col in df.columns:
            corr = df[col].corr(df[target_col])
            correlations[col] = float(corr) if np.isfinite(corr) else 0.0

    return correlations


def generate_leaderboard(
    df: pd.DataFrame,
    target_cols: Optional[List[str]] = None,
    score_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Generate leaderboard ranking score variants.

    Args:
        df: DataFrame with score columns and targets
        target_cols: Target columns to correlate with
        score_cols: Score column names

    Returns:
        Leaderboard DataFrame sorted by mean correlation.
    """
    if target_cols is None:
        target_cols = ["utility"]
    if score_cols is None:
        score_cols = [c for c in df.columns if c.startswith("S_")]

    rows = []
    for score in score_cols:
        row = {"variant": score}
        corrs = []
        for target in target_cols:
            if target in df.columns:
                corr = df[score].corr(df[target])
                row[f"corr_{target}"] = float(corr) if np.isfinite(corr) else 0.0
                corrs.append(row[f"corr_{target}"])

        row["mean_corr"] = np.mean(corrs) if corrs else 0.0
        rows.append(row)

    leaderboard = pd.DataFrame(rows)
    leaderboard = leaderboard.sort_values("mean_corr", ascending=False)
    return leaderboard.reset_index(drop=True)


def save_leaderboard(
    leaderboard: pd.DataFrame,
    output_dir: str = "runs",
    filename: str = "leaderboard.csv",
) -> str:
    """Save leaderboard to CSV."""
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(output_dir, f"leaderboard_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    path = os.path.join(run_dir, filename)
    leaderboard.to_csv(path, index=False)
    print(f"Saved leaderboard to: {path}")
    return path


def run_score_comparison(
    df: pd.DataFrame,
    output_dir: str = "runs",
    variants: Optional[List[ScoreVariant]] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Run full score variant comparison.

    Args:
        df: Benchmark results DataFrame
        output_dir: Output directory
        variants: Score variants to compare

    Returns:
        Tuple of (leaderboard DataFrame, path to saved CSV)
    """
    # Add all score variant columns
    df_scored = add_score_columns(df, variants=variants)

    # Generate leaderboard
    leaderboard = generate_leaderboard(df_scored)

    # Save
    path = save_leaderboard(leaderboard, output_dir)

    return leaderboard, path
