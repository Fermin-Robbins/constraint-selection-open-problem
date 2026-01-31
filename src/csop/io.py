import os
import glob
import json
from typing import Optional
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt


def _latest_run_dir(root: str = "runs") -> Optional[str]:
    if not os.path.isdir(root):
        return None
    dirs = sorted([d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)])
    return dirs[-1] if dirs else None


def plot_latest(root: str = "runs", show: bool = False) -> Optional[str]:
    """
    Plot utility vs novelty for the latest benchmark run.
    Saves plot to the run directory as plot.png.
    Returns path to saved plot, or None if no runs found.
    """
    run_dir = _latest_run_dir(root)
    if not run_dir:
        print("No runs found.")
        return None

    csv_path = os.path.join(run_dir, "summary.csv")
    if not os.path.exists(csv_path):
        print("Missing summary.csv in latest run:", run_dir)
        return None

    df = pd.read_csv(csv_path)
    required_cols = {"novelty", "utility", "A", "N", "S"}
    if not required_cols.issubset(df.columns):
        print("summary.csv missing expected columns.")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Utility vs Novelty
    for env in df["env"].unique():
        env_df = df[df["env"] == env]
        axes[0, 0].scatter(env_df["novelty"], env_df["utility"], label=env, alpha=0.7)
    axes[0, 0].set_xlabel("Novelty (KL)")
    axes[0, 0].set_ylabel("Utility")
    axes[0, 0].set_title("Utility vs Novelty")
    axes[0, 0].legend()

    # Plot 2: Selection Score vs Novelty
    for env in df["env"].unique():
        env_df = df[df["env"] == env]
        axes[0, 1].scatter(env_df["novelty"], env_df["S"], label=env, alpha=0.7)
    axes[0, 1].set_xlabel("Novelty (KL)")
    axes[0, 1].set_ylabel("Selection Score S")
    axes[0, 1].set_title("Selection Score vs Novelty")
    axes[0, 1].legend()

    # Plot 3: Lambda over seeds (proxy for time)
    for env in df["env"].unique():
        env_df = df[df["env"] == env]
        axes[1, 0].plot(env_df["seed"], env_df["lambda"], label=env, marker=".")
    axes[1, 0].set_xlabel("Seed (proxy for time)")
    axes[1, 0].set_ylabel("Lambda")
    axes[1, 0].set_title("Lambda Trajectory")
    axes[1, 0].legend()

    # Plot 4: Assembly vs Repeatability
    for env in df["env"].unique():
        env_df = df[df["env"] == env]
        axes[1, 1].scatter(env_df["A"], env_df["N"], label=env, alpha=0.7)
    axes[1, 1].set_xlabel("Assembly A")
    axes[1, 1].set_ylabel("Repeatability N")
    axes[1, 1].set_title("Assembly vs Repeatability")
    axes[1, 1].legend()

    plt.tight_layout()
    plot_path = os.path.join(run_dir, "plot.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Saved plot to: {plot_path}")

    if show:
        plt.show()
    plt.close(fig)

    return plot_path


def load_run(run_dir: str) -> tuple[pd.DataFrame, dict]:
    """Load summary.csv and config.json from a run directory."""
    csv_path = os.path.join(run_dir, "summary.csv")
    config_path = os.path.join(run_dir, "config.json")

    df = pd.read_csv(csv_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    return df, config


def plot_controller_trajectory(
    controller,
    title: str = "Goldilocks Controller Trajectory",
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    Plot controller novelty and lambda trajectories.

    Args:
        controller: GoldilocksController instance
        title: Plot title
        save_path: Path to save plot (optional)

    Returns:
        Path to saved plot if save_path provided, else None.
    """
    state = controller.state
    config = controller.config

    if not state.novelty_history:
        print("No controller history to plot.")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    steps = range(len(state.novelty_history))

    # Plot 1: Novelty over time
    ax = axes[0, 0]
    ax.plot(steps, state.novelty_history, "b-", label="Novelty", linewidth=2)
    ax.axhline(config.novelty_target, color="g", linestyle="--", label="Target")
    ax.axhspan(
        config.novelty_band[0],
        config.novelty_band[1],
        alpha=0.2,
        color="green",
        label="Target band",
    )
    ax.set_xlabel("Step")
    ax.set_ylabel("Novelty")
    ax.set_title("Novelty Over Time")
    ax.legend()

    # Plot 2: Lambda over time
    ax = axes[0, 1]
    ax.plot(steps, state.lambda_history, "r-", linewidth=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Lambda")
    ax.set_title("Lambda (Constraint Intensity) Over Time")

    # Plot 3: Error over time
    ax = axes[1, 0]
    errors = state.error_history
    ax.plot(range(len(errors)), errors, "m-", linewidth=1)
    ax.axhline(0, color="k", linestyle="-", alpha=0.3)
    ax.fill_between(
        range(len(errors)),
        errors,
        alpha=0.3,
        color="magenta",
    )
    ax.set_xlabel("Step")
    ax.set_ylabel("Error (target - actual)")
    ax.set_title("Control Error Over Time")

    # Plot 4: Phase plot (novelty vs lambda)
    ax = axes[1, 1]
    ax.plot(state.lambda_history, state.novelty_history, "ko-", markersize=3, alpha=0.5)
    ax.plot(state.lambda_history[0], state.novelty_history[0], "go", markersize=10, label="Start")
    ax.plot(state.lambda_history[-1], state.novelty_history[-1], "ro", markersize=10, label="End")
    ax.axhline(config.novelty_target, color="g", linestyle="--", alpha=0.5)
    ax.set_xlabel("Lambda")
    ax.set_ylabel("Novelty")
    ax.set_title("Phase Plot (Lambda vs Novelty)")
    ax.legend()

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved controller plot to: {save_path}")
        plt.close(fig)
        return save_path
    else:
        plt.close(fig)
        return None


def plot_stability_diagnostics(
    controllers: list,
    labels: list,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    Compare multiple controller runs for stability analysis.

    Args:
        controllers: List of GoldilocksController instances
        labels: Labels for each controller
        save_path: Path to save plot

    Returns:
        Path to saved plot if save_path provided.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Collect stats
    stats_list = [c.convergence_stats() for c in controllers]

    # Plot 1: Final error comparison
    ax = axes[0, 0]
    final_errors = [s["final_error"] for s in stats_list]
    ax.bar(labels, final_errors)
    ax.set_ylabel("Final Error")
    ax.set_title("Final Error Comparison")
    ax.axhline(0, color="k", linestyle="-", alpha=0.3)

    # Plot 2: Convergence speed (steps to converge)
    ax = axes[0, 1]
    steps = [s["steps"] for s in stats_list]
    colors = ["green" if s["converged"] else "red" for s in stats_list]
    ax.bar(labels, steps, color=colors)
    ax.set_ylabel("Steps")
    ax.set_title("Steps (green=converged, red=not)")

    # Plot 3: Oscillation/divergence indicators
    ax = axes[1, 0]
    categories = ["Converged", "Oscillating", "Diverging"]
    x = range(len(labels))
    width = 0.25
    for i, cat in enumerate(categories):
        key = cat.lower()[:-1] if cat != "Converged" else "converged"
        if cat == "Oscillating":
            key = "oscillating"
        elif cat == "Diverging":
            key = "diverging"
        values = [1 if s.get(key, False) else 0 for s in stats_list]
        ax.bar([xi + i * width for xi in x], values, width, label=cat)
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Flag (0/1)")
    ax.set_title("Stability Flags")
    ax.legend()

    # Plot 4: In-band ratio
    ax = axes[1, 1]
    ratios = [s["in_band_ratio"] for s in stats_list]
    ax.bar(labels, ratios, color="blue")
    ax.set_ylabel("In-Band Ratio")
    ax.set_title("Fraction of Time in Target Band")
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved stability diagnostics to: {save_path}")
        plt.close(fig)
        return save_path
    else:
        plt.close(fig)
        return None
