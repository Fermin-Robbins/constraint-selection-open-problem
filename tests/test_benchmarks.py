import os
import tempfile
import numpy as np
import pandas as pd
import pytest
from csop.benchmarks import run_suite, _toy_mdp_defs
from csop.io import _latest_run_dir, plot_latest, load_run


class TestToyMDPs:
    def test_toy_mdp_defs_valid(self):
        mdps = _toy_mdp_defs()
        assert "two_path" in mdps
        assert "deceptive_shortcut" in mdps
        for name, env in mdps.items():
            assert "pi" in env
            assert "cost" in env
            assert "reward" in env
            assert "A" in env
            assert np.isclose(env["pi"].sum(), 1.0)

    def test_run_suite_produces_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_suite("toy_mdps", out_dir=tmpdir, seeds=5)
            run_dir = _latest_run_dir(tmpdir)
            assert run_dir is not None
            assert os.path.exists(os.path.join(run_dir, "summary.csv"))
            assert os.path.exists(os.path.join(run_dir, "config.json"))

    def test_summary_has_required_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_suite("toy_mdps", out_dir=tmpdir, seeds=3)
            run_dir = _latest_run_dir(tmpdir)
            df, config = load_run(run_dir)
            required = {"env", "seed", "lambda", "novelty", "utility", "A", "N", "S"}
            assert required.issubset(df.columns)

    def test_novelty_nonnegative(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_suite("toy_mdps", out_dir=tmpdir, seeds=10)
            run_dir = _latest_run_dir(tmpdir)
            df, _ = load_run(run_dir)
            assert (df["novelty"] >= 0).all()

    def test_invalid_suite_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError):
                run_suite("nonexistent_suite", out_dir=tmpdir)


class TestPlotting:
    def test_plot_latest_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_suite("toy_mdps", out_dir=tmpdir, seeds=5)
            plot_path = plot_latest(root=tmpdir)
            assert plot_path is not None
            assert os.path.exists(plot_path)
            assert plot_path.endswith("plot.png")

    def test_plot_no_runs_returns_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = plot_latest(root=tmpdir)
            assert result is None
