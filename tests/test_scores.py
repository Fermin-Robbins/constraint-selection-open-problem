import os
import tempfile
import numpy as np
import pandas as pd
import pytest
from csop.scores import (
    PhiLogN,
    PhiPowerN,
    PhiLinearN,
    PhiAssemblyOnly,
    PsiExponential,
    PsiLinear,
    PsiSigmoid,
    PsiConstant,
    ScoreVariant,
    DEFAULT_VARIANTS,
    compute_all_variants,
    add_score_columns,
    compute_correlations,
    generate_leaderboard,
    save_leaderboard,
    run_score_comparison,
)


class TestPhiFunctionals:
    def test_phi_log_n(self):
        phi = PhiLogN()
        assert phi.name == "log_n"
        result = phi(A=2.0, N=10.0, A_bar=1.0)
        expected = 2.0 * np.log1p(10.0)
        assert np.isclose(result, expected)

    def test_phi_power_n(self):
        phi = PhiPowerN(beta=0.5)
        result = phi(A=2.0, N=4.0, A_bar=1.0)
        expected = 2.0 * (4.0 ** 0.5)
        assert np.isclose(result, expected)

    def test_phi_linear_n(self):
        phi = PhiLinearN(beta=2.0)
        result = phi(A=2.0, N=3.0, A_bar=1.0)
        expected = 2.0 * (1.0 + 2.0 * 3.0)
        assert np.isclose(result, expected)

    def test_phi_assembly_only(self):
        phi = PhiAssemblyOnly()
        result1 = phi(A=3.0, N=0.0, A_bar=1.0)
        result2 = phi(A=3.0, N=100.0, A_bar=1.0)
        assert result1 == result2 == 3.0

    def test_phi_handles_zero_a_bar(self):
        phi = PhiLogN()
        result = phi(A=1.0, N=1.0, A_bar=0.0)
        assert np.isfinite(result)


class TestPsiFunctionals:
    def test_psi_exponential(self):
        psi = PsiExponential(alpha=1.0)
        assert psi.name == "exp_1.0"
        assert np.isclose(psi(0.0), 1.0)
        assert psi(1.0) < 1.0

    def test_psi_linear(self):
        psi = PsiLinear(alpha=2.0)
        assert np.isclose(psi(0.0), 1.0)
        assert np.isclose(psi(0.5), 0.0)
        assert psi(1.0) == 0.0  # Clipped at 0

    def test_psi_sigmoid(self):
        psi = PsiSigmoid(alpha=5.0, threshold=0.3)
        assert psi(0.0) > 0.5  # Below threshold
        assert np.isclose(psi(0.3), 0.5)  # At threshold
        assert psi(1.0) < 0.5  # Above threshold

    def test_psi_constant(self):
        psi = PsiConstant()
        assert psi(0.0) == 1.0
        assert psi(100.0) == 1.0


class TestScoreVariant:
    def test_variant_name(self):
        variant = ScoreVariant(PhiLogN(), PsiExponential(alpha=1.0))
        assert "log_n" in variant.name
        assert "exp" in variant.name

    def test_variant_compute(self):
        variant = ScoreVariant(PhiLogN(), PsiExponential(alpha=1.0))
        result = variant.compute(A=2.0, N=5.0, A_bar=1.0, novelty=0.1)
        assert result > 0
        assert np.isfinite(result)


class TestDefaultVariants:
    def test_default_variants_exist(self):
        assert len(DEFAULT_VARIANTS) > 0
        for v in DEFAULT_VARIANTS:
            assert isinstance(v, ScoreVariant)

    def test_compute_all_variants(self):
        results = compute_all_variants(A=2.0, N=5.0, A_bar=1.0, novelty=0.1)
        assert len(results) == len(DEFAULT_VARIANTS)
        assert all(np.isfinite(v) for v in results.values())


class TestDataFrameOperations:
    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame({
            "A": [1.0, 2.0, 3.0, 4.0],
            "N": [0.0, 1.0, 2.0, 3.0],
            "novelty": [0.1, 0.15, 0.2, 0.25],
            "utility": [0.5, 0.7, 0.8, 0.9],
        })

    def test_add_score_columns(self, sample_df):
        result = add_score_columns(sample_df)
        # Should have original columns plus score columns
        assert len(result.columns) > len(sample_df.columns)
        score_cols = [c for c in result.columns if c.startswith("S_")]
        assert len(score_cols) == len(DEFAULT_VARIANTS)

    def test_add_score_columns_custom_a_bar(self, sample_df):
        result = add_score_columns(sample_df, A_bar=2.0)
        assert len(result) == len(sample_df)

    def test_compute_correlations(self, sample_df):
        df_scored = add_score_columns(sample_df)
        corrs = compute_correlations(df_scored, target_col="utility")
        assert len(corrs) > 0
        for name, corr in corrs.items():
            assert -1.0 <= corr <= 1.0

    def test_generate_leaderboard(self, sample_df):
        df_scored = add_score_columns(sample_df)
        leaderboard = generate_leaderboard(df_scored)

        assert "variant" in leaderboard.columns
        assert "mean_corr" in leaderboard.columns
        assert len(leaderboard) == len(DEFAULT_VARIANTS)
        # Should be sorted by mean_corr descending
        assert all(
            leaderboard["mean_corr"].iloc[i] >= leaderboard["mean_corr"].iloc[i + 1]
            for i in range(len(leaderboard) - 1)
        )


class TestSaveLeaderboard:
    def test_save_creates_file(self):
        leaderboard = pd.DataFrame({
            "variant": ["v1", "v2"],
            "mean_corr": [0.8, 0.6],
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_leaderboard(leaderboard, output_dir=tmpdir)
            assert os.path.exists(path)
            assert path.endswith("leaderboard.csv")


class TestRunScoreComparison:
    def test_full_comparison(self):
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0, 4.0, 5.0],
            "N": [0.0, 1.0, 2.0, 3.0, 4.0],
            "novelty": [0.1, 0.15, 0.2, 0.25, 0.3],
            "utility": [0.5, 0.6, 0.7, 0.8, 0.9],
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            leaderboard, path = run_score_comparison(df, output_dir=tmpdir)

            assert len(leaderboard) == len(DEFAULT_VARIANTS)
            assert os.path.exists(path)
