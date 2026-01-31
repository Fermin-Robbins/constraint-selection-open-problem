import numpy as np
import pytest
from csop.metrics import (
    kl_divergence,
    selection_score,
    novelty_per_state,
    aggregate_novelty,
    selection_score_family,
)
from csop.policies import (
    apply_mask,
    softban_mask,
    topk_cost,
    topk_discouragement_mask,
    combined_mask,
)


class TestKLDivergence:
    def test_kl_zero_when_equal(self):
        p = np.array([0.2, 0.8])
        assert abs(kl_divergence(p, p)) < 1e-9

    def test_kl_nonnegative(self):
        p = np.array([0.1, 0.3, 0.6])
        q = np.array([0.4, 0.4, 0.2])
        assert kl_divergence(p, q) >= 0

    def test_kl_extreme_distributions(self):
        """Numerical stability with near-zero probabilities."""
        p = np.array([1e-15, 1.0 - 1e-15])
        q = np.array([0.5, 0.5])
        result = kl_divergence(p, q)
        assert np.isfinite(result)
        assert result >= 0

    def test_kl_unnormalized_input(self):
        """Should normalize inputs automatically."""
        p = np.array([2.0, 8.0])
        q = np.array([5.0, 5.0])
        result = kl_divergence(p, q)
        assert np.isfinite(result)


class TestMasking:
    def test_apply_mask_normalizes(self):
        p = np.array([0.2, 0.8])
        m = np.array([0.5, 1.0])
        pc = apply_mask(p, m)
        assert abs(pc.sum() - 1.0) < 1e-9
        assert (pc > 0).all()

    def test_apply_mask_2d(self):
        """Multi-state masking."""
        pi = np.array([[0.5, 0.5], [0.3, 0.7]])
        mask = np.array([[0.1, 1.0], [1.0, 0.1]])
        pi_c = apply_mask(pi, mask)
        assert pi_c.shape == (2, 2)
        assert np.allclose(pi_c.sum(axis=1), 1.0)

    def test_softban_numerical_stability(self):
        """Large lambda should not cause overflow."""
        cost = np.array([0.0, 1.0, 2.0])
        mask = softban_mask(cost, lam=1000.0)
        assert np.all(np.isfinite(mask))
        assert mask[0] == 1.0
        assert mask[1] < 1e-100
        assert mask[2] < 1e-100

    def test_topk_cost_single_state(self):
        pi = np.array([0.1, 0.5, 0.3, 0.1])
        cost = topk_cost(pi, k=2)
        assert cost[1] == 1.0  # highest
        assert cost[2] == 1.0  # second highest
        assert cost[0] == 0.0
        assert cost[3] == 0.0

    def test_topk_discouragement_mask(self):
        pi = np.array([0.1, 0.6, 0.3])
        mask = topk_discouragement_mask(pi, k=1, lam=2.0)
        assert mask[1] < mask[0]  # top action should be discouraged
        assert mask[1] < mask[2]

    def test_combined_mask(self):
        pi = np.array([0.5, 0.3, 0.2])
        cost = np.array([0.0, 1.0, 0.5])
        mask = combined_mask(pi, cost=cost, topk=1, lam=1.0)
        assert np.all(mask > 0)
        assert np.all(mask <= 1.0)


class TestNoveltyAggregation:
    def test_novelty_per_state(self):
        pi = np.array([[0.5, 0.5], [0.8, 0.2]])
        pi_c = np.array([[0.3, 0.7], [0.6, 0.4]])
        novelties = novelty_per_state(pi_c, pi)
        assert len(novelties) == 2
        assert np.all(novelties >= 0)

    def test_aggregate_novelty_uniform(self):
        pi = np.array([[0.5, 0.5], [0.5, 0.5]])
        pi_c = np.array([[0.3, 0.7], [0.7, 0.3]])
        agg = aggregate_novelty(pi_c, pi)
        per_state = novelty_per_state(pi_c, pi)
        assert np.isclose(agg, per_state.mean())

    def test_aggregate_novelty_weighted(self):
        pi = np.array([[0.5, 0.5], [0.5, 0.5]])
        pi_c = np.array([[0.3, 0.7], [0.5, 0.5]])  # second state unchanged
        d = np.array([0.0, 1.0])  # all weight on second state
        agg = aggregate_novelty(pi_c, pi, d=d)
        assert agg < 1e-9  # second state has zero novelty

    def test_aggregate_novelty_1d_fallback(self):
        pi = np.array([0.5, 0.5])
        pi_c = np.array([0.3, 0.7])
        agg = aggregate_novelty(pi_c, pi)
        single = kl_divergence(pi_c, pi)
        assert np.isclose(agg, single)


class TestSelectionScore:
    def test_selection_score_monotone_in_N(self):
        s1 = selection_score(A=2, N=0, A_bar=1, novelty=0.1, alpha=1.0)
        s2 = selection_score(A=2, N=10, A_bar=1, novelty=0.1, alpha=1.0)
        assert s2 > s1

    def test_selection_score_monotone_in_A(self):
        s1 = selection_score(A=1, N=5, A_bar=2, novelty=0.1)
        s2 = selection_score(A=3, N=5, A_bar=2, novelty=0.1)
        assert s2 > s1

    def test_selection_score_decreases_with_novelty(self):
        s1 = selection_score(A=2, N=5, A_bar=1, novelty=0.1)
        s2 = selection_score(A=2, N=5, A_bar=1, novelty=0.5)
        assert s1 > s2

    def test_selection_score_zero_A_bar_safe(self):
        """Should not divide by zero."""
        s = selection_score(A=1, N=1, A_bar=0, novelty=0.1)
        assert np.isfinite(s)

    def test_score_family_variants(self):
        kwargs = dict(A=2, N=5, A_bar=1, novelty=0.2)
        v1 = selection_score_family(**kwargs, variant="v1")
        v2 = selection_score_family(**kwargs, variant="v2", beta=0.5)
        linear = selection_score_family(**kwargs, variant="linear")
        assert all(np.isfinite(x) for x in [v1, v2, linear])

    def test_score_family_invalid_variant(self):
        with pytest.raises(ValueError):
            selection_score_family(A=1, N=1, A_bar=1, novelty=0.1, variant="unknown")
