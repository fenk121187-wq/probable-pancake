"""Unit tests for Agent0 metrics module."""
import pytest
from src.agent0 import metrics


class TestSelfConsistency:
    """Test self-consistency voting."""
    
    def test_majority_voting(self):
        """Test majority voting with clear majority."""
        votes = ["A", "A", "B"]
        y_tilde, p_hat = metrics.self_consistency(votes)
        assert y_tilde == "A"
        assert abs(p_hat - 2/3) < 1e-6
    
    def test_tie_handling(self):
        """Test handling of tie (should return first in counter)."""
        votes = ["A", "B"]
        y_tilde, p_hat = metrics.self_consistency(votes)
        assert y_tilde in ["A", "B"]
        assert abs(p_hat - 0.5) < 1e-6
    
    def test_single_vote(self):
        """Test with single vote."""
        votes = ["A"]
        y_tilde, p_hat = metrics.self_consistency(votes)
        assert y_tilde == "A"
        assert p_hat == 1.0
    
    def test_empty_votes(self):
        """Test with empty votes."""
        votes = []
        y_tilde, p_hat = metrics.self_consistency(votes)
        assert y_tilde == ""
        assert p_hat == 0.0


class TestUncertaintyReward:
    """Test R_unc computation."""
    
    def test_max_at_half(self):
        """R_unc should be maximum at p_hat=0.5."""
        assert metrics.r_unc(0.5) == 1.0
    
    def test_min_at_extremes(self):
        """R_unc should be minimum (0) at p_hat=0 and p_hat=1."""
        assert metrics.r_unc(0.0) == 0.0
        assert metrics.r_unc(1.0) == 0.0
    
    def test_symmetry(self):
        """R_unc should be symmetric around 0.5."""
        assert metrics.r_unc(0.3) == metrics.r_unc(0.7)
        assert metrics.r_unc(0.25) == metrics.r_unc(0.75)


class TestToolReward:
    """Test R_tool computation."""
    
    def test_no_tool_usage(self):
        """Should return 0 when no tool is used."""
        trajectories = [
            {"transcript": ["step 1", "step 2"]},
            {"transcript": ["step 1", "step 2"]},
        ]
        assert metrics.r_tool(trajectories) == 0.0
    
    def test_partial_tool_usage(self):
        """Should return fraction of trajectories with tool."""
        trajectories = [
            {"transcript": ["step 1", "<tool>output</tool>"]},
            {"transcript": ["step 1", "step 2"]},
        ]
        assert metrics.r_tool(trajectories) == 0.5
    
    def test_all_tool_usage(self):
        """Should return 1.0 when all trajectories use tool."""
        trajectories = [
            {"transcript": ["<tool>output</tool>"]},
            {"transcript": ["<tool>output</tool>"]},
        ]
        assert metrics.r_tool(trajectories) == 1.0
    
    def test_empty_trajectories(self):
        """Should return 0 with empty trajectories."""
        assert metrics.r_tool([]) == 0.0


class TestRepetitionPenalty:
    """Test R_rep computation."""
    
    def test_no_duplicates(self):
        """Should return 0 for all unique tasks."""
        tasks = ["task1", "task2", "task3", "task4"]
        penalties = metrics.r_rep(tasks, lambda_rep=0.5)
        assert all(p == 0.0 for p in penalties)
    
    def test_all_duplicates(self):
        """Should penalize identical tasks."""
        tasks = ["task", "task", "task", "task"]
        penalties = metrics.r_rep(tasks, lambda_rep=0.5)
        # Each task appears 4 times in batch of 4: 0.5 * 4 / 4 = 0.5
        assert all(p == 0.5 for p in penalties)
    
    def test_partial_duplicates(self):
        """Should proportionally penalize duplicates."""
        tasks = ["a", "a", "b", "c"]
        penalties = metrics.r_rep(tasks, lambda_rep=0.5)
        # "a" appears twice: 0.5 * 2 / 4 = 0.25
        # "b" and "c" appear once: 0.5 * 1 / 4 = 0.125
        assert abs(penalties[0] - 0.25) < 1e-6
        assert abs(penalties[1] - 0.25) < 1e-6
        assert abs(penalties[2] - 0.125) < 1e-6
        assert abs(penalties[3] - 0.125) < 1e-6


class TestCompositeReward:
    """Test composite reward computation."""
    
    def test_basic_composition(self):
        """Test basic reward composition."""
        r_c = metrics.composite_reward_c(
            r_unc_val=1.0,
            r_tool_val=0.5,
            r_rep_val=0.1,
            lambda_unc=1.0,
            lambda_tool=1.0,
        )
        # 1.0 * (1.0 * 1.0 + 1.0 * 0.5 - 0.1) = 1.4
        assert abs(r_c - 1.4) < 1e-6
    
    def test_zero_format_invalidates_reward(self):
        """Test that r_format=0 zeros out reward."""
        r_c = metrics.composite_reward_c(
            r_unc_val=1.0,
            r_tool_val=1.0,
            r_rep_val=0.0,
            r_format=0.0,
        )
        assert r_c == 0.0
    
    def test_clipping_to_zero(self):
        """Test that negative rewards are clipped to 0."""
        r_c = metrics.composite_reward_c(
            r_unc_val=0.1,
            r_tool_val=0.1,
            r_rep_val=1.0,
        )
        assert r_c == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
