from src.agent0.metrics import self_consistency, r_unc, count_tool_calls, repetition_penalty


def test_self_consistency():
    votes = ["A", "A", "B"]
    y_tilde, p_hat = self_consistency(votes)
    assert y_tilde == "A"
    assert abs(p_hat - 2/3) < 1e-6


def test_r_unc():
    assert r_unc(0.5) == 1.0
    assert r_unc(1.0) == 0.0


def test_count_tool_calls():
    s = "some text ```output\n1\n``` and ```output\n2\n```"
    assert count_tool_calls(s) == 2


def test_repetition_penalty():
    xs = ["a", "b", "a", "c"]
    p = repetition_penalty(xs, lambda_rep=0.5)
    assert p >= 0
