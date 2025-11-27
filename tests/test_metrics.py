from agent0.metrics import self_consistency, r_unc, count_tool_calls


def test_self_consistency_majority():
    votes = ["A", "A", "B"]
    y_tilde, p_hat = self_consistency(votes)
    assert y_tilde == "A"
    assert abs(p_hat - (2 / 3)) < 1e-6


def test_r_unc_extremes():
    assert r_unc(1.0) == 0.0
    assert r_unc(0.5) == 1.0


def test_count_tool_calls():
    text = "some text ```output\nprint('ok')\n``` more ```output\n2```"
    assert count_tool_calls(text) == 2
