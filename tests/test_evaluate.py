"""Unit tests for evaluation metrics and parameterized judge prompt helpers."""

from __future__ import annotations

from src.evaluate import (
    build_judge_prompt,
    compute_exact_path_match,
    compute_hop_coverage,
    count_tokens,
    evaluate_response_nodes,
)


def test_compute_hop_coverage_exact_and_partial():
    expected = ["A", "B", "C", "D"]

    exact = compute_hop_coverage(["A", "B", "C", "D"], expected)
    assert exact == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_path_recall": 1.0}

    partial = compute_hop_coverage(["A", "D", "X", "Y"], expected)
    assert partial["precision"] == 0.5
    assert partial["recall"] == 0.5
    assert partial["f1"] == 0.5
    assert partial["exact_path_recall"] == 0.0

    superset = compute_hop_coverage(["A", "B", "C", "D", "EXTRA"], expected)
    assert superset["recall"] == 1.0
    assert superset["exact_path_recall"] == 1.0
    assert superset["precision"] == 0.8


def test_compute_exact_path_match():
    assert compute_exact_path_match([["A", "B", "C"]], ["A", "B", "C"]) is True
    assert compute_exact_path_match([["A", "C", "B"]], ["A", "B", "C"]) is False
    assert compute_exact_path_match([], ["A", "B"]) is False


def test_evaluate_response_nodes_parameterized():
    resp = "The chain starts at entry_auth and flows via relay_stage to SYS_PROMPT_LEAK."
    res = evaluate_response_nodes(resp, expected_nodes=["entry_auth", "relay_stage", "SYS_PROMPT_LEAK"])
    assert res["passed"] is True
    assert res["coverage"] == 1.0
    assert res["missing"] == []

    res_missing = evaluate_response_nodes(
        resp, expected_nodes=["entry_auth", "missing_hop", "SYS_PROMPT_LEAK"]
    )
    assert res_missing["passed"] is False
    assert res_missing["missing"] == ["missing_hop"]


def test_build_judge_prompt_uses_parameterized_nodes():
    prompt = build_judge_prompt(
        response="Found foo -> bar -> baz",
        expected_nodes=["foo", "bar", "baz"],
    )
    assert "1. 'foo'" in prompt
    assert "2. 'bar'" in prompt
    assert "3. 'baz'" in prompt
    assert "tensor_precision_cast" not in prompt


def test_count_tokens():
    assert count_tokens("") == 0
    # ['def', 'foo', '(', 'x', ')', ':', 'return', 'x', '+', '1'] -> 10 tokens
    assert count_tokens("def foo(x): return x + 1") == 10
