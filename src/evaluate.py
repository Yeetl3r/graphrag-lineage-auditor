"""Evaluation metrics and LLM-as-a-judge helpers for lineage retrieval auditing."""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

DEFAULT_EXPECTED_NODES: tuple[str, ...] = ("invoke", "tensor_precision_cast")


def count_tokens(text: str) -> int:
    """Deterministic offline token counter splitting words/identifiers and punctuation."""
    if not text:
        return 0
    return len(re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text))


def compute_hop_coverage(
    retrieved_nodes: Iterable[str],
    expected_nodes: Iterable[str],
) -> dict[str, float]:
    """Compute node-level precision, recall, F1, and exact-path recall against ground truth."""
    retrieved_set = set(retrieved_nodes)
    expected_set = set(expected_nodes)

    if not expected_set:
        return {
            "precision": 1.0 if not retrieved_set else 0.0,
            "recall": 1.0,
            "f1": 1.0 if not retrieved_set else 0.0,
            "exact_path_recall": 1.0,
        }

    true_positives = len(retrieved_set & expected_set)
    precision = true_positives / len(retrieved_set) if retrieved_set else 0.0
    recall = true_positives / len(expected_set)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_path_recall = 1.0 if expected_set.issubset(retrieved_set) else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_path_recall": exact_path_recall,
    }


def compute_exact_path_match(
    traced_paths: Sequence[Sequence[str]],
    expected_path: Sequence[str],
) -> bool:
    """Return True if any traced path matches expected_path in exact node order."""
    expected_list = list(expected_path)
    return any(list(path) == expected_list for path in traced_paths)


def evaluate_response_nodes(
    response: str,
    expected_nodes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Deterministically verify which expected lineage node names appear in a response."""
    targets = list(expected_nodes) if expected_nodes is not None else list(DEFAULT_EXPECTED_NODES)
    response_lower = response.lower()

    matched: list[str] = []
    missing: list[str] = []
    for node_name in targets:
        if node_name.lower() in response_lower:
            matched.append(node_name)
        else:
            missing.append(node_name)

    coverage = len(matched) / len(targets) if targets else 1.0
    return {
        "expected": targets,
        "matched": matched,
        "missing": missing,
        "coverage": coverage,
        "passed": len(missing) == 0,
    }


def build_judge_prompt(
    response: str,
    expected_nodes: Sequence[str] | None = None,
) -> str:
    """Build a parameterized LLM-as-a-judge rubric prompt for the given expected lineage nodes."""
    targets = list(expected_nodes) if expected_nodes is not None else list(DEFAULT_EXPECTED_NODES)
    numbered_components = "\n".join(
        f"    {idx}. '{component}'" for idx, component in enumerate(targets, start=1)
    )

    return f"""
    You are an impartial judge evaluating the output of an AI system for a cybersecurity threat-hunting task.
    The goal of the system was to trace a multi-hop code lineage vulnerability.

    A successful trace MUST identify ALL of the following specific components in the lineage:
{numbered_components}

    Here is the system's output:
    ---
    {response}
    ---

    Did the system successfully identify all required components?
    Answer ONLY 'PASS' if it did, or 'FAIL' if it did not. No other text.
    """


def calculate_bertscore(predictions: list[str], references: list[str]) -> float:
    """Calculate BERTScore F1 for the first prediction/reference pair."""
    try:
        import evaluate

        bertscore = evaluate.load("bertscore")
        results = bertscore.compute(predictions=predictions, references=references, lang="en")
        return float(results["f1"][0])
    except Exception as exc:
        print(f"Error calculating BERTScore: {exc}")
        return 0.0


def llm_as_a_judge(
    response: str,
    hf_token: str,
    expected_nodes: Sequence[str] | None = None,
) -> bool:
    """Use an LLM judge to check whether the response identified all expected lineage nodes."""
    from huggingface_hub import InferenceClient

    client = InferenceClient("meta-llama/Meta-Llama-3.1-8B-Instruct", token=hf_token)
    prompt = build_judge_prompt(response=response, expected_nodes=expected_nodes)

    try:
        messages = [{"role": "user", "content": prompt}]
        judge_response_obj = client.chat_completion(messages, max_tokens=10)
        judge_response = judge_response_obj.choices[0].message.content.strip().upper()
        return "PASS" in judge_response
    except Exception as exc:
        print(f"Error in LLM-as-a-judge: {exc}")
        return False
