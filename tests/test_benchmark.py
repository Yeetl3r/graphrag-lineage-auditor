"""Unit tests for the multi-case benchmark suite and retrieval metrics."""

from __future__ import annotations

from src.benchmark import run_benchmark


def test_benchmark_runs_deterministically_across_depths_2_to_6(tmp_path):
    report = run_benchmark(
        seed=42,
        timing_repeats=2,
        work_dir=str(tmp_path / "suite"),
        committed_data_dir=None,
        num_noise_files=15,
        num_noise_functions=60,
        num_noise_prompts=10,
    )

    assert report["metadata"]["num_cases"] == 18
    assert report["metadata"]["depth_range"] == [2, 6]

    # Every case must traverse distinct cross-file paths matching depth
    for case in report["cases"]:
        assert 2 <= case["depth"] <= 6
        assert len(case["expected_node_ids"]) == case["depth"] + 1
        assert len(set(case["expected_file_paths"])) == case["depth"]

    grag_overall = report["summary"]["local_graphrag"]["overall"]
    tfidf5_overall = report["summary"]["tfidf_top5"]["overall"]
    tfidf10_overall = report["summary"]["tfidf_top10"]["overall"]

    # Graph traversal recovers full multi-hop paths across all 18 cases
    assert grag_overall["exact_path_recall"] == 1.0
    assert grag_overall["exact_ordered_path_rate"] == 1.0
    assert grag_overall["hop_coverage_f1"] == 1.0
    assert grag_overall["mean_latency_ms"] >= 0.0
    assert grag_overall["mean_retrieved_tokens"] > 0

    # TF-IDF top-k cannot reconstruct full multi-hop chains as depth grows
    assert tfidf5_overall["exact_path_recall"] < grag_overall["exact_path_recall"]
    assert tfidf5_overall["hop_coverage_f1"] < grag_overall["hop_coverage_f1"]
    assert tfidf10_overall["mean_retrieved_tokens"] > tfidf5_overall["mean_retrieved_tokens"]

    # Depth breakdown covers every depth from 2 to 6
    assert set(report["summary"]["local_graphrag"]["by_depth"].keys()) == {
        "depth_2",
        "depth_3",
        "depth_4",
        "depth_5",
        "depth_6",
    }
