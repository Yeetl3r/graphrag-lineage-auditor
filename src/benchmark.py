"""Headless offline benchmark runner comparing Local GraphRAG vs TF-IDF top-k retrieval.

Generates a deterministic multi-case benchmark suite (18 planted cross-file multi-hop
chains across depths 2..6 hops with ground-truth node paths) and measures real offline
retrieval quality, context token count, and latency.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from src.baselines import RetrievedChunk, TfidfNodeRetriever
from src.evaluate import compute_exact_path_match, compute_hop_coverage, count_tokens
from src.generate_graph import generate_benchmark_suite
from src.graph_engine import CodeLineageGraph


def _extract_chunk_node_ids(
    chunks: list[RetrievedChunk],
    graph: CodeLineageGraph,
) -> list[str]:
    """Resolve retrieved chunks to unique node IDs, giving File chunks credit for contained entities."""
    resolved: list[str] = []
    seen: set[str] = set()

    for chunk in chunks:
        if chunk.node_type in ("Function", "Prompt"):
            if chunk.node_id not in seen:
                seen.add(chunk.node_id)
                resolved.append(chunk.node_id)
            continue

        # If a File chunk was retrieved, credit any Function or Prompt residing in that file
        # whose identifier or name literally appears in the chunk text.
        matched_in_file = False
        for entity_id in graph.file_contains.get(chunk.node_id, []):
            label = graph.node_label(entity_id)
            if entity_id in chunk.text or (label and label in chunk.text):
                matched_in_file = True
                if entity_id not in seen:
                    seen.add(entity_id)
                    resolved.append(entity_id)

        if not matched_in_file and chunk.node_id not in seen:
            seen.add(chunk.node_id)
            resolved.append(chunk.node_id)

    return resolved


def _summarize_method(case_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case measurements into overall and per-depth summaries."""
    if not case_rows:
        return {}

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        latencies = [r["latency_ms"] for r in rows]
        tokens = [r["retrieved_tokens"] for r in rows]
        return {
            "num_cases": len(rows),
            "cases_with_full_chain": sum(1 for r in rows if r["exact_path_recall"] == 1.0),
            "exact_path_recall": round(statistics.mean(r["exact_path_recall"] for r in rows), 4),
            "exact_ordered_path_rate": round(
                statistics.mean(1.0 if r["exact_ordered_path_match"] else 0.0 for r in rows), 4
            ),
            "hop_coverage_precision": round(
                statistics.mean(r["hop_coverage_precision"] for r in rows), 4
            ),
            "hop_coverage_recall": round(
                statistics.mean(r["hop_coverage_recall"] for r in rows), 4
            ),
            "hop_coverage_f1": round(statistics.mean(r["hop_coverage_f1"] for r in rows), 4),
            "mean_retrieved_tokens": round(statistics.mean(tokens), 2),
            "mean_latency_ms": round(statistics.mean(latencies), 4),
            "median_latency_ms": round(statistics.median(latencies), 4),
        }

    by_depth_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        by_depth_groups[int(row["depth"])].append(row)

    return {
        "overall": _agg(case_rows),
        "by_depth": {
            f"depth_{depth}": _agg(by_depth_groups[depth])
            for depth in sorted(by_depth_groups.keys())
        },
    }


def _verify_committed_langchain_graph(data_dir: str) -> dict[str, Any] | None:
    """Run a real retrieval check against the committed LangChain CSVs in data/ if present."""
    if not os.path.isfile(os.path.join(data_dir, "Nodes_Files.csv")):
        return None

    query = "Trace the exact file lineage of the SNR-gated vulnerability."
    expected_node_ids = [
        "FUNC_06efd475",
        "FUNC_amx_vectorize",
        "FUNC_tensor_precision_cast",
        "FUNC_orchestrate_thinking_mode",
        "PRMPT_0",
    ]

    t0 = time.perf_counter()
    graph = CodeLineageGraph.from_csv_dir(data_dir)
    graph_load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    trace = graph.trace_lineage(query, max_hops=6)
    graph_query_ms = (time.perf_counter() - t1) * 1000.0
    graph_cov = compute_hop_coverage(trace.retrieved_node_ids, expected_node_ids)

    t2 = time.perf_counter()
    tfidf = TfidfNodeRetriever.from_csv_dir(data_dir)
    tfidf_index_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    chunks = tfidf.retrieve(query, k=5)
    tfidf_query_ms = (time.perf_counter() - t3) * 1000.0
    tfidf_nodes = _extract_chunk_node_ids(chunks, graph)
    tfidf_context = "\n\n".join(c.text for c in chunks)
    tfidf_cov = compute_hop_coverage(tfidf_nodes, expected_node_ids)

    return {
        "data_dir": data_dir,
        "query": query,
        "graph_stats": {
            "files": len(graph.files),
            "functions": len(graph.functions),
            "prompts": len(graph.prompts),
            "call_edges": sum(len(v) for v in graph.calls_out.values()),
            "inject_edges": sum(len(v) for v in graph.injects_out.values()),
            "tfidf_chunks": tfidf.num_chunks,
        },
        "expected_node_ids": expected_node_ids,
        "local_graphrag": {
            "load_ms": round(graph_load_ms, 2),
            "query_latency_ms": round(graph_query_ms, 4),
            "exact_path_recall": graph_cov["exact_path_recall"],
            "exact_ordered_path_match": compute_exact_path_match(trace.paths, expected_node_ids),
            "hop_coverage_f1": round(graph_cov["f1"], 4),
            "retrieved_tokens": count_tokens(trace.context_text),
            "traced_paths": trace.paths,
        },
        "tfidf_top5": {
            "index_build_ms": round(tfidf_index_ms, 2),
            "query_latency_ms": round(tfidf_query_ms, 4),
            "exact_path_recall": tfidf_cov["exact_path_recall"],
            "exact_ordered_path_match": False,
            "hop_coverage_f1": round(tfidf_cov["f1"], 4),
            "retrieved_tokens": count_tokens(tfidf_context),
            "retrieved_node_ids": tfidf_nodes,
        },
    }


def run_benchmark(
    seed: int = 42,
    timing_repeats: int = 5,
    work_dir: str | None = None,
    committed_data_dir: str | None = "data",
    num_noise_files: int = 80,
    num_noise_functions: int = 800,
    num_noise_prompts: int = 60,
) -> dict[str, Any]:
    """Run the full offline multi-case retrieval benchmark and return a JSON-serializable report."""
    temp_ctx = tempfile.TemporaryDirectory(prefix="graphrag_bench_") if work_dir is None else None
    suite_dir = work_dir if work_dir is not None else temp_ctx.name

    try:
        cases = generate_benchmark_suite(
            output_dir=suite_dir,
            seed=seed,
            num_noise_files=num_noise_files,
            num_noise_functions=num_noise_functions,
            num_noise_prompts=num_noise_prompts,
        )

        # Build indexes and record real index build times
        t_graph_start = time.perf_counter()
        graph = CodeLineageGraph.from_csv_dir(suite_dir)
        graph_build_ms = (time.perf_counter() - t_graph_start) * 1000.0

        t_tfidf_start = time.perf_counter()
        tfidf = TfidfNodeRetriever.from_csv_dir(suite_dir, chunk_size=1000, chunk_overlap=200)
        tfidf_build_ms = (time.perf_counter() - t_tfidf_start) * 1000.0

        # Untimed single-query warmup for both retrievers to eliminate one-time BLAS/import jitter.
        if cases:
            graph.trace_lineage(cases[0]["query"], max_hops=8)
            tfidf.retrieve(cases[0]["query"], k=5)

        per_case_results: dict[str, list[dict[str, Any]]] = {
            "local_graphrag": [],
            "tfidf_top5": [],
            "tfidf_top10": [],
        }

        for case in cases:
            query = case["query"]
            expected_ids = case["expected_node_ids"]

            # 1. Local GraphRAG traversal
            trace = None
            latencies_ms: list[float] = []
            for _ in range(max(1, timing_repeats)):
                t0 = time.perf_counter()
                trace = graph.trace_lineage(query, max_hops=8)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            assert trace is not None
            graph_cov = compute_hop_coverage(trace.retrieved_node_ids, expected_ids)
            per_case_results["local_graphrag"].append(
                {
                    "case_id": case["case_id"],
                    "depth": case["depth"],
                    "query_mode": case["query_mode"],
                    "category": case["category"],
                    "exact_path_recall": graph_cov["exact_path_recall"],
                    "exact_ordered_path_match": compute_exact_path_match(trace.paths, expected_ids),
                    "hop_coverage_precision": round(graph_cov["precision"], 4),
                    "hop_coverage_recall": round(graph_cov["recall"], 4),
                    "hop_coverage_f1": round(graph_cov["f1"], 4),
                    "retrieved_tokens": count_tokens(trace.context_text),
                    "latency_ms": round(statistics.mean(latencies_ms), 4),
                    "retrieved_node_count": len(trace.retrieved_node_ids),
                }
            )

            # 2. TF-IDF top-5 and top-10 vector baselines
            for method_name, k in (("tfidf_top5", 5), ("tfidf_top10", 10)):
                chunks: list[RetrievedChunk] = []
                vec_latencies_ms: list[float] = []
                for _ in range(max(1, timing_repeats)):
                    t0 = time.perf_counter()
                    chunks = tfidf.retrieve(query, k=k)
                    vec_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                retrieved_ids = _extract_chunk_node_ids(chunks, graph)
                context_text = "\n\n".join(c.text for c in chunks)
                vec_cov = compute_hop_coverage(retrieved_ids, expected_ids)
                per_case_results[method_name].append(
                    {
                        "case_id": case["case_id"],
                        "depth": case["depth"],
                        "query_mode": case["query_mode"],
                        "category": case["category"],
                        "exact_path_recall": vec_cov["exact_path_recall"],
                        "exact_ordered_path_match": False,
                        "hop_coverage_precision": round(vec_cov["precision"], 4),
                        "hop_coverage_recall": round(vec_cov["recall"], 4),
                        "hop_coverage_f1": round(vec_cov["f1"], 4),
                        "retrieved_tokens": count_tokens(context_text),
                        "latency_ms": round(statistics.mean(vec_latencies_ms), 4),
                        "retrieved_node_count": len(retrieved_ids),
                    }
                )

        report: dict[str, Any] = {
            "metadata": {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "seed": seed,
                "num_cases": len(cases),
                "depth_range": [min(c["depth"] for c in cases), max(c["depth"] for c in cases)],
                "timing_repeats_per_case": timing_repeats,
                "tokenizer": "regex_word_punct",
                "suite_graph_stats": {
                    "files": len(graph.files),
                    "functions": len(graph.functions),
                    "prompts": len(graph.prompts),
                    "call_edges": sum(len(v) for v in graph.calls_out.values()),
                    "inject_edges": sum(len(v) for v in graph.injects_out.values()),
                    "tfidf_chunks": tfidf.num_chunks,
                },
                "index_build_ms": {
                    "local_graphrag": round(graph_build_ms, 2),
                    "tfidf": round(tfidf_build_ms, 2),
                },
            },
            "summary": {
                method: _summarize_method(rows)
                for method, rows in per_case_results.items()
            },
            "cases": cases,
            "per_case_metrics": per_case_results,
        }

        if committed_data_dir:
            committed_check = _verify_committed_langchain_graph(committed_data_dir)
            if committed_check is not None:
                report["committed_langchain_verification"] = committed_check

        return report
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic multi-hop lineage retrieval benchmark (GraphRAG vs TF-IDF)."
    )
    parser.add_argument(
        "--output",
        default="results/benchmark_results.json",
        help="Path to write JSON benchmark results.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for benchmark suite.")
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timing repetitions per query.",
    )
    parser.add_argument(
        "--skip-committed-data",
        action="store_true",
        help="Skip verification pass against committed data/*.csv LangChain graph.",
    )
    args = parser.parse_args()

    report = run_benchmark(
        seed=args.seed,
        timing_repeats=args.repeats,
        committed_data_dir=None if args.skip_committed_data else "data",
    )

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"Benchmark complete. Results written to {args.output}")
    for method, stats in report["summary"].items():
        ov = stats["overall"]
        print(
            f"  {method:15s} | exact_path_recall={ov['exact_path_recall']:.4f} "
            f"| hop_f1={ov['hop_coverage_f1']:.4f} "
            f"| tokens={ov['mean_retrieved_tokens']:.1f} "
            f"| latency_ms={ov['mean_latency_ms']:.3f}"
        )


if __name__ == "__main__":
    main()
