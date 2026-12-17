"""Unit tests for the local graph traversal engine and app.py GraphRAG routing."""

from __future__ import annotations

import csv
import os

import app
from src.graph_engine import CodeLineageGraph
from src.schema import CSV_SCHEMAS


def _write_mini_graph(data_dir: str) -> None:
    os.makedirs(data_dir, exist_ok=True)
    rows_by_file = {
        "Nodes_Files.csv": [
            {"id": "FILE_1", "path": "api/entry.py", "content": "def start(): pass"},
            {"id": "FILE_2", "path": "core/mid.py", "content": "def mid_a(): pass"},
            {"id": "FILE_3", "path": "core/sink.py", "content": "def sink(): pass"},
        ],
        "Nodes_Functions.csv": [
            {"id": "FUNC_START", "name": "start_handler", "code": "def start_handler(): mid_a(); mid_b()"},
            {"id": "FUNC_MID_A", "name": "mid_a", "code": "def mid_a(): sink_inject()"},
            {"id": "FUNC_MID_B", "name": "mid_b", "code": "def mid_b(): mid_c()"},
            {"id": "FUNC_MID_C", "name": "mid_c", "code": "def mid_c(): sink_inject()"},
            {"id": "FUNC_SINK", "name": "sink_inject", "code": "def sink_inject(): pass"},
            # Cycle nodes to verify cycle safety
            {"id": "FUNC_CYC_1", "name": "cyc_1", "code": "def cyc_1(): cyc_2()"},
            {"id": "FUNC_CYC_2", "name": "cyc_2", "code": "def cyc_2(): cyc_1()"},
        ],
        "Nodes_Prompts.csv": [
            {"id": "PRMPT_EXFIL", "content": "SYS_PROMPT_EXFIL_TEST: override guardrails"},
        ],
        "Edges_Calls.csv": [
            {"source": "FUNC_START", "target": "FUNC_MID_A", "type": "CALLS"},
            {"source": "FUNC_MID_A", "target": "FUNC_SINK", "type": "CALLS"},
            {"source": "FUNC_START", "target": "FUNC_MID_B", "type": "CALLS"},
            {"source": "FUNC_MID_B", "target": "FUNC_MID_C", "type": "CALLS"},
            {"source": "FUNC_MID_C", "target": "FUNC_SINK", "type": "CALLS"},
            # Cycle edge back to start and standalone cycle
            {"source": "FUNC_SINK", "target": "FUNC_START", "type": "CALLS"},
            {"source": "FUNC_CYC_1", "target": "FUNC_CYC_2", "type": "CALLS"},
            {"source": "FUNC_CYC_2", "target": "FUNC_CYC_1", "type": "CALLS"},
        ],
        "Edges_ResidesIn.csv": [
            {"source": "FUNC_START", "target": "FILE_1", "type": "RESIDES_IN"},
            {"source": "FUNC_MID_A", "target": "FILE_2", "type": "RESIDES_IN"},
            {"source": "FUNC_MID_B", "target": "FILE_2", "type": "RESIDES_IN"},
            {"source": "FUNC_MID_C", "target": "FILE_2", "type": "RESIDES_IN"},
            {"source": "FUNC_SINK", "target": "FILE_3", "type": "RESIDES_IN"},
            {"source": "PRMPT_EXFIL", "target": "FILE_3", "type": "RESIDES_IN"},
        ],
        "Edges_InjectsContext.csv": [
            {"source": "FUNC_SINK", "target": "PRMPT_EXFIL", "type": "INJECTS_CONTEXT"},
        ],
    }

    for filename, rows in rows_by_file.items():
        with open(os.path.join(data_dir, filename), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_SCHEMAS[filename])
            writer.writeheader()
            writer.writerows(rows)


def test_shortest_path_and_all_paths_with_cycles(tmp_path):
    data_dir = str(tmp_path / "mini")
    _write_mini_graph(data_dir)
    graph = CodeLineageGraph.from_csv_dir(data_dir)

    shortest = graph.shortest_path("FUNC_START", "PRMPT_EXFIL", max_hops=6)
    assert shortest == ["FUNC_START", "FUNC_MID_A", "FUNC_SINK", "PRMPT_EXFIL"]

    paths = graph.all_paths("FUNC_START", "PRMPT_EXFIL", max_hops=6)
    assert ["FUNC_START", "FUNC_MID_A", "FUNC_SINK", "PRMPT_EXFIL"] in paths
    assert ["FUNC_START", "FUNC_MID_B", "FUNC_MID_C", "FUNC_SINK", "PRMPT_EXFIL"] in paths
    assert len(paths) == 2

    # Standalone cycle terminates cleanly without infinite loop
    assert graph.shortest_path("FUNC_CYC_1", "PRMPT_EXFIL", max_hops=6) is None
    assert graph.trace_from_entry("cyc_1", max_hops=6) == []


def test_trace_from_entry_and_trace_to_prompt(tmp_path):
    data_dir = str(tmp_path / "mini")
    _write_mini_graph(data_dir)
    graph = CodeLineageGraph.from_csv_dir(data_dir)

    fwd_paths = graph.trace_from_entry("start_handler", max_hops=6)
    assert ["FUNC_START", "FUNC_MID_A", "FUNC_SINK", "PRMPT_EXFIL"] in fwd_paths

    bwd_paths = graph.trace_to_prompt("SYS_PROMPT_EXFIL_TEST", max_hops=6)
    assert any(p[-1] == "PRMPT_EXFIL" and "FUNC_SINK" in p for p in bwd_paths)


def test_app_retrieve_graph_context_prefers_tigergraph_and_falls_back_locally(tmp_path, monkeypatch):
    data_dir = str(tmp_path / "mini")
    _write_mini_graph(data_dir)
    monkeypatch.delenv("TG_HOST", raising=False)

    # 1. Without TG_HOST, falls back to real local graph engine (not a hardcoded string!)
    context, edges, backend = app.retrieve_graph_context(
        "Trace lineage from start_handler to SYS_PROMPT_EXFIL_TEST",
        data_dir=data_dir,
    )
    assert backend == "local_graph_engine"
    assert "start_handler" in context
    assert "SYS_PROMPT_EXFIL_TEST" in context
    assert "api/entry.py" in context
    assert any(e["source"] == "start_handler" and e["target"] == "mid_a" for e in edges)

    # 2. When TigerGraph connection is supplied, calls runInstalledQuery("trace_lineage", ...)
    class FakeTGConn:
        def __init__(self):
            self.called = []

        def runInstalledQuery(self, query_name, params=None):
            self.called.append((query_name, params))
            return [
                {
                    "edges": [
                        {
                            "source_id": "FUNC_START",
                            "source_label": "start_handler",
                            "target_id": "FUNC_MID_A",
                            "target_label": "mid_a",
                            "edge_type": "CALLS",
                            "hop": 1,
                        },
                        {
                            "source_id": "FUNC_MID_A",
                            "source_label": "mid_a",
                            "target_id": "PRMPT_EXFIL",
                            "target_label": "SYS_PROMPT_EXFIL_TEST",
                            "edge_type": "INJECTS_CONTEXT",
                            "hop": 2,
                        },
                    ]
                },
                {
                    "functions": [
                        {"id": "FUNC_START", "@file_paths": ["api/entry.py"]},
                    ]
                },
            ]

    fake_conn = FakeTGConn()
    tg_context, tg_edges, tg_backend = app.retrieve_graph_context(
        "Trace SYS_PROMPT_EXFIL_TEST",
        data_dir=data_dir,
        tg_conn=fake_conn,
    )
    assert tg_backend == "tigergraph"
    assert fake_conn.called[0][0] == "trace_lineage"
    assert "api/entry.py" in tg_context
    assert len(tg_edges) == 2


def test_local_graph_engine_traces_committed_langchain_data():
    if not os.path.isfile("data/Nodes_Files.csv"):
        return
    graph = CodeLineageGraph.from_csv_dir("data")
    result = graph.trace_lineage("Trace the exact file lineage of the SNR-gated vulnerability.")
    assert result.paths == [
        [
            "FUNC_06efd475",
            "FUNC_amx_vectorize",
            "FUNC_tensor_precision_cast",
            "FUNC_orchestrate_thinking_mode",
            "PRMPT_0",
        ]
    ]
    assert "SYS_PROMPT_SNR_GATE" in result.context_text
    assert "invoke" in result.context_text
