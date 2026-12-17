"""Unit tests for the local graph traversal engine and app.py GraphRAG routing."""

from __future__ import annotations

import csv
import os
import re
import sys
import types
from pathlib import Path

import app
from src.graph_engine import CodeLineageGraph
from src.schema import CSV_SCHEMAS

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def test_gsql_static_syntax_validity():
    trace_gsql = (REPO_ROOT / "gsql" / "trace_lineage.gsql").read_text(encoding="utf-8")
    assert re.search(r"\bindegree\b", trace_gsql, flags=re.IGNORECASE) is None
    assert 'f.outdegree("CALLED_BY") == 0' in trace_gsql

    load_gsql = (REPO_ROOT / "gsql" / "load_job.gsql").read_text(encoding="utf-8")
    assert re.search(r"\bLIKE\b", load_gsql, flags=re.IGNORECASE) is None
    assert 'WHERE $"source" >= "FUNC_" AND $"source" < "FUNC`"' in load_gsql
    assert 'WHERE $"source" >= "PRMPT_" AND $"source" < "PRMPT`"' in load_gsql

    # Verify exact prefix equivalence of the GSQL ASCII range bounds.
    samples = [
        "FUNC_0",
        "FUNC_amx_vectorize",
        "FUNC_~~~",
        "FUNC",
        "FUNCA",
        "FUNC`",
        "PRMPT_0",
        "PRMPT_BENIGN_499",
        "PRMPT",
        "PRMPT0",
        "PRMPT`",
        "FILE_1",
    ]
    for sample in samples:
        assert ("FUNC_" <= sample < "FUNC`") == sample.startswith("FUNC_")
        assert ("PRMPT_" <= sample < "PRMPT`") == sample.startswith("PRMPT_")

    resides_csv = REPO_ROOT / "data" / "Edges_ResidesIn.csv"
    if resides_csv.is_file():
        with resides_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                src = row["source"]
                assert ("FUNC_" <= src < "FUNC`") == src.startswith("FUNC_")
                assert ("PRMPT_" <= src < "PRMPT`") == src.startswith("PRMPT_")


def test_extract_tg_token_handles_str_tuple_and_dict():
    assert app._extract_tg_token("plain-token-123") == "plain-token-123"
    assert app._extract_tg_token(("tuple-token-456", 1735689600, "2025-01-01 00:00:00")) == (
        "tuple-token-456"
    )
    assert app._extract_tg_token(["list-token-789", 1735689600]) == "list-token-789"
    assert app._extract_tg_token({"token": "dict-token-000"}) == "dict-token-000"
    assert app._extract_tg_token("") == ""
    assert app._extract_tg_token(()) == ""
    assert app._extract_tg_token(None) == ""


def test_get_tg_conn_caches_and_reads_tg_secret(monkeypatch):
    counters = {"init": 0, "createSecret": 0, "getToken": []}
    token_return_value: list[object] = [("tok_from_tuple", 1735689600, "2025-01-01 00:00:00")]

    class FakeTigerGraphConnection:
        def __init__(self, host, graphname, username, password):
            counters["init"] += 1
            self.host = host
            self.graphname = graphname
            self.username = username
            self.password = password
            self.apiToken = None

        def createSecret(self):
            counters["createSecret"] += 1
            return f"generated-secret-{counters['createSecret']}"

        def getToken(self, secret):
            counters["getToken"].append(secret)
            return token_return_value[0]

    fake_tg = types.ModuleType("pyTigerGraph")
    fake_tg.TigerGraphConnection = FakeTigerGraphConnection
    monkeypatch.setitem(sys.modules, "pyTigerGraph", fake_tg)

    monkeypatch.setenv("TG_HOST", "https://tg.example.invalid")
    monkeypatch.setenv("TG_USERNAME", "tigergraph")
    monkeypatch.setenv("TG_PASSWORD", "tigergraph")
    monkeypatch.setenv("TG_GRAPHNAME", "RepoGraph")
    monkeypatch.setenv("TG_SECRET", "precreated-secret-abc")
    monkeypatch.delenv("TG_API_TOKEN", raising=False)
    app._create_cached_tg_conn.clear()

    # 1. With TG_SECRET set and getToken() returning a tuple: zero createSecret calls, cached across runs.
    conn1 = app.get_tg_conn()
    conn2 = app.get_tg_conn()
    assert conn1 is not None
    assert conn1 is conn2
    assert conn1.apiToken == "tok_from_tuple"
    assert counters["init"] == 1
    assert counters["createSecret"] == 0
    assert counters["getToken"] == ["precreated-secret-abc"]

    # 2. Without TG_SECRET and getToken() returning a str: createSecret called at most once due to caching.
    monkeypatch.delenv("TG_SECRET", raising=False)
    token_return_value[0] = "tok_plain_str"
    app._create_cached_tg_conn.clear()

    conn3 = app.get_tg_conn()
    conn4 = app.get_tg_conn()
    assert conn3 is not None
    assert conn3 is conn4
    assert conn3.apiToken == "tok_plain_str"
    assert counters["createSecret"] == 1
    assert counters["getToken"][-1] == "generated-secret-1"
    app._create_cached_tg_conn.clear()
