"""Unit tests for hierarchical AST call-graph resolution in src/parse_repo.py."""

from __future__ import annotations

import csv
import os

from src.parse_repo import parse_repo
from src.schema import validate_graph_dir


def _load_edges_by_name(output_dir: str) -> set[tuple[str, str]]:
    """Return set of (caller_rel_path:name, callee_rel_path:name) pairs from parsed CSVs."""
    files = {}
    with open(os.path.join(output_dir, "Nodes_Files.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            files[row["id"]] = row["path"]

    func_file = {}
    with open(os.path.join(output_dir, "Edges_ResidesIn.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["source"].startswith("FUNC_"):
                func_file[row["source"]] = files.get(row["target"], "")

    funcs = {}
    with open(os.path.join(output_dir, "Nodes_Functions.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            funcs[row["id"]] = f"{func_file.get(row['id'], '')}:{row['name']}"

    edges: set[tuple[str, str]] = set()
    with open(os.path.join(output_dir, "Edges_Calls.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            edges.add((funcs[row["source"]], funcs[row["target"]]))
    return edges


def test_hierarchical_ast_call_resolution(tmp_path):
    repo = tmp_path / "sample_repo"
    pkg = repo / "pkg"
    pkg.mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # Module A defines helper() and an ambiguous shared()
    (pkg / "alpha.py").write_text(
        "def helper():\n"
        "    return 1\n\n"
        "def shared():\n"
        "    return 'alpha'\n\n"
        "def unique_global_sink():\n"
        "    return 'unique'\n",
        encoding="utf-8",
    )

    # Module B defines its own helper(), its own shared(), and calls:
    # 1. helper() -> must resolve to SAME-FILE pkg/beta.py:helper, NOT alpha.py:helper
    # 2. alpha_helper() via `from .alpha import helper as alpha_helper` -> pkg/alpha.py:helper
    # 3. unique_global_sink() unimported -> unique global fallback -> pkg/alpha.py:unique_global_sink
    # 4. ambiguous() unimported (defined in both mod_x and mod_y) -> MUST NOT blindly pick [0]
    (pkg / "beta.py").write_text(
        "from .alpha import helper as alpha_helper\n"
        "import pkg.gamma as gm\n\n"
        "def helper():\n"
        "    return 2\n\n"
        "def shared():\n"
        "    return 'beta'\n\n"
        "async def entry():\n"
        "    a = helper()\n"
        "    b = alpha_helper()\n"
        "    c = gm.transform()\n"
        "    d = unique_global_sink()\n"
        "    e = ambiguous_fn()\n"
        "    return (a, b, c, d, e)\n",
        encoding="utf-8",
    )

    # Module gamma with transform()
    (pkg / "gamma.py").write_text(
        "def transform():\n"
        "    return 3\n",
        encoding="utf-8",
    )

    # Two separate modules defining ambiguous_fn() so global fallback must refuse to guess
    (pkg / "mod_x.py").write_text(
        "def ambiguous_fn():\n"
        "    return 'x'\n",
        encoding="utf-8",
    )
    (pkg / "mod_y.py").write_text(
        "def ambiguous_fn():\n"
        "    return 'y'\n",
        encoding="utf-8",
    )

    out_dir = str(tmp_path / "out")
    stats = parse_repo(str(repo), out_dir, inject_logic_bomb=False, seed=42)
    assert stats["files"] == 6
    validate_graph_dir(out_dir)

    edges = _load_edges_by_name(out_dir)

    # Tier 1: same-file helper takes precedence over alpha.py:helper
    assert ("pkg/beta.py:entry", "pkg/beta.py:helper") in edges

    # Tier 2: relative import alias resolves to alpha.py:helper
    assert ("pkg/beta.py:entry", "pkg/alpha.py:helper") in edges

    # Tier 2: module alias import resolves to gamma.py:transform
    assert ("pkg/beta.py:entry", "pkg/gamma.py:transform") in edges

    # Tier 3: unique global name resolves cleanly
    assert ("pkg/beta.py:entry", "pkg/alpha.py:unique_global_sink") in edges

    # Ambiguous global name MUST NOT blindly pick first match
    assert ("pkg/beta.py:entry", "pkg/mod_x.py:ambiguous_fn") not in edges
    assert ("pkg/beta.py:entry", "pkg/mod_y.py:ambiguous_fn") not in edges
