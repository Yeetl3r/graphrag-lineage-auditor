"""Pure-Python local graph traversal engine loaded from the 6 canonical graph CSV files.

Provides cycle-safe BFS/DFS multi-hop lineage tracing, shortest-path and all-paths search,
and query-driven lineage extraction used both as the offline GraphRAG engine and as the
fallback backend in app.py when TigerGraph is not configured.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from src.schema import (
    EDGE_TYPE_CALLS,
    EDGE_TYPE_INJECTS_CONTEXT,
    validate_graph_dir,
)

# Increase CSV field size limit safely to handle large source files in Nodes_Files.csv.
_MAX_CSV_FIELD_SIZE = min(sys.maxsize, 100 * 1024 * 1024)
try:
    csv.field_size_limit(_MAX_CSV_FIELD_SIZE)
except OverflowError:
    csv.field_size_limit(10 * 1024 * 1024)

_STOPWORDS = frozenset(
    {
        "the",
        "of",
        "to",
        "in",
        "for",
        "and",
        "or",
        "from",
        "with",
        "a",
        "an",
        "is",
        "are",
        "on",
        "at",
        "by",
        "into",
        "that",
        "this",
        "trace",
        "exact",
        "file",
        "lineage",
        "path",
        "call",
        "calls",
        "chain",
        "vulnerability",
        "prompt",
        "injection",
        "sink",
        "function",
        "functions",
        "multi",
        "hop",
        "cross",
        "code",
        "find",
        "show",
        "all",
        "leading",
        "between",
        "through",
        "taint",
        "logic",
        "bomb",
    }
)


def _tokenize(text: str) -> set[str]:
    """Split text into lowercase alphanumeric tokens, splitting snake_case and kebab-case."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return {tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS}


@dataclass
class LineageTraceResult:
    """Structured result of a multi-hop lineage traversal."""

    query: str
    paths: list[list[str]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    context_text: str = ""
    backend: str = "local_graph_engine"

    @property
    def retrieved_node_ids(self) -> list[str]:
        """Ordered unique list of all node IDs across traced paths."""
        seen: set[str] = set()
        ordered: list[str] = []
        for path in self.paths:
            for node_id in path:
                if node_id not in seen:
                    seen.add(node_id)
                    ordered.append(node_id)
        return ordered

    def to_graph_edges(self) -> list[dict[str, str]]:
        """Return display-friendly edge dicts for visualization (e.g. streamlit_agraph)."""
        display_edges: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for edge in self.edges:
            key = (edge["source_label"], edge["target_label"], edge["type"])
            if key not in seen:
                seen.add(key)
                display_edges.append(
                    {
                        "source": edge["source_label"],
                        "target": edge["target_label"],
                        "source_id": edge["source"],
                        "target_id": edge["target"],
                        "type": edge["type"],
                    }
                )
        return display_edges


class CodeLineageGraph:
    """In-memory directed code lineage graph built from the 6 canonical CSV files."""

    def __init__(self) -> None:
        self.files: dict[str, dict[str, str]] = {}
        self.functions: dict[str, dict[str, str]] = {}
        self.prompts: dict[str, dict[str, str]] = {}

        self.func_name_to_ids: dict[str, list[str]] = defaultdict(list)
        self.file_path_to_id: dict[str, str] = {}

        self.calls_out: dict[str, list[str]] = defaultdict(list)
        self.calls_in: dict[str, list[str]] = defaultdict(list)
        self.injects_out: dict[str, list[str]] = defaultdict(list)
        self.injected_by: dict[str, list[str]] = defaultdict(list)
        self.resides_in: dict[str, list[str]] = defaultdict(list)
        self.file_contains: dict[str, list[str]] = defaultdict(list)

    @classmethod
    def from_csv_dir(cls, data_dir: str) -> "CodeLineageGraph":
        """Validate canonical headers and load all 6 graph CSVs from data_dir."""
        validate_graph_dir(data_dir)
        graph = cls()

        # 1. Load nodes
        with open(os.path.join(data_dir, "Nodes_Files.csv"), "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                file_id = row["id"]
                path = row["path"]
                graph.files[file_id] = {
                    "id": file_id,
                    "path": path,
                    "content": row.get("content", ""),
                }
                graph.file_path_to_id[path] = file_id

        with open(
            os.path.join(data_dir, "Nodes_Functions.csv"), "r", encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                func_id = row["id"]
                name = row["name"]
                if func_id not in graph.functions:
                    graph.func_name_to_ids[name].append(func_id)
                graph.functions[func_id] = {
                    "id": func_id,
                    "name": name,
                    "code": row.get("code", ""),
                }

        with open(
            os.path.join(data_dir, "Nodes_Prompts.csv"), "r", encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                prompt_id = row["id"]
                graph.prompts[prompt_id] = {
                    "id": prompt_id,
                    "content": row.get("content", ""),
                }

        # 2. Load edges (deduplicated into deterministic sorted adjacency lists)
        calls_out_sets: dict[str, set[str]] = defaultdict(set)
        calls_in_sets: dict[str, set[str]] = defaultdict(set)
        with open(os.path.join(data_dir, "Edges_Calls.csv"), "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src, tgt = row["source"], row["target"]
                if src and tgt and src != tgt:
                    calls_out_sets[src].add(tgt)
                    calls_in_sets[tgt].add(src)

        injects_out_sets: dict[str, set[str]] = defaultdict(set)
        injected_by_sets: dict[str, set[str]] = defaultdict(set)
        with open(
            os.path.join(data_dir, "Edges_InjectsContext.csv"), "r", encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                src, tgt = row["source"], row["target"]
                if src and tgt:
                    injects_out_sets[src].add(tgt)
                    injected_by_sets[tgt].add(src)

        resides_in_sets: dict[str, set[str]] = defaultdict(set)
        file_contains_sets: dict[str, set[str]] = defaultdict(set)
        with open(
            os.path.join(data_dir, "Edges_ResidesIn.csv"), "r", encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                src, tgt = row["source"], row["target"]
                if src and tgt:
                    resides_in_sets[src].add(tgt)
                    file_contains_sets[tgt].add(src)

        for k, v in calls_out_sets.items():
            graph.calls_out[k] = sorted(v)
        for k, v in calls_in_sets.items():
            graph.calls_in[k] = sorted(v)
        for k, v in injects_out_sets.items():
            graph.injects_out[k] = sorted(v)
        for k, v in injected_by_sets.items():
            graph.injected_by[k] = sorted(v)
        for k, v in resides_in_sets.items():
            graph.resides_in[k] = sorted(v)
        for k, v in file_contains_sets.items():
            graph.file_contains[k] = sorted(v)

        return graph

    def node_kind(self, node_id: str) -> str:
        """Return node type ('Function', 'Prompt', 'File', or 'Unknown')."""
        if node_id in self.functions:
            return "Function"
        if node_id in self.prompts:
            return "Prompt"
        if node_id in self.files:
            return "File"
        return "Unknown"

    def node_label(self, node_id: str) -> str:
        """Return a concise human-readable label for a node ID."""
        if node_id in self.functions:
            return self.functions[node_id]["name"]
        if node_id in self.prompts:
            content = self.prompts[node_id]["content"].strip().splitlines()[0] if self.prompts[node_id]["content"].strip() else node_id
            return content[:80]
        if node_id in self.files:
            return self.files[node_id]["path"]
        return node_id

    def get_file_paths(self, node_id: str) -> list[str]:
        """Return all residing file paths for a Function or Prompt node."""
        paths = []
        for file_id in self.resides_in.get(node_id, []):
            if file_id in self.files:
                paths.append(self.files[file_id]["path"])
        return paths

    def _outgoing_lineage_neighbors(self, node_id: str) -> list[tuple[str, str]]:
        """Return outgoing (neighbor_id, edge_type) along CALLS and INJECTS_CONTEXT."""
        neighbors: list[tuple[str, str]] = []
        for callee in self.calls_out.get(node_id, []):
            neighbors.append((callee, EDGE_TYPE_CALLS))
        for prompt_id in self.injects_out.get(node_id, []):
            neighbors.append((prompt_id, EDGE_TYPE_INJECTS_CONTEXT))
        return neighbors

    def shortest_path(
        self,
        start_id: str,
        target_id: str,
        max_hops: int = 8,
    ) -> list[str] | None:
        """Find shortest directed lineage path from start_id to target_id via BFS."""
        if start_id == target_id:
            return [start_id]

        queue: deque[list[str]] = deque([[start_id]])
        visited: set[str] = {start_id}

        while queue:
            path = queue.popleft()
            if len(path) - 1 >= max_hops:
                continue
            current = path[-1]
            for neighbor, _ in self._outgoing_lineage_neighbors(current):
                if neighbor == target_id:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return None

    def all_paths(
        self,
        start_id: str,
        target_id: str,
        max_hops: int = 8,
        max_paths: int = 50,
    ) -> list[list[str]]:
        """Find all simple directed lineage paths from start_id to target_id via cycle-safe DFS."""
        results: list[list[str]] = []

        def dfs(current: str, path: list[str], visited: set[str]) -> None:
            if len(results) >= max_paths:
                return
            if current == target_id:
                results.append(list(path))
                return
            if len(path) - 1 >= max_hops:
                return
            for neighbor, _ in self._outgoing_lineage_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    path.append(neighbor)
                    dfs(neighbor, path, visited)
                    path.pop()
                    visited.remove(neighbor)

        dfs(start_id, [start_id], {start_id})
        results.sort(key=len)
        return results

    def _resolve_function_ids(self, func_id_or_name: str) -> list[str]:
        """Resolve a function ID or function name to candidate function IDs."""
        if func_id_or_name in self.functions:
            return [func_id_or_name]
        return list(self.func_name_to_ids.get(func_id_or_name, []))

    def trace_from_entry(
        self,
        entry: str,
        max_hops: int = 6,
        max_paths: int = 50,
    ) -> list[list[str]]:
        """Trace forward multi-hop paths from an entry function (ID or name) to any prompt sink."""
        start_ids = self._resolve_function_ids(entry)
        if not start_ids:
            return []

        paths: list[list[str]] = []

        for start_id in start_ids:
            # BFS-ordered depth exploration so shorter direct chains are collected first.
            queue: deque[list[str]] = deque([[start_id]])
            while queue and len(paths) < max_paths:
                path = queue.popleft()
                current = path[-1]

                # Any directly injected prompt completes a lineage path.
                for prompt_id in self.injects_out.get(current, []):
                    if prompt_id not in path:
                        paths.append(path + [prompt_id])
                        if len(paths) >= max_paths:
                            break

                if len(path) - 1 >= max_hops or len(paths) >= max_paths:
                    continue

                for callee in self.calls_out.get(current, []):
                    if callee not in path:
                        queue.append(path + [callee])

        paths.sort(key=lambda p: (len(p), p))
        return paths[:max_paths]

    def trace_to_prompt(
        self,
        prompt_id_or_substr: str,
        max_hops: int = 6,
        max_paths: int = 50,
        fanin_limit: int | None = 25,
    ) -> list[list[str]]:
        """Trace backward from matching prompt(s) through INJECTED_BY and CALLED_BY edges.

        Returns forward-ordered paths [entry_func, ..., sink_func, prompt_id].
        If fanin_limit is set, stops expanding upstream callers once a high-fan-in hub
        function (such as a widely called public API method) is reached, keeping that hub
        as the entry boundary of the traced chain.
        """
        target_prompts: list[str] = []
        if prompt_id_or_substr in self.prompts:
            target_prompts = [prompt_id_or_substr]
        else:
            needle = prompt_id_or_substr.lower()
            for pid, pdata in self.prompts.items():
                if pid in self.injected_by and (
                    needle in pdata["content"].lower() or needle in pid.lower()
                ):
                    target_prompts.append(pid)

        if not target_prompts:
            return []

        raw_paths: list[list[str]] = []

        for pid in target_prompts:
            for sink_func in self.injected_by.get(pid, []):
                # Reverse paths stored as [prompt_id, sink_func, ..., entry_func]
                stack: list[list[str]] = [[pid, sink_func]]
                while stack and len(raw_paths) < max_paths:
                    rev_path = stack.pop()
                    current = rev_path[-1]
                    hops_used = len(rev_path) - 1
                    callers = [c for c in self.calls_in.get(current, []) if c not in rev_path]

                    # Stop expanding if no callers, max_hops reached, or high fan-in hub reached.
                    if (
                        not callers
                        or hops_used >= max_hops
                        or (fanin_limit is not None and len(callers) > fanin_limit)
                    ):
                        raw_paths.append(list(reversed(rev_path)))
                        continue

                    for caller in callers:
                        stack.append(rev_path + [caller])

        # Deduplicate while preserving deterministic ordering (longest complete chains first).
        unique_paths: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for path in sorted(raw_paths, key=lambda p: (-len(p), p)):
            t = tuple(path)
            if t not in seen:
                seen.add(t)
                unique_paths.append(path)

        return unique_paths[:max_paths]

    def _extract_query_targets(self, query: str) -> tuple[list[str], list[str]]:
        """Extract candidate entry function IDs and target prompt IDs referenced by query."""
        query_lower = query.lower()
        query_tokens = _tokenize(query)

        # 1. Exact ID mentions in query
        matched_funcs: list[str] = []
        matched_prompts: list[str] = []

        for fid in re.findall(r"\bFUNC_[A-Za-z0-9_]+\b", query):
            if fid in self.functions and fid not in matched_funcs:
                matched_funcs.append(fid)

        for pid in re.findall(r"\bPRMPT_[A-Za-z0-9_]+\b", query):
            if pid in self.prompts and pid not in matched_prompts:
                matched_prompts.append(pid)

        # 2. Exact function name matches (as whole identifier tokens in query)
        query_identifiers = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", query))
        for ident in sorted(query_identifiers):
            if ident in self.func_name_to_ids:
                for fid in self.func_name_to_ids[ident]:
                    if fid not in matched_funcs:
                        matched_funcs.append(fid)

        # 3. Exact or strong lexical matches against active injected prompts
        active_prompt_ids = sorted(self.injected_by.keys())
        scored_prompts: list[tuple[float, str]] = []
        for pid in active_prompt_ids:
            content = self.prompts.get(pid, {}).get("content", "")
            content_lower = content.lower()

            # Check for exact prompt tag / identifier mention (e.g., SYS_PROMPT_SNR_GATE)
            prompt_tags = re.findall(r"\b[A-Z][A-Z0-9_]{4,}\b", content)
            if any(tag.lower() in query_lower for tag in prompt_tags):
                scored_prompts.append((10.0, pid))
                continue

            prompt_tokens = _tokenize(content)
            if not prompt_tokens or not query_tokens:
                continue

            # Exact token overlap + prefix overlap (e.g., "gated" vs "gate")
            overlap = 0.0
            for qtok in query_tokens:
                if qtok in prompt_tokens:
                    overlap += 1.0
                elif any(
                    (ptok.startswith(qtok) or qtok.startswith(ptok))
                    and min(len(ptok), len(qtok)) >= 3
                    for ptok in prompt_tokens
                ):
                    overlap += 0.5

            if overlap > 0:
                score = overlap / max(1, len(prompt_tokens) ** 0.5)
                scored_prompts.append((score, pid))

        if scored_prompts and not matched_prompts:
            scored_prompts.sort(key=lambda item: (-item[0], item[1]))
            top_score = scored_prompts[0][0]
            # Keep prompts tied or within 90% of the top match score.
            for score, pid in scored_prompts:
                if score >= top_score * 0.9 and pid not in matched_prompts:
                    matched_prompts.append(pid)

        return matched_funcs, matched_prompts

    def _build_trace_result(self, query: str, paths: list[list[str]]) -> LineageTraceResult:
        """Assemble structured nodes, edges, and LLM-ready graph context from traced paths."""
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        for path in paths:
            for node_id in path:
                if node_id not in nodes:
                    kind = self.node_kind(node_id)
                    label = self.node_label(node_id)
                    file_paths = self.get_file_paths(node_id)
                    snippet = ""
                    if kind == "Function":
                        snippet = self.functions[node_id]["code"]
                    elif kind == "Prompt":
                        snippet = self.prompts[node_id]["content"]
                    elif kind == "File":
                        snippet = self.files[node_id]["path"]

                    nodes[node_id] = {
                        "id": node_id,
                        "kind": kind,
                        "label": label,
                        "files": file_paths,
                        "snippet": snippet,
                    }

            for idx in range(len(path) - 1):
                src, tgt = path[idx], path[idx + 1]
                edge_type = (
                    EDGE_TYPE_INJECTS_CONTEXT
                    if tgt in self.injects_out.get(src, [])
                    else EDGE_TYPE_CALLS
                )
                key = (src, tgt, edge_type)
                if key not in seen_edges:
                    seen_edges.add(key)
                    edges.append(
                        {
                            "source": src,
                            "target": tgt,
                            "source_label": nodes[src]["label"],
                            "target_label": nodes[tgt]["label"],
                            "type": edge_type,
                        }
                    )

        # Format deterministic graph context text from real traversed nodes and edges.
        lines: list[str] = []
        if not paths:
            lines.append("No lineage paths found in the graph for this query.")
        else:
            for idx, path in enumerate(paths, start=1):
                hop_count = max(0, len(path) - 1)
                lines.append(f"Lineage Path {idx} ({hop_count} hops):")
                for step_idx, node_id in enumerate(path):
                    info = nodes[node_id]
                    file_suffix = f" [file: {', '.join(info['files'])}]" if info["files"] else ""
                    prefix = "  " if step_idx == 0 else "  -> "
                    lines.append(f"{prefix}Node({info['kind']}): {info['label']} (id={node_id}){file_suffix}")

                # Include concise code/prompt details for traversed nodes.
                lines.append("Node Details:")
                for node_id in path:
                    info = nodes[node_id]
                    snippet_clean = info["snippet"].strip()
                    if len(snippet_clean) > 300:
                        snippet_clean = snippet_clean[:300] + "..."
                    lines.append(f"- {info['label']} ({node_id}): {snippet_clean}")

        return LineageTraceResult(
            query=query,
            paths=paths,
            edges=edges,
            nodes=nodes,
            context_text="\n".join(lines),
            backend="local_graph_engine",
        )

    def trace_lineage(
        self,
        query: str,
        start_func: str | None = None,
        target_prompt: str | None = None,
        max_hops: int = 6,
        max_paths: int = 20,
        fanin_limit: int | None = 25,
    ) -> LineageTraceResult:
        """Run query-driven multi-hop lineage traversal over the local graph."""
        matched_funcs: list[str] = []
        matched_prompts: list[str] = []

        if start_func:
            matched_funcs = self._resolve_function_ids(start_func)
        if target_prompt:
            if target_prompt in self.prompts:
                matched_prompts = [target_prompt]
            else:
                needle = target_prompt.lower()
                matched_prompts = [
                    pid
                    for pid in sorted(self.injected_by.keys())
                    if needle in self.prompts[pid]["content"].lower() or needle in pid.lower()
                ]

        if not start_func and not target_prompt:
            matched_funcs, matched_prompts = self._extract_query_targets(query)

        paths: list[list[str]] = []

        # Case A: Both entry function(s) and target prompt(s) identified -> direct path search.
        if matched_funcs and matched_prompts:
            for fid in matched_funcs:
                for pid in matched_prompts:
                    paths.extend(
                        self.all_paths(fid, pid, max_hops=max_hops, max_paths=max_paths)
                    )

        # Case B: Entry function(s) identified (or Case A yielded no direct path) -> forward trace.
        if not paths and matched_funcs:
            for fid in matched_funcs:
                paths.extend(
                    self.trace_from_entry(fid, max_hops=max_hops, max_paths=max_paths)
                )

        # Case C: Target prompt(s) identified -> backward trace to upstream entry functions.
        if not paths and matched_prompts:
            for pid in matched_prompts:
                paths.extend(
                    self.trace_to_prompt(
                        pid,
                        max_hops=max_hops,
                        max_paths=max_paths,
                        fanin_limit=fanin_limit,
                    )
                )

        # Deduplicate while preserving order
        unique_paths: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for path in paths:
            key = tuple(path)
            if key not in seen:
                seen.add(key)
                unique_paths.append(path)
            if len(unique_paths) >= max_paths:
                break

        return self._build_trace_result(query=query, paths=unique_paths)
