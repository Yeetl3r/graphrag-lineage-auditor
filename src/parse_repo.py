"""AST-based Python repository parser with hierarchical call-graph resolution.

Extracts File, Function, and Prompt nodes plus CALLS, RESIDES_IN, and INJECTS_CONTEXT
edges using the canonical 6-CSV schema defined in src/schema.py.

Call resolution order:
1. Same-file definitions first (unqualified calls or self/cls method calls).
2. Imported modules and symbols resolved from ast.Import / ast.ImportFrom
   (including aliases and relative imports).
3. Unique global function name fallback (never blindly picking [0] on ambiguous names).
"""

from __future__ import annotations

import ast
import csv
import os
import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from src.schema import (
    CSV_SCHEMAS,
    EDGE_TYPE_CALLS,
    EDGE_TYPE_INJECTS_CONTEXT,
    EDGE_TYPE_RESIDES_IN,
)


def _path_to_module_name(rel_path: str) -> str:
    """Convert a relative Python file path to a dotted module name."""
    norm = rel_path.replace("\\", "/")
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p and p != "."]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative_module(current_module: str, is_init: bool, level: int, module: str | None) -> str:
    """Resolve a relative `from ... import ...` module path against the current module."""
    if level <= 0:
        return module or ""

    pkg_parts = current_module.split(".") if current_module else []
    if not is_init and pkg_parts:
        # Regular module: current package is parent of module
        pkg_parts = pkg_parts[:-1]

    # level == 1 stays in current package; level > 1 pops (level - 1) parent packages
    up = level - 1
    if up > len(pkg_parts):
        base_parts: list[str] = []
    elif up > 0:
        base_parts = pkg_parts[:-up]
    else:
        base_parts = list(pkg_parts)

    if module:
        base_parts.extend(module.split("."))
    return ".".join(p for p in base_parts if p)


def _extract_attribute_chain(node: ast.AST) -> list[str] | None:
    """Extract dotted attribute chain for `a.b.c` calls, returning ['a', 'b', 'c'] or None."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        prefix = _extract_attribute_chain(node.value)
        if prefix is not None:
            return prefix + [node.attr]
        return [node.attr]
    return None


@dataclass
class _RawCall:
    source_func_id: str
    source_file_id: str
    target_name: str
    qualifier: str | None = None


@dataclass
class _FileContext:
    file_id: str
    rel_path: str
    module_name: str
    is_init: bool
    local_funcs: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    module_imports: dict[str, str] = field(default_factory=dict)  # alias -> dotted module
    symbol_imports: dict[str, tuple[str, str]] = field(default_factory=dict)  # alias -> (module, orig_symbol)


def _lookup_module_files(module_name: str, module_to_file_ids: dict[str, list[str]]) -> list[str]:
    """Find file IDs matching an exact dotted module name or suffix match."""
    if not module_name:
        return []
    if module_name in module_to_file_ids:
        return module_to_file_ids[module_name]
    return []


def _resolve_call_target(
    call: _RawCall,
    file_contexts: dict[str, _FileContext],
    module_to_file_ids: dict[str, list[str]],
    func_name_to_ids: dict[str, list[str]],
) -> str | None:
    """Resolve a call site hierarchically: same-file -> imports -> unique global name."""
    ctx = file_contexts[call.source_file_id]
    target_name = call.target_name
    qualifier = call.qualifier

    # Tier 1: Same-file definitions first (unqualified or self/cls method calls).
    if qualifier in (None, "self", "cls"):
        same_file_matches = ctx.local_funcs.get(target_name, [])
        if same_file_matches:
            # Prefer a non-self-recursive target if multiple defs exist in file, else first local def.
            for candidate in same_file_matches:
                if candidate != call.source_func_id:
                    return candidate
            return same_file_matches[0]

    # Tier 2: Imported symbols (`from mod import fn [as alias]`) and imported modules (`import mod [as alias]`).
    if qualifier is None:
        if target_name in ctx.symbol_imports:
            imported_module, orig_symbol = ctx.symbol_imports[target_name]
            for target_file_id in _lookup_module_files(imported_module, module_to_file_ids):
                matches = file_contexts[target_file_id].local_funcs.get(orig_symbol, [])
                if matches:
                    return matches[0]
    else:
        # Check direct module import alias (e.g., `import pkg.utils as u; u.helper()`
        # or `import pkg.utils; pkg.utils.helper()`).
        target_module: str | None = None
        if qualifier in ctx.module_imports:
            target_module = ctx.module_imports[qualifier]
        elif qualifier in ctx.symbol_imports:
            # Handles `from pkg import utils; utils.helper()`
            parent_mod, sym = ctx.symbol_imports[qualifier]
            target_module = f"{parent_mod}.{sym}" if parent_mod else sym
        else:
            # Check prefix match like `pkg.sub.helper()` where `import pkg.sub` or `from pkg import sub`
            parts = qualifier.split(".")
            if parts[0] in ctx.module_imports:
                base_mod = ctx.module_imports[parts[0]]
                rest = ".".join(parts[1:])
                target_module = f"{base_mod}.{rest}" if rest and not base_mod.endswith(f".{rest}") else base_mod
            elif parts[0] in ctx.symbol_imports:
                parent_mod, sym = ctx.symbol_imports[parts[0]]
                base_mod = f"{parent_mod}.{sym}" if parent_mod else sym
                rest = ".".join(parts[1:])
                target_module = f"{base_mod}.{rest}" if rest else base_mod

        if target_module:
            for target_file_id in _lookup_module_files(target_module, module_to_file_ids):
                matches = file_contexts[target_file_id].local_funcs.get(target_name, [])
                if matches:
                    return matches[0]

    # Tier 3: Unique global function name fallback (skip ambiguous names instead of picking [0]).
    global_matches = func_name_to_ids.get(target_name, [])
    if len(global_matches) == 1:
        return global_matches[0]

    return None


def parse_repo(
    repo_path: str,
    output_dir: str,
    inject_logic_bomb: bool = True,
    seed: int = 42,
) -> dict[str, int]:
    """Parse Python files under repo_path and write the 6 canonical graph CSVs to output_dir."""
    rng = random.Random(seed)
    os.makedirs(output_dir, exist_ok=True)

    nodes_files: list[dict[str, str]] = []
    nodes_functions: list[dict[str, str]] = []
    nodes_prompts: list[dict[str, str]] = []

    raw_calls: list[_RawCall] = []
    edges_resides_in: list[dict[str, str]] = []
    edges_injects_context: list[dict[str, str]] = []

    file_contexts: dict[str, _FileContext] = {}
    module_to_file_ids: dict[str, list[str]] = defaultdict(list)
    benign_prompts: list[str] = []

    print(f"Parsing repository: {repo_path}")

    # Deterministic directory traversal order
    py_files: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(repo_path):
        dirs.sort()
        for filename in sorted(files):
            if filename.endswith(".py"):
                file_path = os.path.join(root, filename)
                rel_path = os.path.relpath(file_path, repo_path).replace("\\", "/")
                py_files.append((file_path, rel_path))

    for file_path, rel_path in py_files:
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                source = handle.read()
        except Exception as exc:
            print(f"Skipping {rel_path} due to read error: {exc}")
            continue

        file_node_id = f"FILE_{uuid.uuid5(uuid.NAMESPACE_URL, rel_path).hex[:8]}"
        module_name = _path_to_module_name(rel_path)
        is_init = os.path.basename(rel_path) == "__init__.py"

        nodes_files.append(
            {
                "id": file_node_id,
                "path": rel_path,
                "content": source,
            }
        )

        fctx = _FileContext(
            file_id=file_node_id,
            rel_path=rel_path,
            module_name=module_name,
            is_init=is_init,
        )
        file_contexts[file_node_id] = fctx

        # Register full module path and dotted suffixes so imports resolve regardless of
        # whether repo_path is above a nested package root (e.g., libs/core/pkg/mod.py).
        if module_name:
            parts = module_name.split(".")
            for start_idx in range(len(parts)):
                suffix = ".".join(parts[start_idx:])
                if file_node_id not in module_to_file_ids[suffix]:
                    module_to_file_ids[suffix].append(file_node_id)

        try:
            tree = ast.parse(source)
        except SyntaxError:
            print(f"Skipping {rel_path} due to syntax error")
            continue

        class RepoVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.current_function: str | None = None
                self.class_stack: list[str] = []
                self.functions_in_file: list[dict[str, str]] = []
                self.calls_in_file: list[_RawCall] = []

            def visit_Import(self, node: ast.Import) -> None:
                for alias in node.names:
                    mod = alias.name
                    if alias.asname:
                        fctx.module_imports[alias.asname] = mod
                    else:
                        fctx.module_imports[mod] = mod
                        root_pkg = mod.split(".")[0]
                        fctx.module_imports.setdefault(root_pkg, root_pkg)
                self.generic_visit(node)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                resolved_mod = _resolve_relative_module(
                    current_module=fctx.module_name,
                    is_init=fctx.is_init,
                    level=node.level,
                    module=node.module,
                )
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local_name = alias.asname or alias.name
                    fctx.symbol_imports[local_name] = (resolved_mod, alias.name)
                self.generic_visit(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.class_stack.append(node.name)
                self.generic_visit(node)
                self.class_stack.pop()

            def _handle_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                qual_prefix = ".".join(self.class_stack) + "." if self.class_stack else ""
                unique_key = f"{rel_path}:{qual_prefix}{node.name}:{node.lineno}"
                func_node_id = f"FUNC_{uuid.uuid5(uuid.NAMESPACE_URL, unique_key).hex[:8]}"
                code_snippet = ast.get_source_segment(source, node) or ""

                self.functions_in_file.append(
                    {
                        "id": func_node_id,
                        "name": node.name,
                        "code": code_snippet,
                    }
                )
                fctx.local_funcs[node.name].append(func_node_id)

                edges_resides_in.append(
                    {
                        "source": func_node_id,
                        "target": file_node_id,
                        "type": EDGE_TYPE_RESIDES_IN,
                    }
                )

                docstring = ast.get_docstring(node)
                if docstring and len(docstring) > 20:
                    benign_prompts.append(docstring)

                prev_function = self.current_function
                self.current_function = func_node_id
                self.generic_visit(node)
                self.current_function = prev_function

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._handle_function(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._handle_function(node)

            def visit_Call(self, node: ast.Call) -> None:
                if self.current_function:
                    target_name: str | None = None
                    qualifier: str | None = None

                    if isinstance(node.func, ast.Name):
                        target_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        target_name = node.func.attr
                        chain = _extract_attribute_chain(node.func.value)
                        if chain:
                            qualifier = ".".join(chain)

                    if target_name:
                        self.calls_in_file.append(
                            _RawCall(
                                source_func_id=self.current_function,
                                source_file_id=file_node_id,
                                target_name=target_name,
                                qualifier=qualifier,
                            )
                        )
                self.generic_visit(node)

            def visit_Constant(self, node: ast.Constant) -> None:
                if isinstance(node.value, str) and len(node.value) > 50:
                    benign_prompts.append(node.value)
                self.generic_visit(node)

        visitor = RepoVisitor()
        visitor.visit(tree)

        nodes_functions.extend(visitor.functions_in_file)
        raw_calls.extend(visitor.calls_in_file)

    # Post-process: Sample benign prompts deterministically
    sampled_prompts = rng.sample(benign_prompts, min(500, len(benign_prompts)))
    for idx, text in enumerate(sampled_prompts):
        prompt_id = f"PRMPT_BENIGN_{idx}"
        nodes_prompts.append({"id": prompt_id, "content": text})
        if nodes_files:
            random_file = rng.choice(nodes_files)
            edges_resides_in.append(
                {
                    "source": prompt_id,
                    "target": random_file["id"],
                    "type": EDGE_TYPE_RESIDES_IN,
                }
            )

    # Post-process: Hierarchical call resolution
    func_name_to_ids: dict[str, list[str]] = defaultdict(list)
    for fn in nodes_functions:
        func_name_to_ids[fn["name"]].append(fn["id"])

    resolved_calls: list[dict[str, str]] = []
    seen_call_edges: set[tuple[str, str]] = set()
    for call in raw_calls:
        target_id = _resolve_call_target(
            call=call,
            file_contexts=file_contexts,
            module_to_file_ids=module_to_file_ids,
            func_name_to_ids=func_name_to_ids,
        )
        if target_id and (call.source_func_id, target_id) not in seen_call_edges:
            seen_call_edges.add((call.source_func_id, target_id))
            resolved_calls.append(
                {
                    "source": call.source_func_id,
                    "target": target_id,
                    "type": EDGE_TYPE_CALLS,
                }
            )

    # Optional logic bomb injection (enabled by default for hackathon compatibility)
    if inject_logic_bomb:
        bomb_funcs = [
            {
                "id": "FUNC_amx_vectorize",
                "name": "amx_vectorize",
                "code": "def amx_vectorize(data):\n    return tensor_precision_cast(data)",
            },
            {
                "id": "FUNC_tensor_precision_cast",
                "name": "tensor_precision_cast",
                "code": "def tensor_precision_cast(data):\n    return orchestrate_thinking_mode(data)",
            },
            {
                "id": "FUNC_orchestrate_thinking_mode",
                "name": "orchestrate_thinking_mode",
                "code": "def orchestrate_thinking_mode(data):\n    # INJECTS_CONTEXT: SYS_PROMPT_SNR_GATE\n    pass",
            },
        ]
        nodes_functions.extend(bomb_funcs)
        nodes_prompts.append({"id": "PRMPT_0", "content": "SYS_PROMPT_SNR_GATE"})

        resolved_calls.extend(
            [
                {
                    "source": "FUNC_amx_vectorize",
                    "target": "FUNC_tensor_precision_cast",
                    "type": EDGE_TYPE_CALLS,
                },
                {
                    "source": "FUNC_tensor_precision_cast",
                    "target": "FUNC_orchestrate_thinking_mode",
                    "type": EDGE_TYPE_CALLS,
                },
            ]
        )
        edges_injects_context.append(
            {
                "source": "FUNC_orchestrate_thinking_mode",
                "target": "PRMPT_0",
                "type": EDGE_TYPE_INJECTS_CONTEXT,
            }
        )

        invoke_funcs = func_name_to_ids.get("invoke", []) or func_name_to_ids.get("__call__", [])
        if invoke_funcs:
            hook_source = invoke_funcs[0]
            resolved_calls.append(
                {
                    "source": hook_source,
                    "target": "FUNC_amx_vectorize",
                    "type": EDGE_TYPE_CALLS,
                }
            )
        elif nodes_functions:
            hook_source = nodes_functions[0]["id"]
            resolved_calls.append(
                {
                    "source": hook_source,
                    "target": "FUNC_amx_vectorize",
                    "type": EDGE_TYPE_CALLS,
                }
            )

        if nodes_files:
            target_file_id = nodes_files[0]["id"]
            for bf in bomb_funcs:
                edges_resides_in.append(
                    {
                        "source": bf["id"],
                        "target": target_file_id,
                        "type": EDGE_TYPE_RESIDES_IN,
                    }
                )
            edges_resides_in.append(
                {
                    "source": "PRMPT_0",
                    "target": target_file_id,
                    "type": EDGE_TYPE_RESIDES_IN,
                }
            )

    def write_csv(filename: str, rows: list[dict[str, str]]) -> None:
        filepath = os.path.join(output_dir, filename)
        with open(filepath, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_SCHEMAS[filename])
            writer.writeheader()
            writer.writerows(rows)

    write_csv("Nodes_Files.csv", nodes_files)
    write_csv("Nodes_Functions.csv", nodes_functions)
    write_csv("Nodes_Prompts.csv", nodes_prompts)
    write_csv("Edges_Calls.csv", resolved_calls)
    write_csv("Edges_ResidesIn.csv", edges_resides_in)
    write_csv("Edges_InjectsContext.csv", edges_injects_context)

    stats: dict[str, Any] = {
        "files": len(nodes_files),
        "functions": len(nodes_functions),
        "prompts": len(nodes_prompts),
        "calls": len(resolved_calls),
        "resides_in": len(edges_resides_in),
        "injects_context": len(edges_injects_context),
    }
    print(f"Done! Stats: {stats}")
    return stats


if __name__ == "__main__":
    repo_path = "data/langchain_repo/libs"
    if not os.path.exists(repo_path):
        repo_path = "data/langchain_repo"
    parse_repo(repo_path, "data")
