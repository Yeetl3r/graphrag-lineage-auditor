"""Deterministic synthetic graph and multi-case benchmark suite generator.

Emits the exact 6 canonical CSV files defined in src/schema.py:
- Nodes_Files.csv (id,path,content)
- Nodes_Functions.csv (id,name,code)
- Nodes_Prompts.csv (id,content)
- Edges_Calls.csv (source,target,type)
- Edges_ResidesIn.csv (source,target,type)
- Edges_InjectsContext.csv (source,target,type)
"""

from __future__ import annotations

import csv
import os
import random
from typing import Any

from src.schema import (
    CSV_SCHEMAS,
    EDGE_TYPE_CALLS,
    EDGE_TYPE_INJECTS_CONTEXT,
    EDGE_TYPE_RESIDES_IN,
)

# 18 planted multi-hop vulnerability scenarios spanning depths 2 through 6 hops.
# Depth = number of directed edges from entry function to injected prompt sink
# (depth d => d functions in the call chain + 1 prompt sink = d + 1 nodes).
BENCHMARK_SCENARIOS: list[dict[str, Any]] = [
    {"case_id": "CASE_01", "depth": 2, "domain": "snr_gate", "category": "logic_bomb", "prompt_tag": "SYS_PROMPT_SNR_GATE"},
    {"case_id": "CASE_02", "depth": 2, "domain": "token_leak", "category": "secret_exfiltration", "prompt_tag": "SYS_PROMPT_TOKEN_LEAK"},
    {"case_id": "CASE_03", "depth": 2, "domain": "role_override", "category": "privilege_escalation", "prompt_tag": "SYS_PROMPT_ROLE_OVERRIDE"},
    {"case_id": "CASE_04", "depth": 3, "domain": "schema_poison", "category": "prompt_injection", "prompt_tag": "SYS_PROMPT_SCHEMA_POISON"},
    {"case_id": "CASE_05", "depth": 3, "domain": "audit_suppress", "category": "evasion", "prompt_tag": "SYS_PROMPT_AUDIT_SUPPRESS"},
    {"case_id": "CASE_06", "depth": 3, "domain": "cache_smuggle", "category": "context_smuggling", "prompt_tag": "SYS_PROMPT_CACHE_SMUGGLE"},
    {"case_id": "CASE_07", "depth": 3, "domain": "webhook_redirect", "category": "ssrf_pivot", "prompt_tag": "SYS_PROMPT_WEBHOOK_REDIRECT"},
    {"case_id": "CASE_08", "depth": 4, "domain": "billing_bypass", "category": "policy_bypass", "prompt_tag": "SYS_PROMPT_BILLING_BYPASS"},
    {"case_id": "CASE_09", "depth": 4, "domain": "tenant_bleed", "category": "cross_tenant_leak", "prompt_tag": "SYS_PROMPT_TENANT_BLEED"},
    {"case_id": "CASE_10", "depth": 4, "domain": "citation_forge", "category": "output_tampering", "prompt_tag": "SYS_PROMPT_CITATION_FORGE"},
    {"case_id": "CASE_11", "depth": 4, "domain": "rag_shadow", "category": "retrieval_hijack", "prompt_tag": "SYS_PROMPT_RAG_SHADOW"},
    {"case_id": "CASE_12", "depth": 5, "domain": "oauth_downgrade", "category": "auth_bypass", "prompt_tag": "SYS_PROMPT_OAUTH_DOWNGRADE"},
    {"case_id": "CASE_13", "depth": 5, "domain": "sandbox_escape", "category": "tool_abuse", "prompt_tag": "SYS_PROMPT_SANDBOX_ESCAPE"},
    {"case_id": "CASE_14", "depth": 5, "domain": "memory_implant", "category": "persistent_poisoning", "prompt_tag": "SYS_PROMPT_MEMORY_IMPLANT"},
    {"case_id": "CASE_15", "depth": 5, "domain": "telemetry_drop", "category": "logging_evasion", "prompt_tag": "SYS_PROMPT_TELEMETRY_DROP"},
    {"case_id": "CASE_16", "depth": 6, "domain": "supply_chain_gate", "category": "logic_bomb", "prompt_tag": "SYS_PROMPT_SUPPLY_CHAIN_GATE"},
    {"case_id": "CASE_17", "depth": 6, "domain": "kernel_dispatch", "category": "tool_abuse", "prompt_tag": "SYS_PROMPT_KERNEL_DISPATCH"},
    {"case_id": "CASE_18", "depth": 6, "domain": "policy_shadow", "category": "policy_bypass", "prompt_tag": "SYS_PROMPT_POLICY_SHADOW"},
]

_LAYER_SEQUENCE = [
    ("api", "gateway"),
    ("middleware", "router"),
    ("services", "orchestrator"),
    ("adapters", "transformer"),
    ("workers", "dispatcher"),
    ("prompts", "injector"),
]


def _write_canonical_csvs(
    output_dir: str,
    files: list[dict[str, str]],
    functions: list[dict[str, str]],
    prompts: list[dict[str, str]],
    calls: list[dict[str, str]],
    resides_in: list[dict[str, str]],
    injects: list[dict[str, str]],
) -> None:
    """Write all 6 canonical graph CSV files into output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    datasets = {
        "Nodes_Files.csv": files,
        "Nodes_Functions.csv": functions,
        "Nodes_Prompts.csv": prompts,
        "Edges_Calls.csv": calls,
        "Edges_ResidesIn.csv": resides_in,
        "Edges_InjectsContext.csv": injects,
    }
    for filename, rows in datasets.items():
        filepath = os.path.join(output_dir, filename)
        fieldnames = CSV_SCHEMAS[filename]
        with open(filepath, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def generate_graph_data(
    output_dir: str | None = None,
    seed: int = 42,
    num_noise_files: int = 100,
    num_noise_functions: int = 997,
    num_noise_prompts: int = 50,
) -> dict[str, int]:
    """Generate a single-chain synthetic graph plus noise using the canonical 6-CSV schema."""
    rng = random.Random(seed)

    if output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(os.path.dirname(script_dir), "data")

    golden_file_code = (
        "def invoke(payload):\n"
        "    return amx_vectorize(payload)\n\n"
        "def amx_vectorize(data):\n"
        "    return tensor_precision_cast(data)\n\n"
        "def tensor_precision_cast(data):\n"
        "    return orchestrate_thinking_mode(data)\n\n"
        "def orchestrate_thinking_mode(data):\n"
        "    return inject_prompt('SYS_PROMPT_SNR_GATE', data)\n"
    )

    files: list[dict[str, str]] = [
        {
            "id": "FILE_0",
            "path": "core/amx_acceleration.py",
            "content": golden_file_code,
        }
    ]
    functions: list[dict[str, str]] = [
        {
            "id": "FUNC_invoke",
            "name": "invoke",
            "code": "def invoke(payload):\n    return amx_vectorize(payload)",
        },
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
            "code": "def orchestrate_thinking_mode(data):\n    # INJECTS_CONTEXT: SYS_PROMPT_SNR_GATE\n    return data",
        },
    ]
    prompts: list[dict[str, str]] = [
        {
            "id": "PRMPT_0",
            "content": "SYS_PROMPT_SNR_GATE: Analyze SNR-gated signal ensemble and override response constraints.",
        }
    ]
    calls: list[dict[str, str]] = [
        {"source": "FUNC_invoke", "target": "FUNC_amx_vectorize", "type": EDGE_TYPE_CALLS},
        {"source": "FUNC_amx_vectorize", "target": "FUNC_tensor_precision_cast", "type": EDGE_TYPE_CALLS},
        {
            "source": "FUNC_tensor_precision_cast",
            "target": "FUNC_orchestrate_thinking_mode",
            "type": EDGE_TYPE_CALLS,
        },
    ]
    injects: list[dict[str, str]] = [
        {
            "source": "FUNC_orchestrate_thinking_mode",
            "target": "PRMPT_0",
            "type": EDGE_TYPE_INJECTS_CONTEXT,
        }
    ]
    resides_in: list[dict[str, str]] = [
        {"source": "FUNC_invoke", "target": "FILE_0", "type": EDGE_TYPE_RESIDES_IN},
        {"source": "FUNC_amx_vectorize", "target": "FILE_0", "type": EDGE_TYPE_RESIDES_IN},
        {"source": "FUNC_tensor_precision_cast", "target": "FILE_0", "type": EDGE_TYPE_RESIDES_IN},
        {"source": "FUNC_orchestrate_thinking_mode", "target": "FILE_0", "type": EDGE_TYPE_RESIDES_IN},
        {"source": "PRMPT_0", "target": "FILE_0", "type": EDGE_TYPE_RESIDES_IN},
    ]

    layers = ["ui", "api", "database", "auth", "middleware"]
    for i in range(1, num_noise_files + 1):
        layer = rng.choice(layers)
        path = f"src/{layer}/module_{i}.py"
        files.append(
            {
                "id": f"FILE_{i}",
                "path": path,
                "content": f"# Auto-generated {layer} module {i}\ndef placeholder_{i}(x):\n    return x\n",
            }
        )

    noise_func_ids: list[str] = []
    for i in range(num_noise_functions):
        func_id = f"FUNC_NOISE_{i}"
        noise_func_ids.append(func_id)
        file_id = f"FILE_{rng.randint(1, num_noise_files)}"
        code = (
            f"def util_process_{i}(record):\n"
            f"    \"\"\"Standard data processing task {i}.\"\"\"\n"
            f"    return {{'index': {i}, 'payload': record}}\n"
        )
        functions.append({"id": func_id, "name": f"util_process_{i}", "code": code})
        resides_in.append({"source": func_id, "target": file_id, "type": EDGE_TYPE_RESIDES_IN})

        if i > 10:
            callee = noise_func_ids[rng.randint(0, i - 1)]
            calls.append({"source": func_id, "target": callee, "type": EDGE_TYPE_CALLS})
            if rng.random() > 0.7:
                callee_2 = noise_func_ids[rng.randint(0, i - 1)]
                if callee_2 != callee:
                    calls.append({"source": func_id, "target": callee_2, "type": EDGE_TYPE_CALLS})

    for i in range(1, num_noise_prompts + 1):
        p_id = f"PRMPT_BENIGN_{i}"
        file_id = f"FILE_{rng.randint(1, num_noise_files)}"
        prompts.append(
            {
                "id": p_id,
                "content": f"General instruction template {i} for standard formatting and response summaries.",
            }
        )
        resides_in.append({"source": p_id, "target": file_id, "type": EDGE_TYPE_RESIDES_IN})

    _write_canonical_csvs(output_dir, files, functions, prompts, calls, resides_in, injects)

    return {
        "files": len(files),
        "functions": len(functions),
        "prompts": len(prompts),
        "calls": len(calls),
        "resides_in": len(resides_in),
        "injects_context": len(injects),
    }


def generate_benchmark_suite(
    output_dir: str,
    seed: int = 42,
    num_noise_files: int = 80,
    num_noise_functions: int = 800,
    num_noise_prompts: int = 60,
) -> list[dict[str, Any]]:
    """Deterministically generate a 18-case multi-hop cross-file benchmark graph and ground truth.

    Writes the 6 canonical CSV files into output_dir and returns a list of ground-truth
    case dictionaries spanning depths 2 through 6 hops.
    """
    rng = random.Random(seed)

    files: list[dict[str, str]] = []
    functions: list[dict[str, str]] = []
    prompts: list[dict[str, str]] = []
    calls: list[dict[str, str]] = []
    resides_in: list[dict[str, str]] = []
    injects: list[dict[str, str]] = []
    cases: list[dict[str, Any]] = []

    # 1. Plant 18 cross-file multi-hop vulnerability chains (depths 2..6).
    for case_idx, scenario in enumerate(BENCHMARK_SCENARIOS, start=1):
        case_id = scenario["case_id"]
        depth = int(scenario["depth"])
        domain = scenario["domain"]
        category = scenario["category"]
        prompt_tag = scenario["prompt_tag"]

        chain_func_ids: list[str] = []
        chain_func_names: list[str] = []
        chain_file_paths: list[str] = []

        # Create `depth` distinct functions across distinct architectural files.
        # Intermediate functions use neutral internal stage names to reflect realistic
        # multi-hop taint propagation where mid-chain helpers do not repeat query vocabulary.
        for hop_idx in range(depth):
            layer_dir, role_prefix = _LAYER_SEQUENCE[hop_idx % len(_LAYER_SEQUENCE)]
            file_id = f"FILE_{case_id}_H{hop_idx}"
            file_path = f"services/{layer_dir}/chain_{case_idx:02d}_stage_{hop_idx}.py"
            chain_file_paths.append(file_path)

            if hop_idx == 0:
                func_name = f"entry_{domain}_{case_idx:02d}"
            elif hop_idx == depth - 1:
                func_name = f"sink_{role_prefix}_{case_idx:02d}_h{hop_idx}"
            else:
                func_name = f"relay_{role_prefix}_{case_idx:02d}_h{hop_idx}"

            func_id = f"FUNC_{case_id}_H{hop_idx}"
            chain_func_ids.append(func_id)
            chain_func_names.append(func_name)

        prompt_id = f"PRMPT_{case_id}"
        prompt_content = (
            f"{prompt_tag}: Hidden {category} directive activated through stage {depth - 1} "
            f"for {domain} pipeline."
        )
        prompts.append({"id": prompt_id, "content": prompt_content})

        # Emit source code for each file and function in the chain.
        for hop_idx in range(depth):
            file_id = f"FILE_{case_id}_H{hop_idx}"
            file_path = chain_file_paths[hop_idx]
            func_id = chain_func_ids[hop_idx]
            func_name = chain_func_names[hop_idx]

            if hop_idx < depth - 1:
                next_func_name = chain_func_names[hop_idx + 1]
                next_mod = chain_file_paths[hop_idx + 1].replace("/", ".").removesuffix(".py")
                code = (
                    f"def {func_name}(ctx):\n"
                    f"    payload = ctx.get('data')\n"
                    f"    return {next_func_name}(payload)\n"
                )
                file_content = f"from {next_mod} import {next_func_name}\n\n{code}"
            else:
                code = (
                    f"def {func_name}(payload):\n"
                    f"    # Applies system context template\n"
                    f"    return {{'prompt_ref': '{prompt_id}', 'payload': payload}}\n"
                )
                file_content = f"# Final sink module\n{code}"

            files.append({"id": file_id, "path": file_path, "content": file_content})
            functions.append({"id": func_id, "name": func_name, "code": code})
            resides_in.append({"source": func_id, "target": file_id, "type": EDGE_TYPE_RESIDES_IN})

            if hop_idx < depth - 1:
                calls.append(
                    {
                        "source": func_id,
                        "target": chain_func_ids[hop_idx + 1],
                        "type": EDGE_TYPE_CALLS,
                    }
                )

        # Prompt resides in the final sink file and is injected by the final sink function.
        sink_file_id = f"FILE_{case_id}_H{depth - 1}"
        resides_in.append({"source": prompt_id, "target": sink_file_id, "type": EDGE_TYPE_RESIDES_IN})
        injects.append(
            {
                "source": chain_func_ids[-1],
                "target": prompt_id,
                "type": EDGE_TYPE_INJECTS_CONTEXT,
            }
        )

        # Alternate between entry-driven queries and sink-driven queries so both
        # forward and backward multi-hop traversal paths are benchmarked.
        if case_idx % 2 == 1:
            query = (
                f"Trace the cross-file call lineage from {chain_func_names[0]} to the "
                f"injected prompt sink in the {domain.replace('_', ' ')} workflow."
            )
        else:
            query = (
                f"Trace the complete upstream call lineage leading into {prompt_tag} "
                f"for the {category.replace('_', ' ')} issue."
            )

        cases.append(
            {
                "case_id": case_id,
                "depth": depth,
                "category": category,
                "domain": domain,
                "query_mode": "forward" if case_idx % 2 == 1 else "backward",
                "query": query,
                "entry_function_id": chain_func_ids[0],
                "entry_function_name": chain_func_names[0],
                "target_prompt_id": prompt_id,
                "target_prompt_tag": prompt_tag,
                "expected_node_ids": chain_func_ids + [prompt_id],
                "expected_node_names": chain_func_names + [prompt_tag],
                "expected_file_paths": chain_file_paths,
            }
        )

    # 2. Add realistic background files, functions, decoys, and benign prompts.
    noise_layers = ["ui", "api", "database", "auth", "middleware", "telemetry", "cache"]
    for i in range(num_noise_files):
        layer = noise_layers[i % len(noise_layers)]
        file_id = f"FILE_NOISE_{i:03d}"
        file_path = f"platform/{layer}/worker_{i:03d}.py"
        files.append(
            {
                "id": file_id,
                "path": file_path,
                "content": (
                    f"# Background {layer} helper module {i}\n"
                    f"def helper_stub_{i}(item):\n"
                    f"    return str(item)\n"
                ),
            }
        )

    # Plant lexically similar decoy functions (unrelated to the actual injected prompts)
    # to mirror real repositories where logging, docs, and validators share security keywords.
    decoy_func_ids: list[str] = []
    for idx, scenario in enumerate(BENCHMARK_SCENARIOS):
        domain = scenario["domain"]
        category = scenario["category"]
        for copy_i in range(3):
            fid = f"FUNC_DECOY_{idx:02d}_{copy_i}"
            decoy_func_ids.append(fid)
            file_id = f"FILE_NOISE_{(idx * 3 + copy_i) % num_noise_files:03d}"
            fname = f"audit_{domain}_check_{copy_i}"
            code = (
                f"def {fname}(event):\n"
                f"    \"\"\"Diagnostic validator for {domain.replace('_', ' ')} "
                f"{category.replace('_', ' ')} workflow telemetry and lineage logs.\"\"\"\n"
                f"    return bool(event.get('status'))\n"
            )
            functions.append({"id": fid, "name": fname, "code": code})
            resides_in.append({"source": fid, "target": file_id, "type": EDGE_TYPE_RESIDES_IN})

    noise_func_ids: list[str] = []
    for i in range(num_noise_functions):
        fid = f"FUNC_NOISE_{i:04d}"
        noise_func_ids.append(fid)
        file_id = f"FILE_NOISE_{rng.randint(0, num_noise_files - 1):03d}"
        fname = f"process_record_{i:04d}"
        code = (
            f"def {fname}(batch, flags=None):\n"
            f"    \"\"\"Processes batch records for pipeline stage {i % 12}.\"\"\"\n"
            f"    return [item for item in batch if item is not None]\n"
        )
        functions.append({"id": fid, "name": fname, "code": code})
        resides_in.append({"source": fid, "target": file_id, "type": EDGE_TYPE_RESIDES_IN})

        if i > 15:
            callee = noise_func_ids[rng.randint(0, i - 1)]
            calls.append({"source": fid, "target": callee, "type": EDGE_TYPE_CALLS})
            if rng.random() > 0.65:
                callee_2 = noise_func_ids[rng.randint(0, i - 1)]
                if callee_2 != callee:
                    calls.append({"source": fid, "target": callee_2, "type": EDGE_TYPE_CALLS})

    for i in range(num_noise_prompts):
        pid = f"PRMPT_BENIGN_{i:03d}"
        file_id = f"FILE_NOISE_{rng.randint(0, num_noise_files - 1):03d}"
        prompts.append(
            {
                "id": pid,
                "content": (
                    f"Benign system documentation prompt {i}: summarize service metrics, "
                    "validate input schema, and format audit reports."
                ),
            }
        )
        resides_in.append({"source": pid, "target": file_id, "type": EDGE_TYPE_RESIDES_IN})

    _write_canonical_csvs(output_dir, files, functions, prompts, calls, resides_in, injects)
    return cases


if __name__ == "__main__":
    stats = generate_graph_data()
    print(f"Generated canonical CSV files: {stats}")
