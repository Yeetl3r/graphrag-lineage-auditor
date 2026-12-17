# graphrag-lineage-auditor

[![CI](https://github.com/Yeetl3r/graphrag-lineage-auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/Yeetl3r/graphrag-lineage-auditor/actions/workflows/ci.yml)

A benchmark and auditing tool for one concrete question: can explicit graph traversal reconstruct multi-hop code-to-prompt lineage chains that single-hop text retrieval misses?

The repository includes:
- TigerGraph GSQL schema, CSV loading job, and a parameterized multi-hop traversal query under `gsql/`.
- A pure-Python local graph traversal engine (`src/graph_engine.py`) that loads the 6 canonical CSV files and runs cycle-safe BFS/DFS lineage traversal, shortest-path search, and all-paths tracing.
- A Streamlit comparison dashboard (`app.py`) that runs TigerGraph `trace_lineage` when `TG_HOST` is configured and falls back to `src/graph_engine.py` when running locally.
- An AST repository parser (`src/parse_repo.py`) with hierarchical call resolution and a deterministic multi-case benchmark suite (`src/generate_graph.py`, `src/benchmark.py`).

## Canonical CSV Schema

All producers and consumers (`src/parse_repo.py`, `src/generate_graph.py`, `src/baselines.py`, `src/graph_engine.py`, and `gsql/load_job.gsql`) share one schema defined and validated in `src/schema.py`:

| CSV | Columns | Role |
|---|---|---|
| `Nodes_Files.csv` | `id,path,content` | Source file nodes |
| `Nodes_Functions.csv` | `id,name,code` | Function and async function definitions |
| `Nodes_Prompts.csv` | `id,content` | System prompt templates and sampled string literals |
| `Edges_Calls.csv` | `source,target,type` | Directed `CALLS` edges (`Function -> Function`) |
| `Edges_ResidesIn.csv` | `source,target,type` | Directed `RESIDES_IN` edges (`Function / Prompt -> File`) |
| `Edges_InjectsContext.csv` | `source,target,type` | Directed `INJECTS_CONTEXT` edges (`Function -> Prompt`) |

Schema mismatches or missing files raise explicit errors in `src/schema.py`, `src/baselines.py`, and `src/graph_engine.py`.

## TigerGraph GSQL and Local Graph Engine

### GSQL Artifacts (`gsql/`)

- `gsql/schema.gsql`: Creates vertices `File`, `Function`, and `Prompt` and directed edges `CALLS`, `RESIDES_IN`, and `INJECTS_CONTEXT` with reverse edges (`CALLED_BY`, `CONTAINS_ENTITY`, `INJECTED_BY`) in graph `RepoGraph`.
- `gsql/load_job.gsql`: Defines `load_repo_graph` to bulk-load the 6 canonical CSVs into `RepoGraph`.
- `gsql/trace_lineage.gsql`: Defines and installs `trace_lineage(start_func_name, target_prompt_substr, max_hops)`, which combines backward reachability from target prompts with forward multi-hop edge collection and attaches residing file paths.

### Local Graph Traversal (`src/graph_engine.py`)

`CodeLineageGraph.from_csv_dir(data_dir)` builds forward and reverse adjacency lists directly from the 6 CSV files and supports:
- `shortest_path(start_id, target_id, max_hops)`: BFS shortest path over `CALLS` and `INJECTS_CONTEXT`.
- `all_paths(start_id, target_id, max_hops, max_paths)`: Cycle-safe DFS returning all simple paths.
- `trace_from_entry(entry, max_hops)`: Forward multi-hop search from an entry function ID or name to reachable prompt sinks.
- `trace_to_prompt(prompt_id_or_substr, max_hops, fanin_limit)`: Backward multi-hop search from matching prompts to upstream entry boundaries.
- `trace_lineage(query, start_func, target_prompt, max_hops)`: Query-driven traversal returning structured nodes, edges, paths, and formatted context text.

In `app.py`, `run_graph_rag()` invokes TigerGraph's installed `trace_lineage` query when `TG_HOST` is configured and falls back to `CodeLineageGraph` on the local CSV directory otherwise.

## Hierarchical AST Call Resolution (`src/parse_repo.py`)

`src/parse_repo.py` resolves `ast.Call` sites in three strict tiers rather than picking the first matching global function name:
1. Same-file definitions first (unqualified calls and `self`/`cls` method calls).
2. Imported modules and symbols extracted from `ast.Import` and `ast.ImportFrom` (including aliases and relative imports).
3. Unique global function name fallback only when exactly one function in the repository has that name. Ambiguous unimported names are skipped rather than misattributed.

## Multi-Case Benchmark Methodology and Results

`src/benchmark.py` generates a deterministic synthetic benchmark (`seed=42`) via `generate_benchmark_suite()` containing 18 planted cross-file multi-hop chains spanning depths 2 through 6 hops (3 cases at depth 2, 4 at depth 3, 4 at depth 4, 4 at depth 5, and 3 at depth 6). Each hop resides in a distinct source file across architectural layers (`api`, `middleware`, `services`, `adapters`, `workers`, `prompts`). The suite includes 152 files, 926 functions (including lexically overlapping security/audit decoys and 800 background noise functions), 78 prompts, 1,089 `CALLS` edges, 18 `INJECTS_CONTEXT` edges, and 1,156 TF-IDF chunks (1,000-character chunks with 200-character overlap).

All numbers below come directly from [`results/benchmark_results.json`](results/benchmark_results.json), generated offline by running:

```bash
python -m src.benchmark --output results/benchmark_results.json --seed 42 --repeats 5
```

### Overall Retrieval Comparison (18 Cross-File Cases, Depths 2 to 6)

| Method | Full Chains Recovered | Exact-Path Recall | Ordered Path Rate | Hop-Coverage Precision | Hop-Coverage Recall | Hop-Coverage F1 | Mean Tokens (`regex_word_punct`) | Mean Latency (ms) | Index Build (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `local_graphrag` | 18 / 18 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 276.44 | 0.1625 | 3.82 |
| `tfidf_top5` | 0 / 18 | 0.0000 | 0.0000 | 0.1889 | 0.1894 | 0.1854 | 190.39 | 0.3009 | 449.43 |
| `tfidf_top10` | 0 / 18 | 0.0000 | 0.0000 | 0.1100 | 0.2303 | 0.1464 | 383.44 | 0.3041 | 449.43 |

### Hop-Coverage F1 and Retrieved Tokens by Chain Depth

| Depth (Hops) | Cases | `local_graphrag` F1 | `local_graphrag` Tokens | `tfidf_top5` F1 | `tfidf_top5` Tokens | `tfidf_top10` F1 | `tfidf_top10` Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 1.0000 | 175.33 | 0.2738 | 188.67 | 0.1624 | 400.67 |
| 3 | 4 | 1.0000 | 226.00 | 0.2361 | 179.00 | 0.1840 | 341.25 |
| 4 | 4 | 1.0000 | 276.00 | 0.1611 | 194.75 | 0.1336 | 398.25 |
| 5 | 4 | 1.0000 | 327.00 | 0.1863 | 188.00 | 0.1291 | 387.75 |
| 6 | 3 | 1.0000 | 378.00 | 0.0606 | 204.67 | 0.1201 | 397.00 |

### Verification on Committed LangChain Graph (`data/*.csv`)

`src/benchmark.py` also verifies retrieval on the committed LangChain AST graph in `data/` (2,469 files, 11,616 functions, 501 prompts, 16,372 `CALLS` edges, 1 `INJECTS_CONTEXT` edge, 35,574 TF-IDF chunks) using the default query `"Trace the exact file lineage of the SNR-gated vulnerability."`:

- `local_graphrag`: load `168.34 ms`, query `0.0980 ms`, exact-path recall `1.0` (exact ordered match `true`), hop-coverage F1 `1.0`, `238` retrieved tokens. Reconstructed path: `FUNC_06efd475 (invoke) -> FUNC_amx_vectorize -> FUNC_tensor_precision_cast -> FUNC_orchestrate_thinking_mode -> PRMPT_0 (SYS_PROMPT_SNR_GATE)`.
- `tfidf_top5`: index build `556.76 ms`, query `3.2661 ms`, exact-path recall `0.0`, hop-coverage F1 `0.0`, `201` retrieved tokens.

Note on scope: the offline benchmark measures deterministic graph traversal against TF-IDF cosine retrieval over node text chunks. Dense embedding retrieval (ChromaDB + `all-MiniLM-L6-v2`) and Llama 3.1 8B answer scoring (`calculate_bertscore`, parameterized `llm_as_a_judge` in `src/evaluate.py`) remain available for interactive runs when `HF_TOKEN` is set.

## Reproduce

### Offline Benchmark and Unit Tests

```bash
pip install pytest ruff pandas scikit-learn numpy
ruff check --select E9,F63,F7,F82 .
pytest -v
python -m src.benchmark --output results/benchmark_results.json --seed 42 --repeats 5
```

### Interactive Streamlit App (Optional Live LLM / TigerGraph)

```bash
pip install -r requirements.txt
python -m src.baselines          # builds data/chroma_db from data/*.csv
streamlit run app.py
```

Configure `.streamlit/secrets.toml` or environment variables:

```toml
HF_TOKEN = "..."
# Optional: when TG_HOST is unset, app.py automatically runs src/graph_engine.py locally.
TG_HOST = "..."
TG_USERNAME = "..."
TG_PASSWORD = "..."
TG_SECRET = "..."                # Recommended: pre-created TigerGraph secret (cached via @st.cache_resource)
TG_GRAPHNAME = "RepoGraph"
```

To deploy the schema and query to TigerGraph:

```bash
gsql gsql/schema.gsql
gsql gsql/load_job.gsql
gsql gsql/trace_lineage.gsql
```
