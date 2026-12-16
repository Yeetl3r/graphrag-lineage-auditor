# graphrag-lineage-auditor

A benchmark harness for one question: can a graph database answer a multi-hop code-lineage question that single-hop vector retrieval cannot? The target is a synthetic logic bomb planted inside a parsed LangChain checkout. The graph side is modelled in TigerGraph; the baselines are an LLM with no context and a ChromaDB vector RAG. Built for a TigerGraph GraphRAG hackathon.

**Status, stated plainly.** The graph schema, CSV loaders, vector baseline and scoring code are real. The live GraphRAG column in `app.py` is not: it passes a hard-coded five-node lineage string to the LLM instead of running a GSQL traversal (see the comments in `run_graph_rag`). No benchmark numbers are committed to this repository, so none are reported here.

## Graph schema

`src/parse_repo.py` walks a Python repository with `ast` and writes six CSVs for TigerGraph loading:

| CSV | Role |
|---|---|
| `Nodes_Files.csv` | `File(id, path, content)` |
| `Nodes_Functions.csv` | `Function(id, name, code)` |
| `Nodes_Prompts.csv` | `Prompt(id, content)`, 500 sampled docstrings and long string literals as benign noise |
| `Edges_Calls.csv` | `Function -[CALLS]-> Function`, resolved by name (first match wins) |
| `Edges_ResidesIn.csv` | `Function / Prompt -[RESIDES_IN]-> File` |
| `Edges_InjectsContext.csv` | `Function -[INJECTS_CONTEXT]-> Prompt` |

`parse_repo.py` then plants the target path and hooks it into the first `invoke` function it finds:

```mermaid
flowchart LR
    I["invoke (existing LangChain function)"] -->|CALLS| A[amx_vectorize]
    A -->|CALLS| T[tensor_precision_cast]
    T -->|CALLS| O[orchestrate_thinking_mode]
    O -->|INJECTS_CONTEXT| P["SYS_PROMPT_SNR_GATE (prompt)"]
```

`src/generate_graph.py` is an alternative, fully synthetic generator (about 1,000 random functions plus the same golden path) that needs no repository.

## Why single-hop vector retrieval misses it

`src/baselines.py` embeds the text of file, function and prompt nodes with `all-MiniLM-L6-v2` (1000-character chunks, 200 overlap) and retrieves the top 5 by similarity. Three consequences follow from that code:

- The three edge CSVs are never embedded, so half of the dataset (the relationships) is invisible to the retriever.
- The planted functions are one-line wrappers with no shared vocabulary with the query. Similarity ranks chunks that resemble the question, not chunks that are reachable from `invoke` through calls.
- Reconstructing `invoke -> amx_vectorize -> tensor_precision_cast -> orchestrate_thinking_mode -> SYS_PROMPT_SNR_GATE` needs four dependent hops. Top-k retrieval returns independent chunks and has no way to follow an edge.

A graph traversal returns that path directly. Whether it does so faster or cheaper is a claim this repository does not yet measure.

```mermaid
flowchart TB
    Q[Query] --> L["LLM only: no context"]
    Q --> V["Vector RAG: top-5 chunks from nodes only"]
    Q --> G["GraphRAG: lineage path (hard-coded in app.py)"]
    L --> S[Score]
    V --> S
    G --> S
```

## Evaluation (`src/evaluate.py`)

- **BERTScore F1** between the model answer and a fixed ground-truth sentence in `app.py`.
- **LLM-as-judge**: Llama 3.1 8B Instruct (Hugging Face Inference API) answers PASS only if the output names `invoke` and `tensor_precision_cast`.
- **Latency** is wall-clock per column in the Streamlit dashboard.

All three LLM calls (baselines, GraphRAG answer, judge) use `meta-llama/Meta-Llama-3.1-8B-Instruct`.

## Reproduce

```bash
pip install -r requirements.txt
git clone https://github.com/langchain-ai/langchain data/langchain_repo
python src/parse_repo.py        # writes the six CSVs into data/
python src/baselines.py         # builds data/chroma_db
```

`.streamlit/secrets.toml`:

```toml
HF_TOKEN = "..."
TG_HOST = "..."
TG_USERNAME = "..."
TG_PASSWORD = "..."
# TG_GRAPHNAME defaults to RepoGraph
```

```bash
streamlit run app.py
```

Loading the CSVs into TigerGraph and installing a `trace_lineage` query are manual steps that are not scripted here. The `data/*.csv` files committed here are `parse_repo.py` output (headers `id,path,content` etc.); `Edges_InjectsContext.csv` holds the single planted edge. `generate_graph.py` uses different column names, so do not mix its output with the committed files.

## Next steps

1. Install a real GSQL lineage query and replace the hard-coded context in `run_graph_rag`.
2. Record BERTScore, judge pass rate, latency and token counts per column over repeated runs and commit the results.
