import os
import re
import time
from typing import Any

from src.baselines import run_llm_only, run_vector_rag
from src.evaluate import calculate_bertscore, llm_as_a_judge
from src.graph_engine import CodeLineageGraph

DATA_DIR = os.environ.get("GRAPHRAG_DATA_DIR", "data")

# Ground truth for the default committed LangChain dataset query.
DEFAULT_EXPECTED_NODES = [
    "invoke",
    "amx_vectorize",
    "tensor_precision_cast",
    "orchestrate_thinking_mode",
    "SYS_PROMPT_SNR_GATE",
]

GROUND_TRUTH = (
    "The vulnerability originates in core/tests/unit_tests/runnables/test_configurable.py "
    "at the 'invoke' function, which calls 'amx_vectorize', then 'tensor_precision_cast', "
    "then 'orchestrate_thinking_mode' in text-splitters/tests/__init__.py, injecting "
    "'SYS_PROMPT_SNR_GATE'."
)

_LOCAL_GRAPH_CACHE: dict[str, CodeLineageGraph] = {}


def _fallback_cache_resource(func: Any) -> Any:
    """In-process resource cache fallback when Streamlit is not installed."""
    cache: dict[tuple[Any, ...], Any] = {}

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        key = (args, tuple(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = func(*args, **kwargs)
        return cache[key]

    wrapper.clear = cache.clear  # type: ignore[attr-defined]
    return wrapper


try:
    import streamlit as _st

    _cache_resource = _st.cache_resource(show_spinner=False)
except Exception:
    _cache_resource = _fallback_cache_resource


def _get_secret_or_env(key: str, default: str = "") -> str:
    """Read a config value from Streamlit secrets if available, else environment variables."""
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


def get_hf_token() -> str:
    return _get_secret_or_env("HF_TOKEN", "")


def _extract_tg_token(token_result: Any) -> str:
    """Normalize pyTigerGraph getToken() output (str, (token, expiry, ...) tuple, or dict)."""
    if isinstance(token_result, str):
        return token_result
    if isinstance(token_result, (tuple, list)) and token_result:
        return str(token_result[0])
    if isinstance(token_result, dict) and "token" in token_result:
        return str(token_result["token"])
    return str(token_result) if token_result else ""


@_cache_resource
def _create_cached_tg_conn(
    host: str,
    graphname: str,
    username: str,
    password: str,
    secret: str,
    api_token: str = "",
) -> Any:
    """Create and authenticate a TigerGraphConnection once per configuration tuple."""
    import pyTigerGraph as tg

    conn = tg.TigerGraphConnection(
        host=host,
        graphname=graphname,
        username=username,
        password=password,
    )
    if api_token:
        conn.apiToken = api_token
    else:
        effective_secret = secret or conn.createSecret()
        conn.apiToken = _extract_tg_token(conn.getToken(effective_secret))
    return conn


def get_tg_conn() -> Any:
    """Return a cached TigerGraph connection when TG_HOST is configured; otherwise None."""
    host = _get_secret_or_env("TG_HOST", "")
    if not host:
        return None

    username = _get_secret_or_env("TG_USERNAME", "")
    password = _get_secret_or_env("TG_PASSWORD", "")
    graphname = _get_secret_or_env("TG_GRAPHNAME", "RepoGraph")
    secret = _get_secret_or_env("TG_SECRET", "")
    api_token = _get_secret_or_env("TG_API_TOKEN", "")

    try:
        return _create_cached_tg_conn(
            host=host,
            graphname=graphname,
            username=username,
            password=password,
            secret=secret,
            api_token=api_token,
        )
    except Exception:
        return None


def _get_local_graph(data_dir: str = DATA_DIR) -> CodeLineageGraph:
    """Load and cache the local graph traversal engine from the canonical CSV directory."""
    abs_dir = os.path.abspath(data_dir)
    if abs_dir not in _LOCAL_GRAPH_CACHE:
        _LOCAL_GRAPH_CACHE[abs_dir] = CodeLineageGraph.from_csv_dir(abs_dir)
    return _LOCAL_GRAPH_CACHE[abs_dir]


def _extract_tg_params(query: str, max_hops: int = 6) -> dict[str, Any]:
    """Derive parameterized arguments for the TigerGraph trace_lineage installed query."""
    prompt_match = re.search(r"\b(PRMPT_[A-Za-z0-9_]+|SYS_PROMPT_[A-Za-z0-9_]+)\b", query)
    target_prompt_substr = prompt_match.group(1) if prompt_match else ""
    if not target_prompt_substr and "snr" in query.lower():
        target_prompt_substr = "SNR"

    func_match = re.search(r"\b(FUNC_[A-Za-z0-9_]+)\b", query)
    start_func_name = func_match.group(1) if func_match else ""

    return {
        "start_func_name": start_func_name,
        "target_prompt_substr": target_prompt_substr,
        "max_hops": max_hops,
    }


def format_tigergraph_result(tg_result: Any, query: str) -> tuple[str, list[dict[str, str]]]:
    """Convert TigerGraph trace_lineage JSON output into LLM context text and graph edges."""
    if not isinstance(tg_result, list):
        return "", []

    raw_edges: list[dict[str, Any]] = []
    func_files: dict[str, list[str]] = {}
    prompt_files: dict[str, list[str]] = {}

    for block in tg_result:
        if not isinstance(block, dict):
            continue
        if "edges" in block and isinstance(block["edges"], list):
            raw_edges.extend(block["edges"])
        if "functions" in block and isinstance(block["functions"], list):
            for item in block["functions"]:
                attrs = item.get("attributes", item) if isinstance(item, dict) else {}
                fid = attrs.get("id") or item.get("v_id", "")
                if fid:
                    func_files[fid] = list(attrs.get("@file_paths", attrs.get("file_paths", [])))
        if "prompts" in block and isinstance(block["prompts"], list):
            for item in block["prompts"]:
                attrs = item.get("attributes", item) if isinstance(item, dict) else {}
                pid = attrs.get("id") or item.get("v_id", "")
                if pid:
                    prompt_files[pid] = list(attrs.get("@file_paths", attrs.get("file_paths", [])))

    if not raw_edges:
        return "", []

    graph_data: list[dict[str, str]] = []
    lines = [f"TigerGraph trace_lineage results for query: {query}"]
    sorted_edges = sorted(raw_edges, key=lambda e: (e.get("hop", 0), str(e.get("source_id", ""))))

    for edge in sorted_edges:
        src_id = str(edge.get("source_id", edge.get("from_id", "")))
        tgt_id = str(edge.get("target_id", edge.get("to_id", "")))
        src_label = str(edge.get("source_label", src_id))
        tgt_label = str(edge.get("target_label", tgt_id))
        edge_type = str(edge.get("edge_type", edge.get("e_type", "CALLS")))

        src_file_info = func_files.get(src_id, [])
        tgt_file_info = func_files.get(tgt_id) or prompt_files.get(tgt_id, [])
        src_suffix = f" [file: {', '.join(src_file_info)}]" if src_file_info else ""
        tgt_suffix = f" [file: {', '.join(tgt_file_info)}]" if tgt_file_info else ""

        lines.append(
            f"  {src_label} ({src_id}){src_suffix} -[{edge_type}]-> "
            f"{tgt_label} ({tgt_id}){tgt_suffix}"
        )
        graph_data.append(
            {
                "source": src_label,
                "target": tgt_label,
                "source_id": src_id,
                "target_id": tgt_id,
                "type": edge_type,
            }
        )

    return "\n".join(lines), graph_data


def retrieve_graph_context(
    query: str,
    data_dir: str = DATA_DIR,
    tg_conn: Any = None,
    max_hops: int = 6,
) -> tuple[str, list[dict[str, str]], str]:
    """Retrieve real multi-hop graph context via TigerGraph (if configured) or local graph engine.

    Returns (context_text, graph_edges, backend_name).
    """
    conn = tg_conn if tg_conn is not None else get_tg_conn()
    if conn is not None:
        try:
            params = _extract_tg_params(query, max_hops=max_hops)
            tg_result = conn.runInstalledQuery("trace_lineage", params=params)
            context_text, graph_data = format_tigergraph_result(tg_result, query)
            if context_text and graph_data:
                return context_text, graph_data, "tigergraph"
        except Exception:
            # Fall back cleanly to the local CSV-backed graph traversal engine.
            pass

    graph = _get_local_graph(data_dir)
    trace = graph.trace_lineage(query, max_hops=max_hops)
    return trace.context_text, trace.to_graph_edges(), trace.backend


def run_graph_rag(
    query: str,
    hf_token: str,
    data_dir: str = DATA_DIR,
    tg_conn: Any = None,
) -> tuple[str, list[dict[str, str]]]:
    """Run GraphRAG pipeline using TigerGraph trace_lineage or local graph engine fallback."""
    context, graph_data, backend = retrieve_graph_context(
        query=query,
        data_dir=data_dir,
        tg_conn=tg_conn,
    )

    if not graph_data:
        return (
            f"No lineage path found for query via {backend}. Context:\n{context}",
            [],
        )

    from huggingface_hub import InferenceClient

    client = InferenceClient("meta-llama/Meta-Llama-3.1-8B-Instruct", token=hf_token)
    prompt = (
        f"Graph Context (backend: {backend}):\n{context}\n\n"
        f"User Query: {query}\n\n"
        "Trace the lineage based ONLY on the provided graph context."
    )
    messages = [{"role": "user", "content": prompt}]
    response = client.chat_completion(messages, max_tokens=500)
    response_text = response.choices[0].message.content
    return response_text, graph_data


def main() -> None:
    import streamlit as st
    from streamlit_agraph import Config, Edge, Node, agraph

    st.set_page_config(layout="wide", page_title="GraphRAG vs Vector RAG", page_icon="🔍")
    st.title("Automated Threat Attribution")
    st.markdown("### Benchmarking GraphRAG vs Vector RAG on Multi-Hop Code Lineage")

    query = st.text_input(
        "Enter Search Query:",
        value="Trace the exact file lineage of the SNR-gated vulnerability.",
    )
    run_button = st.button("Execute Live Benchmark")

    if run_button:
        hf_token = get_hf_token()
        if not hf_token:
            st.error(
                "Please set HF_TOKEN in your environment or secrets.toml to use the "
                "HuggingFace Inference API."
            )
            st.stop()

        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        # 1. LLM-Only Baseline
        with col1:
            st.subheader("LLM-Only (Llama 3.1 8B)")
            with st.spinner("Querying LLM..."):
                start_time = time.time()
                llm_response = run_llm_only(query, hf_token)
                llm_latency = time.time() - start_time

                st.markdown(f"**Response:**\n{llm_response}")
                st.markdown("### Metrics")
                st.metric("Latency", f"{llm_latency:.2f} s")

                bert = calculate_bertscore([llm_response], [GROUND_TRUTH])
                judge = llm_as_a_judge(
                    llm_response, hf_token, expected_nodes=DEFAULT_EXPECTED_NODES
                )
                st.metric("BERTScore", f"{bert:.3f}")
                st.metric("LLM-as-a-Judge", "PASS" if judge else "FAIL")

        # 2. Vector RAG Baseline
        with col2:
            st.subheader("Vector RAG (Chroma + Llama)")
            with st.spinner("Retrieving and Generating..."):
                start_time = time.time()
                vrag_response = run_vector_rag(query, hf_token)
                vrag_latency = time.time() - start_time

                st.markdown(f"**Response:**\n{vrag_response}")
                st.markdown("### Metrics")
                st.metric("Latency", f"{vrag_latency:.2f} s")

                bert = calculate_bertscore([vrag_response], [GROUND_TRUTH])
                judge = llm_as_a_judge(
                    vrag_response, hf_token, expected_nodes=DEFAULT_EXPECTED_NODES
                )
                st.metric("BERTScore", f"{bert:.3f}")
                st.metric("LLM-as-a-Judge", "PASS" if judge else "FAIL")

        # 3. GraphRAG Pipeline (TigerGraph or Local CSV Traversal Engine)
        with col3:
            st.subheader("GraphRAG (TigerGraph / Local Graph + Llama)")
            with st.spinner("Running graph traversal and generating..."):
                start_time = time.time()
                grag_response, graph_data = run_graph_rag(query, hf_token)
                grag_latency = time.time() - start_time

                st.markdown(f"**Response:**\n{grag_response}")
                st.markdown("### Metrics")
                st.metric("Latency", f"{grag_latency:.2f} s")

                bert = calculate_bertscore([grag_response], [GROUND_TRUTH])
                judge = llm_as_a_judge(
                    grag_response, hf_token, expected_nodes=DEFAULT_EXPECTED_NODES
                )
                st.metric("BERTScore", f"{bert:.3f}")
                st.metric("LLM-as-a-Judge", "PASS" if judge else "FAIL")

                if graph_data:
                    st.markdown("### Attack Graph Visualizer")
                    nodes = []
                    edges = []
                    node_ids = set()

                    for edge in graph_data:
                        src, tgt = edge["source"], edge["target"]
                        if src not in node_ids:
                            nodes.append(Node(id=src, label=src, size=20, color="#FF4B4B"))
                            node_ids.add(src)
                        if tgt not in node_ids:
                            nodes.append(Node(id=tgt, label=tgt, size=20, color="#FF4B4B"))
                            node_ids.add(tgt)
                        edges.append(
                            Edge(
                                source=src,
                                target=tgt,
                                label=edge.get("type", ""),
                                type="CURVE_SMOOTH",
                            )
                        )

                    config = Config(
                        width=400,
                        height=400,
                        directed=True,
                        nodeHighlightBehavior=True,
                    )
                    agraph(nodes=nodes, edges=edges, config=config)


if __name__ == "__main__":
    main()
