"""Baseline retrieval and LLM helpers (LLM-only, ChromaDB Vector RAG, and offline TF-IDF)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.schema import CSV_SCHEMAS, validate_csv_columns

# Constants
DATA_DIR = "data"
CHROMA_DB_DIR = os.path.join(DATA_DIR, "chroma_db")


def _read_validated_csv(data_dir: str, filename: str) -> pd.DataFrame:
    """Read a canonical node CSV and fail loudly if the file or required columns are missing."""
    filepath = os.path.join(data_dir, filename)
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Required CSV file not found: '{filepath}'")

    df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
    validate_csv_columns(filepath, CSV_SCHEMAS[filename], df.columns)
    return df


def load_node_documents(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Load and validate all 3 canonical node CSVs into a unified document DataFrame.

    Raises FileNotFoundError or ValueError loudly on missing files or schema mismatches.
    """
    files_df = _read_validated_csv(data_dir, "Nodes_Files.csv")
    files_df = files_df[files_df["content"].str.strip() != ""].copy()
    files_df["node_type"] = "File"
    files_df["text"] = "FILE: " + files_df["path"] + "\nCONTENT:\n" + files_df["content"]

    functions_df = _read_validated_csv(data_dir, "Nodes_Functions.csv")
    functions_df = functions_df[functions_df["code"].str.strip() != ""].copy()
    functions_df["node_type"] = "Function"
    functions_df["text"] = (
        "FUNCTION: " + functions_df["name"] + "\nCODE:\n" + functions_df["code"]
    )

    prompts_df = _read_validated_csv(data_dir, "Nodes_Prompts.csv")
    prompts_df = prompts_df[prompts_df["content"].str.strip() != ""].copy()
    prompts_df["node_type"] = "Prompt"
    prompts_df["text"] = "PROMPT:\n" + prompts_df["content"]

    all_texts = pd.concat(
        [
            files_df[["id", "node_type", "text"]],
            functions_df[["id", "node_type", "text"]],
            prompts_df[["id", "node_type", "text"]],
        ],
        ignore_index=True,
    )
    return all_texts


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Deterministic sliding-window character chunker matching Vector RAG defaults."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with source node metadata and similarity score."""

    node_id: str
    node_type: str
    text: str
    score: float


class TfidfNodeRetriever:
    """Offline TF-IDF cosine-similarity retriever over chunked node CSV documents.

    Mirrors the node-only indexing behavior of the ChromaDB Vector RAG baseline
    (embedding Files, Functions, and Prompts without graph edges) while running
    deterministically offline with scikit-learn.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._vectorizer: Any = None
        self._matrix: Any = None
        self._chunks: list[tuple[str, str, str]] = []

    @classmethod
    def from_csv_dir(
        cls,
        data_dir: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> "TfidfNodeRetriever":
        """Build a TF-IDF index from the canonical node CSV files in data_dir."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs_df = load_node_documents(data_dir)
        retriever = cls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        for row in docs_df.itertuples(index=False):
            for piece in chunk_text(row.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                retriever._chunks.append((row.id, row.node_type, piece))

        if not retriever._chunks:
            raise ValueError(f"No non-empty node documents found in '{data_dir}'.")

        retriever._vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[A-Za-z0-9_]{2,}\b",
            sublinear_tf=True,
        )
        retriever._matrix = retriever._vectorizer.fit_transform(
            [piece for _, _, piece in retriever._chunks]
        )
        return retriever

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        """Return the top-k chunks ranked by cosine similarity to query."""
        import numpy as np
        from sklearn.metrics.pairwise import linear_kernel

        if self._vectorizer is None or self._matrix is None:
            raise RuntimeError("TfidfNodeRetriever index has not been built.")

        query_vec = self._vectorizer.transform([query])
        scores = linear_kernel(query_vec, self._matrix).ravel()
        top_k = min(k, len(scores))
        if top_k == 0:
            return []

        # Stable deterministic tie-breaking by chunk index when scores are equal.
        top_indices = np.argsort(-scores, kind="mergesort")[:top_k]
        results: list[RetrievedChunk] = []
        for idx in top_indices:
            node_id, node_type, text = self._chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    node_id=node_id,
                    node_type=node_type,
                    text=text,
                    score=float(scores[int(idx)]),
                )
            )
        return results


def create_vector_db(data_dir: str = DATA_DIR, chroma_db_dir: str | None = None) -> None:
    """Build a persisted ChromaDB vector store from the canonical node CSVs."""
    from langchain_community.document_loaders import DataFrameLoader
    from langchain_community.vectorstores import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    persist_dir = chroma_db_dir or os.path.join(data_dir, "chroma_db")

    print("Loading and validating canonical node CSV files...")
    all_texts = load_node_documents(data_dir)
    print(f"Total documents to process: {len(all_texts)}")

    loader = DataFrameLoader(all_texts, page_content_column="text")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(splits)}")

    print("Initializing embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Creating Chroma vector store...")
    Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory=persist_dir)
    print(f"Vector DB successfully created at {persist_dir}")


def get_vector_retriever(chroma_db_dir: str = CHROMA_DB_DIR, k: int = 5) -> Any:
    from langchain_community.vectorstores import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=chroma_db_dir, embedding_function=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def run_llm_only(query: str, hf_token: str) -> str:
    """Run LLM-Only Baseline (Zero Context)."""
    from huggingface_hub import InferenceClient

    client = InferenceClient("meta-llama/Meta-Llama-3.1-8B-Instruct", token=hf_token)
    prompt = f"User Query: {query}\n\nTrace the exact lineage and provide your analysis."
    messages = [{"role": "user", "content": prompt}]
    response = client.chat_completion(messages, max_tokens=500)
    return response.choices[0].message.content


def run_vector_rag(query: str, hf_token: str) -> str:
    """Run Basic Vector RAG Baseline."""
    from huggingface_hub import InferenceClient

    retriever = get_vector_retriever()
    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    client = InferenceClient("meta-llama/Meta-Llama-3.1-8B-Instruct", token=hf_token)
    prompt = (
        f"Context:\n{context}\n\n"
        f"User Query: {query}\n\n"
        "Answer the user query based ONLY on the provided context."
    )
    messages = [{"role": "user", "content": prompt}]
    response = client.chat_completion(messages, max_tokens=500)
    return response.choices[0].message.content


if __name__ == "__main__":
    if not os.path.exists(CHROMA_DB_DIR):
        create_vector_db()
    else:
        print("Vector DB already exists.")
