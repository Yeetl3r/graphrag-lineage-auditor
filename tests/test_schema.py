"""Unit tests for canonical CSV schema validation and loud failure in baselines."""

from __future__ import annotations

import csv
import os

import pytest

from src.baselines import load_node_documents
from src.generate_graph import generate_benchmark_suite, generate_graph_data
from src.schema import CSV_SCHEMAS, validate_csv_columns, validate_graph_dir


def test_generate_graph_data_emits_canonical_schema(tmp_path):
    out_dir = str(tmp_path / "synthetic")
    stats = generate_graph_data(
        output_dir=out_dir,
        seed=7,
        num_noise_files=10,
        num_noise_functions=30,
        num_noise_prompts=5,
    )
    assert stats["files"] == 11
    assert stats["functions"] == 34
    assert stats["prompts"] == 6

    validate_graph_dir(out_dir)

    for filename, expected_cols in CSV_SCHEMAS.items():
        with open(os.path.join(out_dir, filename), "r", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader)
        assert header == expected_cols


def test_generate_benchmark_suite_emits_canonical_schema(tmp_path):
    out_dir = str(tmp_path / "bench")
    cases = generate_benchmark_suite(
        output_dir=out_dir,
        seed=42,
        num_noise_files=10,
        num_noise_functions=40,
        num_noise_prompts=5,
    )
    assert len(cases) == 18
    validate_graph_dir(out_dir)


def test_validate_csv_columns_raises_on_mismatch(tmp_path):
    bad_file = tmp_path / "Nodes_Files.csv"
    bad_file.write_text("File_ID,File_Path,Layer\nF_0,a.py,Core\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Schema mismatch"):
        validate_csv_columns(
            str(bad_file),
            CSV_SCHEMAS["Nodes_Files.csv"],
            ["File_ID", "File_Path", "Layer"],
        )


def test_baselines_load_node_documents_fails_loudly_on_legacy_schema(tmp_path):
    # Write legacy mismatched headers (like pre-unification generate_graph.py)
    (tmp_path / "Nodes_Files.csv").write_text(
        "File_ID,File_Path,Layer\nF_0,core/a.py,Core\n", encoding="utf-8"
    )
    (tmp_path / "Nodes_Functions.csv").write_text(
        "id,name,code\nFUNC_0,f,def f(): pass\n", encoding="utf-8"
    )
    (tmp_path / "Nodes_Prompts.csv").write_text(
        "id,content\nPRMPT_0,hello\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Schema mismatch"):
        load_node_documents(str(tmp_path))


def test_baselines_load_node_documents_fails_loudly_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Nodes_Files.csv"):
        load_node_documents(str(tmp_path))


def test_baselines_load_node_documents_succeeds_on_canonical_schema(tmp_path):
    out_dir = str(tmp_path / "valid")
    generate_graph_data(
        output_dir=out_dir,
        seed=1,
        num_noise_files=5,
        num_noise_functions=10,
        num_noise_prompts=3,
    )
    docs = load_node_documents(out_dir)
    assert len(docs) > 0
    assert set(docs.columns) == {"id", "node_type", "text"}
    assert set(docs["node_type"].unique()) == {"File", "Function", "Prompt"}
