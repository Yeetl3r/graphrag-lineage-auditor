"""Canonical CSV schema definitions and validation helpers for graphrag-lineage-auditor."""

from __future__ import annotations

import csv
import os
from typing import Iterable, Sequence

# Canonical 6-file graph CSV schema shared by parse_repo, generate_graph, baselines, and graph_engine.
CSV_SCHEMAS: dict[str, list[str]] = {
    "Nodes_Files.csv": ["id", "path", "content"],
    "Nodes_Functions.csv": ["id", "name", "code"],
    "Nodes_Prompts.csv": ["id", "content"],
    "Edges_Calls.csv": ["source", "target", "type"],
    "Edges_ResidesIn.csv": ["source", "target", "type"],
    "Edges_InjectsContext.csv": ["source", "target", "type"],
}

EDGE_TYPE_CALLS = "CALLS"
EDGE_TYPE_RESIDES_IN = "RESIDES_IN"
EDGE_TYPE_INJECTS_CONTEXT = "INJECTS_CONTEXT"


def validate_csv_columns(
    filepath: str,
    expected_columns: Sequence[str],
    actual_columns: Iterable[str] | None,
) -> None:
    """Raise ValueError if a CSV file's header does not contain all expected canonical columns."""
    if actual_columns is None:
        raise ValueError(f"CSV file '{filepath}' is empty or missing a header row.")

    actual_list = [col.strip() for col in actual_columns]
    missing = [col for col in expected_columns if col not in actual_list]
    if missing:
        raise ValueError(
            f"Schema mismatch in '{filepath}': expected columns {list(expected_columns)}, "
            f"found {actual_list} (missing: {missing})."
        )


def validate_graph_dir(data_dir: str) -> None:
    """Validate that all 6 canonical CSV files exist in data_dir and match the expected headers."""
    for filename, expected_columns in CSV_SCHEMAS.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.isfile(filepath):
            raise FileNotFoundError(
                f"Required graph CSV '{filename}' not found in '{data_dir}'."
            )
        with open(filepath, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
        validate_csv_columns(filepath, expected_columns, header)
