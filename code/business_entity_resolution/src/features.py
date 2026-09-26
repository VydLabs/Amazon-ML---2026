"""Pairwise feature engineering for candidate business matches.

The module depends only on the normalized records produced by normalize.py.
It supports both an in-memory Python API for small experiments and a streaming
CLI for large candidate files.
"""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Sequence

try:
    from normalize import normalize_record
except ImportError:  # Supports importing as src.features from the project root.
    from .normalize import normalize_record


FEATURE_COLUMNS = [
    "name_exact",
    "name_similarity",
    "name_token_jaccard",
    "name_token_overlap",
    "address_exact",
    "address_similarity",
    "address_token_jaccard",
    "address_token_overlap",
    "address_number_match",
    "country_match",
    "name_length_diff",
    "address_length_diff",
]
OUTPUT_COLUMNS = ["source1_entity_id", "candidate_entity_id", *FEATURE_COLUMNS]


def _jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def _overlap(left: Sequence[str], right: Sequence[str]) -> float:
    left_set, right_set = set(left), set(right)
    smaller = min(len(left_set), len(right_set))
    return len(left_set & right_set) / smaller if smaller else 0.0


def _similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def pair_features(source1: Mapping[str, object], candidate: Mapping[str, object]) -> Dict[str, float]:
    """Compute deterministic numeric features for one normalized record pair."""
    name_left, name_right = str(source1["name_clean"]), str(candidate["name_clean"])
    addr_left, addr_right = str(source1["addr_clean"]), str(candidate["addr_clean"])
    name_tokens_left = tuple(source1["name_tokens"])
    name_tokens_right = tuple(candidate["name_tokens"])
    addr_tokens_left = tuple(source1["addr_tokens"])
    addr_tokens_right = tuple(candidate["addr_tokens"])
    number_left, number_right = str(source1["address_number"]), str(candidate["address_number"])
    return {
        "name_exact": float(bool(name_left and name_left == name_right)),
        "name_similarity": _similarity(name_left, name_right),
        "name_token_jaccard": _jaccard(name_tokens_left, name_tokens_right),
        "name_token_overlap": _overlap(name_tokens_left, name_tokens_right),
        "address_exact": float(bool(addr_left and addr_left == addr_right)),
        "address_similarity": _similarity(addr_left, addr_right),
        "address_token_jaccard": _jaccard(addr_tokens_left, addr_tokens_right),
        "address_token_overlap": _overlap(addr_tokens_left, addr_tokens_right),
        "address_number_match": float(bool(number_left and number_left == number_right)),
        "country_match": float(str(source1["country"]) == str(candidate["country"])),
        "name_length_diff": float(abs(len(name_left) - len(name_right))),
        "address_length_diff": float(abs(len(addr_left) - len(addr_right))),
    }


def feature_row(source1: Mapping[str, object], candidate: Mapping[str, object]) -> Dict[str, object]:
    """Return the shared long-format feature row contract."""
    values = pair_features(source1, candidate)
    return {
        "source1_entity_id": source1["entity_id"],
        "candidate_entity_id": candidate["entity_id"],
        **values,
    }


def generate_feature_rows(
    source1_records: Iterable[Mapping[str, object]],
    target_records: Iterable[Mapping[str, object]],
    candidates: Mapping[str, Sequence[str]],
) -> Iterator[Dict[str, object]]:
    """Yield feature rows for candidates, preserving candidate list order."""
    source1 = {str(row["entity_id"]): normalize_record(row) for row in source1_records}
    targets = {str(row["entity_id"]): normalize_record(row) for row in target_records}
    for source1_id, candidate_ids in candidates.items():
        left = source1[source1_id]
        for candidate_id in candidate_ids:
            if candidate_id in targets:
                yield feature_row(left, targets[candidate_id])


def read_tsv(path: Path) -> Iterator[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def read_candidates(path: Path) -> Iterator[tuple[str, list[str]]]:
    for row in read_tsv(path):
        candidate_ids = [value for value in row["candidate_entity_ids"].split(",") if value]
        yield row["source1_entity_id"], candidate_ids


def _write_header(writer: csv.writer, include_label: bool = False) -> None:
    columns = ["source1_entity_id", "candidate_entity_id", *FEATURE_COLUMNS]
    writer.writerow([*columns, "label"] if include_label else columns)


def write_feature_table(
    source1_path: Path,
    source2_path: Path,
    source3_path: Path,
    candidate_path: Path,
    output_path: Path,
    ground_truth_path: Path | None = None,
) -> None:
    """Build a feature table while keeping target records in a temporary SQLite DB."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="entity_features_") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "records.sqlite3")
        try:
            connection.execute("CREATE TABLE records (entity_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            import json

            for target_path in (source2_path, source3_path):
                connection.executemany(
                    "INSERT INTO records VALUES (?, ?)",
                    ((row["entity_id"], json.dumps(normalize_record(row))) for row in read_tsv(target_path)),
                )
                connection.commit()
            if ground_truth_path is not None:
                connection.execute(
                    "CREATE TABLE truth (source1_entity_id TEXT NOT NULL, candidate_entity_id TEXT NOT NULL, "
                    "PRIMARY KEY (source1_entity_id, candidate_entity_id))"
                )
                truth_batch = []
                for row in read_tsv(ground_truth_path):
                    truth_batch.extend(
                        (row["source1_entity_id"], candidate_id)
                        for candidate_id in row["matched_entity_ids"].split(",")
                        if candidate_id
                    )
                    if len(truth_batch) >= 10000:
                        connection.executemany("INSERT OR IGNORE INTO truth VALUES (?, ?)", truth_batch)
                        connection.commit()
                        truth_batch.clear()
                if truth_batch:
                    connection.executemany("INSERT OR IGNORE INTO truth VALUES (?, ?)", truth_batch)
                    connection.commit()
            source1 = {row["entity_id"]: normalize_record(row) for row in read_tsv(source1_path)}
            with output_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                _write_header(writer, ground_truth_path is not None)
                for source1_id, candidate_ids in read_candidates(candidate_path):
                    left = source1.get(source1_id)
                    if left is None:
                        continue
                    for candidate_id in candidate_ids:
                        result = connection.execute(
                            "SELECT payload FROM records WHERE entity_id = ?", (candidate_id,)
                        ).fetchone()
                        if result is None:
                            continue
                        right = json.loads(result[0])
                        values = pair_features(left, right)
                        output = [source1_id, candidate_id, *(values[column] for column in FEATURE_COLUMNS)]
                        if ground_truth_path is not None:
                            label = connection.execute(
                                "SELECT 1 FROM truth WHERE source1_entity_id = ? AND candidate_entity_id = ?",
                                (source1_id, candidate_id),
                            ).fetchone()
                            output.append(1 if label else 0)
                        writer.writerow(output)
        finally:
            connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features for candidate entity pairs.")
    parser.add_argument("--source1", type=Path, required=True)
    parser.add_argument("--source2", type=Path, required=True)
    parser.add_argument("--source3", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path)
    args = parser.parse_args()
    write_feature_table(
        args.source1,
        args.source2,
        args.source3,
        args.candidates,
        args.output,
        args.ground_truth,
    )


if __name__ == "__main__":
    main()
