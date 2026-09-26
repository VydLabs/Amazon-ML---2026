"""High-recall candidate generation for Source 1 to Sources 2/3."""

from __future__ import annotations

import argparse
import csv
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence, Set

try:
    from normalize import normalize_record
except ImportError:  # Supports importing as src.blocking from the project root.
    from .normalize import normalize_record


def _keys(record: Dict[str, object]) -> Set[str]:
    """Create complementary blocking keys; any one matching key is sufficient."""
    country = str(record["country"])
    name = str(record["name_clean"])
    tokens = tuple(record["name_tokens"])
    address_tokens = tuple(record["addr_tokens"])
    keys: Set[str] = set()
    if country and name:
        keys.add(f"country-name:{country}|{name}")
    if country and tokens:
        keys.add(f"country-name-tokens:{country}|{' '.join(tokens)}")
        keys.add(f"country-name-first:{country}|{tokens[0]}")
        for token in tokens:
            if len(token) >= 4:
                keys.add(f"country-name-token:{country}|{token[:5]}")
    if country and address_tokens:
        keys.add(f"country-address-token:{country}|{address_tokens[0]}")
        for token in address_tokens:
            if len(token) >= 5:
                keys.add(f"country-address-prefix:{country}|{token[:6]}")
    number = str(record["address_number"])
    if country and number:
        keys.add(f"country-number:{country}|{number}")
    return keys


def generate_candidates(
    source1_records: Iterable[Dict[str, object]],
    target_records: Iterable[Dict[str, object]],
) -> Dict[str, List[str]]:
    """Return one deduplicated, deterministic candidate list per Source 1 ID."""
    source1 = [normalize_record(record) for record in source1_records]
    targets = [normalize_record(record) for record in target_records]
    index: Dict[str, Set[str]] = defaultdict(set)
    for target in targets:
        target_id = str(target["entity_id"])
        for key in _keys(target):
            index[key].add(target_id)

    candidates: Dict[str, List[str]] = {}
    for record in source1:
        matched_ids: Set[str] = set()
        for key in _keys(record):
            matched_ids.update(index.get(key, set()))
        candidates[str(record["entity_id"])] = sorted(matched_ids)
    return candidates


def generate_cross_source_candidates(
    source1_records: Iterable[Dict[str, object]],
    source2_records: Iterable[Dict[str, object]],
    source3_records: Iterable[Dict[str, object]],
) -> Dict[str, List[str]]:
    """Generate candidates against Sources 2 and 3 without cross-target mixing."""
    source1 = list(source1_records)
    candidates2 = generate_candidates(source1, source2_records)
    candidates3 = generate_candidates(source1, source3_records)
    return {
        entity_id: sorted(set(candidates2[entity_id]) | set(candidates3[entity_id]))
        for entity_id in candidates2
    }


def write_candidate_pairs(candidates: Dict[str, Sequence[str]], path: Path) -> None:
    """Write the exact long-stage candidate contract required by the challenge."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["source1_entity_id", "candidate_entity_ids"])
        for source1_id, candidate_ids in candidates.items():
            writer.writerow([source1_id, ",".join(candidate_ids)])


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def iter_tsv(path: Path) -> Iterator[dict[str, str]]:
    """Yield TSV rows without loading a multi-hundred-MB source into memory."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def generate_candidate_file_streaming(
    source1_path: Path,
    source2_path: Path,
    source3_path: Path,
    output_path: Path,
) -> None:
    """Generate candidates with a disk-backed index for the full-size data."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerow(
            ["source1_entity_id", "candidate_entity_ids"]
        )
    with tempfile.TemporaryDirectory(prefix="entity_blocking_") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "blocking.sqlite3")
        try:
            connection.execute(
                "CREATE TABLE key_to_entity (block_key TEXT NOT NULL, entity_id TEXT NOT NULL, "
                "PRIMARY KEY (block_key, entity_id))"
            )
            for source_number, target_path in enumerate((source2_path, source3_path), 2):
                batch = []
                row_count = 0
                for raw_record in iter_tsv(target_path):
                    record = normalize_record(raw_record)
                    entity_id = str(record["entity_id"])
                    batch.extend((key, entity_id) for key in _keys(record))
                    row_count += 1
                    if len(batch) >= 10000:
                        connection.executemany(
                            "INSERT OR IGNORE INTO key_to_entity VALUES (?, ?)", batch
                        )
                        connection.commit()
                        batch.clear()
                    if row_count % 100000 == 0:
                        print(f"Indexed source{source_number}: {row_count:,} rows", flush=True)
                if batch:
                    connection.executemany(
                        "INSERT OR IGNORE INTO key_to_entity VALUES (?, ?)", batch
                    )
                    connection.commit()

            with output_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                for row_count, raw_record in enumerate(iter_tsv(source1_path), 1):
                    record = normalize_record(raw_record)
                    candidate_ids: Set[str] = set()
                    for key in _keys(record):
                        candidate_ids.update(
                            row[0]
                            for row in connection.execute(
                                "SELECT entity_id FROM key_to_entity WHERE block_key = ?",
                                (key,),
                            )
                        )
                    writer.writerow([record["entity_id"], ",".join(sorted(candidate_ids))])
                    if row_count % 100000 == 0:
                        print(f"Wrote source1 candidates: {row_count:,} rows", flush=True)
        finally:
            connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Source 1 candidate pairs.")
    parser.add_argument("--source1", type=Path, required=True)
    parser.add_argument("--source2", type=Path, required=True)
    parser.add_argument("--source3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_candidate_file_streaming(args.source1, args.source2, args.source3, args.output)


if __name__ == "__main__":
    main()