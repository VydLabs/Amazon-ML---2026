"""
Split training ground truth data at the Source-1 Entity level.

This script creates a deterministic train/validation split at the source1_entity_id level
to prevent data leakage across train and validation sets. Output split IDs are saved to
specified text files, one ID per line.
"""

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def read_source1_entity_ids(ground_truth_path: str) -> List[str]:
    """
    Read unique source1_entity_id values from the ground truth TSV file.

    Args:
        ground_truth_path: Path to the ground truth TSV file.

    Returns:
        List of unique source1_entity_id strings sorted deterministically.

    Raises:
        FileNotFoundError: If ground_truth_path does not exist.
        ValueError: If ground truth file is empty or improperly formatted.
    """
    path = Path(ground_truth_path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {ground_truth_path}")

    source1_ids = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            raise ValueError(f"Ground truth file is empty: {ground_truth_path}")

        for line_num, line in enumerate(f, start=2):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if not parts[0]:
                logger.warning(f"Line {line_num} has empty source1_entity_id")
                continue
            source1_ids.append(parts[0])

    if not source1_ids:
        raise ValueError(f"No valid source1_entity_id records found in {ground_truth_path}")

    # Sort set of IDs to guarantee deterministic base order across platforms
    unique_ids = sorted(set(source1_ids))
    logger.info(
        f"Read {len(source1_ids)} total records, {len(unique_ids)} unique source1_entity_ids from {ground_truth_path}"
    )
    return unique_ids


def create_split(
    entity_ids: List[str], val_fraction: float, seed: int
) -> Tuple[List[str], List[str]]:
    """
    Deterministically split entity IDs into train and validation sets.

    Args:
        entity_ids: List of unique source1_entity_id strings.
        val_fraction: Fraction of entities to assign to validation set (0.0 to 1.0).
        seed: Random seed for shuffling.

    Returns:
        Tuple of (train_ids, val_ids).

    Raises:
        ValueError: If val_fraction is outside [0.0, 1.0].
    """
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be between 0.0 and 1.0, got {val_fraction}")

    shuffled_ids = list(entity_ids)
    rng = random.Random(seed)
    rng.shuffle(shuffled_ids)

    num_total = len(shuffled_ids)
    num_val = int(round(num_total * val_fraction))
    num_train = num_total - num_val

    train_ids = shuffled_ids[:num_train]
    val_ids = shuffled_ids[num_train:]

    logger.info(
        f"Split completed: {len(train_ids)} train entities ({len(train_ids)/num_total:.2%}), "
        f"{len(val_ids)} val entities ({len(val_ids)/num_total:.2%}) with seed {seed}"
    )

    return train_ids, val_ids


def save_ids(ids: List[str], output_path: str) -> None:
    """
    Save list of entity IDs to a text file, one per line.

    Args:
        ids: List of entity ID strings.
        output_path: Path to the output text file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for entity_id in ids:
            f.write(f"{entity_id}\n")
    logger.info(f"Saved {len(ids)} IDs to {output_path}")


def parse_args(args=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Create deterministic train/validation split at Source-1 Entity level."
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="dataset/train/train_ground_truth.tsv",
        help="Path to ground truth TSV file (default: dataset/train/train_ground_truth.tsv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory where output ID files will be saved (default: output)",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.20,
        help="Validation set fraction between 0.0 and 1.0 (default: 0.20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible shuffling (default: 42)",
    )
    return parser.parse_args(args)


def main():
    args = parse_args()

    try:
        unique_ids = read_source1_entity_ids(args.ground_truth)
        train_ids, val_ids = create_split(
            entity_ids=unique_ids, val_fraction=args.val_fraction, seed=args.seed
        )

        train_path = os.path.join(args.output_dir, "train_ids.txt")
        val_path = os.path.join(args.output_dir, "val_ids.txt")

        save_ids(train_ids, train_path)
        save_ids(val_ids, val_path)

        logger.info("Split process completed successfully.")
    except Exception as e:
        logger.error(f"Error executing split: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
