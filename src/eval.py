"""
Official Evaluation Logic for Business Entity Resolution.

Computes the macro-averaged F0.5 score per Source-1 entity across ground truth
and prediction sets.

F0.5 formula:
    F0.5 = (1.25 * precision * recall) / (0.25 * precision + recall)

No-match / singleton cases:
    - Empty prediction + empty ground truth -> F0.5 = 1.0
    - Non-empty prediction + empty ground truth -> F0.5 = 0.0
    - Empty prediction + non-empty ground truth -> F0.5 = 0.0
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_matched_ids(
    matched_input: Union[str, Set[str], List[str], Tuple[str, ...], None]
) -> Set[str]:
    """
    Parse a matched_entity_ids representation into a set of clean entity ID strings.

    Args:
        matched_input: Comma-separated string, set/list/tuple of ID strings, or None.

    Returns:
        Set of non-empty entity ID strings.
    """
    if matched_input is None:
        return set()

    if isinstance(matched_input, (set, list, tuple)):
        result = set()
        for item in matched_input:
            if item is not None:
                item_str = str(item).strip()
                if item_str and item_str.lower() != "nan":
                    result.add(item_str)
        return result

    if isinstance(matched_input, str):
        cleaned = matched_input.strip()
        if not cleaned or cleaned.lower() == "nan":
            return set()
        return {item.strip() for item in cleaned.split(",") if item.strip()}

    return set()


def f05_score(
    pred: Union[str, Set[str], List[str], Tuple[str, ...], None],
    gt: Union[str, Set[str], List[str], Tuple[str, ...], None],
) -> float:
    """
    Calculate per-entity F0.5 score between predicted and ground-truth entity ID sets.

    Args:
        pred: Predicted matched_entity_ids (string, set, list, or None).
        gt: Ground-truth matched_entity_ids (string, set, list, or None).

    Returns:
        F0.5 score float between 0.0 and 1.0.
    """
    pred_set = parse_matched_ids(pred)
    gt_set = parse_matched_ids(gt)

    # Handle singleton / empty ground-truth case
    if len(gt_set) == 0:
        if len(pred_set) == 0:
            return 1.0  # Correctly predicted no matches
        else:
            return 0.0  # False positive predictions for singleton entity

    # If ground truth is non-empty but prediction is empty
    if len(pred_set) == 0:
        return 0.0

    # Non-empty prediction and ground truth
    tp = len(pred_set & gt_set)
    if tp == 0:
        return 0.0

    precision = tp / len(pred_set)
    recall = tp / len(gt_set)

    denominator = 0.25 * precision + recall
    if denominator == 0.0:
        return 0.0

    return (1.25 * precision * recall) / denominator


def macro_f05(
    ground_truth: Dict[str, Any],
    predictions: Dict[str, Any],
    keys: Optional[Iterable[str]] = None,
) -> float:
    """
    Compute the macro-averaged F0.5 score across Source-1 entities.

    Args:
        ground_truth: Dict mapping source1_entity_id to ground truth matched IDs.
        predictions: Dict mapping source1_entity_id to predicted matched IDs.
        keys: Optional iterable of source1_entity_id keys to evaluate over.
              If None, evaluates over all keys in ground_truth.

    Returns:
        Macro-averaged F0.5 score float.
    """
    eval_keys = set(keys) if keys is not None else set(ground_truth.keys())

    if not eval_keys:
        logger.warning("No entity keys provided for macro_f05 evaluation.")
        return 0.0

    scores: List[float] = []
    for entity_id in eval_keys:
        gt_val = ground_truth.get(entity_id)
        pred_val = predictions.get(entity_id)
        score = f05_score(pred_val, gt_val)
        scores.append(score)

    return sum(scores) / len(scores)


def load_tsv(tsv_path: Union[str, Path]) -> Dict[str, Set[str]]:
    """
    Helper function to load a TSV file with format:
    source1_entity_id <tab> matched_entity_ids

    Args:
        tsv_path: Path to TSV file.

    Returns:
        Dict mapping source1_entity_id to set of matched entity IDs.
    """
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {tsv_path}")

    data: Dict[str, Set[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            s1_id = parts[0].strip()
            matched_str = parts[1] if len(parts) > 1 else ""
            data[s1_id] = parse_matched_ids(matched_str)
    return data


def load_id_list(txt_path: Union[str, Path]) -> Set[str]:
    """
    Load entity IDs from a plain text file (one ID per line).

    Args:
        txt_path: Path to text file.

    Returns:
        Set of entity ID strings.
    """
    path = Path(txt_path)
    if not path.is_file():
        raise FileNotFoundError(f"ID list file not found: {txt_path}")

    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def run_self_tests() -> None:
    """Run self-tests verifying required evaluation cases."""
    print("Running self-tests for src/eval.py...")

    # Case 1: Exact match
    score = f05_score({"S2-1", "S3-1"}, {"S2-1", "S3-1"})
    assert abs(score - 1.0) < 1e-6, f"Exact match expected 1.0, got {score}"
    print("  [PASS] Exact match score:", score)

    # Case 2: Partial match (Precision 1.0, Recall 0.5 -> F0.5 = 5/6 ~= 0.833333)
    score = f05_score({"S2-1"}, {"S2-1", "S3-1"})
    expected_partial = (1.25 * 1.0 * 0.5) / (0.25 * 1.0 + 0.5)  # 5/6
    assert abs(score - expected_partial) < 1e-6, f"Partial match expected {expected_partial}, got {score}"
    print(f"  [PASS] Partial match score: {score:.6f}")

    # Case 3: Wrong match (TP = 0 -> F0.5 = 0.0)
    score = f05_score({"S2-999"}, {"S2-1", "S3-1"})
    assert abs(score - 0.0) < 1e-6, f"Wrong match expected 0.0, got {score}"
    print("  [PASS] Wrong match score:", score)

    # Case 4: Empty ground truth + empty prediction -> F0.5 = 1.0
    score = f05_score("", "")
    assert abs(score - 1.0) < 1e-6, f"Empty GT + Empty Pred expected 1.0, got {score}"
    print("  [PASS] Empty GT + Empty Pred score:", score)

    # Case 5: Empty ground truth + non-empty prediction -> F0.5 = 0.0
    score = f05_score("S2-1,S3-1", "")
    assert abs(score - 0.0) < 1e-6, f"Empty GT + Non-empty Pred expected 0.0, got {score}"
    print("  [PASS] Empty GT + Non-empty Pred score:", score)

    # Case 6: Non-empty ground truth + empty prediction -> F0.5 = 0.0
    score = f05_score("", "S2-1,S3-1")
    assert abs(score - 0.0) < 1e-6, f"Non-empty GT + Empty Pred expected 0.0, got {score}"
    print("  [PASS] Non-empty GT + Empty Pred score:", score)

    # Case 7: Macro F0.5 calculation across multiple entities
    gt = {
        "E1": "S2-1,S3-1",   # Exact match (1.0)
        "E2": "",            # Empty GT + Empty Pred (1.0)
        "E3": "S2-10,S3-20", # Wrong match (0.0)
        "E4": "",            # Empty GT + Non-empty Pred (0.0)
    }
    preds = {
        "E1": "S2-1,S3-1",
        "E2": "",
        "E3": "S2-999",
        "E4": "S2-555",
    }
    macro_score = macro_f05(gt, preds)
    expected_macro = (1.0 + 1.0 + 0.0 + 0.0) / 4.0  # 0.50
    assert abs(macro_score - expected_macro) < 1e-6, f"Macro F0.5 expected {expected_macro}, got {macro_score}"
    print(f"  [PASS] Macro F0.5 multi-entity score: {macro_score:.6f}")

    print("All self-tests passed successfully!")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Macro F0.5 per Source-1 entity.")
    parser.add_argument("--ground-truth", type=str, help="Path to ground truth TSV file")
    parser.add_argument("--predictions", type=str, help="Path to predictions TSV file")
    parser.add_argument(
        "--filter-ids",
        type=str,
        help="Optional text file containing subset of source1_entity_ids to evaluate",
    )
    parser.add_argument("--run-self-test", action="store_true", help="Run internal self-tests")

    args = parser.parse_args()

    if args.run_self_test or len(sys.argv) == 1:
        run_self_tests()
        if len(sys.argv) == 1:
            return

    if args.ground_truth and args.predictions:
        gt_data = load_tsv(args.ground_truth)
        pred_data = load_tsv(args.predictions)

        filter_keys = None
        if args.filter_ids:
            filter_keys = load_id_list(args.filter_ids)
            logger.info(f"Loaded {len(filter_keys)} filter entity IDs from {args.filter_ids}")

        score = macro_f05(gt_data, pred_data, keys=filter_keys)
        eval_count = len(filter_keys) if filter_keys is not None else len(gt_data)
        print(f"Macro F0.5 Score ({eval_count} entities): {score:.6f}")


if __name__ == "__main__":
    main()
