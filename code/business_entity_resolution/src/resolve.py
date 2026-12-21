"""Train, calibrate, evaluate, and score in bounded batches. Run from the project root."""

from pathlib import Path
import argparse
import json
import os
import subprocess
import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
PAIR = np.dtype([("i", "<u4"), ("j", "<u4"), ("x", "u1", 32)])
MISSING = np.iinfo(np.uint32).max


def macro(n, predicted, correct):
    """F0.5 = 5 TP / (true count + 4 predicted count), including empty/empty."""
    denom = n + 4 * predicted
    return np.divide(5.0 * correct, denom, out=np.ones(len(n)), where=denom != 0)


def batches(data, step=500000):
    # Never split the up-to-three candidates for a target across score batches.
    start = 0
    while start < len(data):
        end = min(start + step, len(data))
        while end < len(data) and data["j"][end - 1] == data["j"][end]:
            end += 1
        yield data[start:end]
        start = end


def best_per_target(ids, scores):
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    high = np.maximum.reduceat(scores, starts)
    win = scores == np.repeat(high, np.diff(np.r_[starts, len(ids)]))
    # Resolve exact ties in original blocking order.
    return np.minimum.reduceat(
        np.where(win, np.arange(len(scores)), len(scores)), starts
    )


def pairs(base):
    path = Path(str(base) + ".bin")
    if path.stat().st_size % PAIR.itemsize:
        raise ValueError("Truncated pair file")
    return (
        np.memmap(path, dtype=PAIR, mode="r")
        if path.stat().st_size
        else np.empty(0, dtype=PAIR)
    )


def learn(base, threads):
    truth = np.fromfile(str(base) + ".count", dtype="<u4")
    owner = np.fromfile(str(base) + ".owner", dtype="<u4")
    data = pairs(base)
    rng = np.random.default_rng(2026)
    fold = rng.integers(0, 10, len(truth), dtype=np.uint8)
    sample = rng.random(len(owner)) < min(1.0, 1000000 / max(1, len(owner)))
    assigned = owner != MISSING
    sample[assigned] &= fold[owner[assigned]] >= 2
    parts = []
    labels = []
    for block in batches(data):
        ok = (fold[block["i"]] >= 2) & sample[block["j"]]
        parts.append(block["x"][ok])
        labels.append(owner[block["j"][ok]] == block["i"][ok])
    features = np.concatenate(parts)
    y = np.concatenate(labels)
    del parts, labels
    if len(np.unique(y)) < 2:
        raise ValueError("Need both positive and negative blocked training examples")
    print("Fitting on", len(y), "pairs, positives", y.sum(), flush=True)
    model = xgb.XGBClassifier(
        n_estimators=130,
        max_depth=7,
        learning_rate=0.145,
        min_child_weight=8,
        tree_method="hist",
        max_bin=128,
        reg_lambda=2,
        random_state=2026,
        n_jobs=threads,
        objective="binary:logistic",
    )
    model.fit(features, y)
    model.save_model(str(base) + ".ubj")
    del features
    # Obtain validation decisions under competition from all S1 references.
    # Only score target groups containing at least one tune/evaluation candidate.
    hits = np.zeros(len(truth), dtype=np.int32)
    evaluated = []
    for block in batches(data):
        i = block["i"]
        j = block["j"]
        np.add.at(hits, i[i == owner[j]], 1)
        starts = np.r_[0, np.flatnonzero(j[1:] != j[:-1]) + 1]
        choose = np.repeat(
            np.minimum.reduceat(fold[i], starts) < 2, np.diff(np.r_[starts, len(j)])
        )
        if not choose.any():
            continue
        b = block[choose]
        prob = model.predict_proba(b["x"])[:, 1]
        pos = best_per_target(b["j"], prob)
        pos = pos[fold[b["i"][pos]] < 2]
        ids = b["i"][pos]
        evaluated.append((ids, prob[pos], ids == owner[b["j"][pos]]))
    idx, prob, ok = [np.concatenate(v) for v in zip(*evaluated)]

    def measure(c):
        mask = fold == c
        actual = truth[mask].astype(np.int64)
        select = fold[idx] == c
        # Dense local indices make threshold evaluation inexpensive.
        local = np.cumsum(mask)[idx[select]] - 1
        score = prob[select]
        is_true = ok[select]

        def stats(t):
            use = score >= t
            pred = np.bincount(local[use], minlength=len(actual))
            tp = np.bincount(local[use & is_true], minlength=len(actual))
            return dict(
                threshold=float(t),
                macro_f05=float(macro(actual, pred, tp).mean()),
                references=len(actual),
                true_links=int(actual.sum()),
                candidate_recall=float(hits[mask].sum() / max(1, actual.sum())),
                true_positive=int(tp.sum()),
                false_positive=int(pred.sum() - tp.sum()),
                false_negative=int(actual.sum() - tp.sum()),
                blocked_out=int(actual.sum() - hits[mask].sum()),
                singletons=int((actual == 0).sum()),
                correct_empty=int(((actual == 0) & (pred == 0)).sum()),
            )

        return stats

    tune = measure(0)
    tuned = max(
        (tune(i / 100) for i in range(10, 100)),
        key=lambda d: (d["macro_f05"], -abs(d["threshold"] - 0.6)),
    )
    test = measure(1)(tuned["threshold"])
    metrics = dict(
        fit_pairs=len(y),
        training_candidates=len(data),
        fit_positives=int(y.sum()),
        calibration=tuned,
        holdout=test,
    )
    print(json.dumps(metrics, indent=2), flush=True)
    Path(str(base) + ".json").write_text(json.dumps(metrics, indent=2) + "\n")
    return model, tuned["threshold"]


def infer(model, threshold, base):
    data = pairs(base)
    with open(str(base) + ".keep", "wb") as out:
        for block in batches(data):
            prob = model.predict_proba(block["x"])[:, 1]
            pos = best_per_target(block["j"], prob)
            flags = np.zeros(len(block), dtype="u1")
            flags[pos] = prob[pos] >= threshold
            flags.tofile(out)
    if Path(str(base) + ".keep").stat().st_size != len(data):
        raise ValueError("Decision count mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("dataset"))
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--cache", type=Path, default=Path(".work"))
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    cache = args.cache.resolve()
    for path in (cache, args.output):
        path.mkdir(exist_ok=True, parents=True)
    for name in ["retrieve", "assemble"]:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                HERE / (name + ".cpp"),
                "-o",
                cache / name,
            ],
            check=True,
        )
    for split in ("train", "test"):
        base = cache / split
        files = [args.data / split / f"{split}_source{i}.tsv" for i in range(1, 4)]
        subprocess.run(
            [cache / "retrieve", *files, base],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": str(args.threads)},
        )
        if split == "train":
            subprocess.run(
                [
                    cache / "assemble",
                    "labels",
                    base,
                    args.data / "train/train_ground_truth.tsv",
                ],
                check=True,
            )
            model, t = learn(base, args.threads)
        else:
            infer(model, t, base)
            subprocess.run(
                [cache / "assemble", "output", base, args.output], check=True
            )


if __name__ == "__main__":
    main()
