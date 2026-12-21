"""Run the official checks in aligned chunks with a single complete target ID set."""

import argparse
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import validate_submission as v


def verify(data, out, chunk=75000):
    a, b = out / "matching_results.tsv", out / "candidate_pairs.tsv"
    warnings = []
    valid = v.load_match_targets(data, warnings)
    if warnings or valid is None:
        raise ValueError(warnings)
    rows = matches = pairs = singles = 0
    seen = set()
    with (data / "test_source1.tsv").open(encoding="utf8") as ref, a.open(
        encoding="utf8"
    ) as m, b.open(encoding="utf8") as c, TemporaryDirectory() as tmp:
        next(ref)
        hm, hc = next(m), next(c)
        while True:
            ids = [line.split("\t", 1)[0].strip() for line in islice(ref, chunk)]
            if not ids:
                break
            required = set(ids)
            if len(ids) != len(required) or not seen.isdisjoint(required):
                raise ValueError("S1 not unique")
            seen.update(required)
            errors = []

            def part(stream, header, expected, filename):
                path = Path(tmp) / filename
                with path.open("w", encoding="utf8") as file:
                    file.write(header)
                    file.writelines(islice(stream, len(ids)))
                return v.validate_id_list_file(
                    str(path), expected, expected[1], required, valid, errors
                )

            found = part(m, hm, v.MATCHING_HEADER, a.name)
            blocked = part(c, hc, v.CANDIDATE_HEADER, b.name)
            if errors:
                raise ValueError(errors[:10])
            for key in required:
                if not found[key] <= blocked[key]:
                    raise ValueError(f"{key} missing candidate")
                matches += len(found[key])
                pairs += len(blocked[key])
                singles += not found[key]
            rows += len(ids)
            del found, blocked
        if m.read(1) or c.read(1) or not rows:
            raise ValueError("Extra rows or empty input")
    print(
        f"PASS: {rows} S1 rows, {len(valid)} targets, {pairs} candidates, {matches} matches, {singles} empty predictions"
    )
    return rows, pairs, matches, singles


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-dir", type=Path, default=Path("dataset/test"))
    p.add_argument("--output", type=Path, default=Path("output"))
    args = p.parse_args()
    verify(args.test_dir, args.output)
