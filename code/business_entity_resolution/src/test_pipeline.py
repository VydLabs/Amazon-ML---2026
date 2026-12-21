"""Small, fabricated fixtures check the pipeline without distributing any businesses."""

import unittest, tempfile, sys, subprocess, random
from pathlib import Path
import numpy as np
from resolve import macro, best_per_target, batches, PAIR
from verify import verify
import validate_submission as official


class PipelineTest(unittest.TestCase):
    def test_scoring(self):
        np.testing.assert_allclose(
            macro(
                np.array([0, 0, 1, 2]), np.array([0, 1, 0, 3]), np.array([0, 0, 0, 2])
            ),
            [1, 0, 0, 10 / 14],
        )
        np.testing.assert_array_equal(
            best_per_target(
                np.array([0, 0, 1, 1, 2]), np.array([0.2, 0.6, 0.5, 0.5, 0])
            ),
            [1, 2, 4],
        )
        rows = np.zeros(5, dtype=PAIR)
        rows["j"] = [0, 0, 1, 1, 2]
        self.assertEqual([len(a) for a in batches(rows, 1)], [2, 2, 1])

    def test_e2e(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for split, n in [("train", 450), ("test", 60)]:
                path = root / "dataset" / split
                path.mkdir(parents=True)
                gold = ["source1_entity_id\tmatched_entity_ids"]
                lines = {
                    k: ["entity_id\tbusiness_name\tbusiness_address\tcountry"]
                    for k in range(1, 4)
                }
                for i in range(n):
                    country = "NewCountry" if split == "test" else "CountryA"
                    name = f"Firm{i} Brand{i%10}"
                    addr = f"{i} West Road, City{i%7}"
                    lines[1].append(f"S1-{i}\t{name} Ltd\t{addr}\t{country}")
                    targets = []
                    if i % 5:
                        for k in [2, 3]:
                            lines[k].append(
                                f"S{k}-{i}\t{name}\t{i} West Rd, City{i%7}\t{country}"
                            )
                            targets.append(f"S{k}-{i}")
                    gold.append(f"S1-{i}\t" + ",".join(targets))
                lines[1].append("S1-alone\t\t\tOther")
                gold.append("S1-alone\t")
                for k, l in lines.items():
                    (path / f"{split}_source{k}.tsv").write_text("\n".join(l) + "\n")
                if split == "train":
                    (path / "train_ground_truth.tsv").write_text("\n".join(gold) + "\n")
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("resolve.py").resolve(),
                    "--threads",
                    "2",
                ],
                cwd=root,
                check=True,
            )
            data = root / "dataset/test"
            out = root / "output"
            a = out / "matching_results.tsv"
            b = out / "candidate_pairs.tsv"
            self.assertEqual(
                official.validate(str(a), str(b), str(data), True), ([], [])
            )
            self.assertEqual(verify(data, out, 20)[0], 61)
            self.assertIn("S1-alone\t\n", a.read_text())
            self.assertIn("S1-1\tS2-1,S3-1\n", a.read_text())
            lines = b.read_text().splitlines()
            lines[2] = "S1-1\t"
            b.write_text("\n".join(lines) + "\n")
            with self.assertRaises(ValueError):
                verify(data, out)


if __name__ == "__main__":
    unittest.main()
