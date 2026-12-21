"""Validate the two output files and build the challenge archive from a clean allowlist."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from verify import verify

ROOT = Path(__file__).resolve().parents[3]
CODE = Path("code/business_entity_resolution")
SOURCES = ("assemble.cpp", "retrieve.cpp", "resolve.py", "verify.py",
           "validate_submission.py", "test_pipeline.py", "package.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-dir", type=Path, default=Path("dataset/test"))
    p.add_argument("--output", type=Path, default=Path("output"))
    p.add_argument("--archive", type=Path, default=Path("VydLabs_submission.zip"))
    args = p.parse_args()
    if args.archive.suffix != ".zip":
        p.error("archive must end with .zip")
    verify(args.test_dir, args.output)
    files = [Path("Documentation_template.md"), CODE / "README.md", CODE / "requirements.txt"]
    files.extend(CODE / "src" / f for f in SOURCES)
    with ZipFile(args.archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for path in files:
            z.write(ROOT / path, str(path))
        for name in ("matching_results.tsv", "candidate_pairs.tsv"):
            z.write(args.output / name, "output/" + name)
    with ZipFile(args.archive) as z:
        error = z.testzip()
        if error:
            raise ValueError(f"Failed CRC check for {error}")
    print("Verified", args.archive)


if __name__ == "__main__":
    main()
