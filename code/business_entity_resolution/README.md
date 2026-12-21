# Reproduce the business matcher

Run from the repository or submission root containing code/ and Documentation_template.md. Use Linux x86-64 (or WSL2), Python 3.12 and g++ with OpenMP. Tested with GCC 14.2. Allow 8–12 GB RAM and 6 GB of scratch space beyond the extracted dataset. Lower --threads for smaller CPUs.

## Inputs

Extract the organizer's student_resource archive. Place its dataset directory at the root, or set DATA to its absolute path. Keep the original TSV order and headers. Expected files are train/train_source{1,2,3}.tsv, train/train_ground_truth.tsv and test/test_source{1,2,3}.tsv. No network access is used after dependency installation.

## Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
APP=code/business_entity_resolution
python -m pip install -r "$APP/requirements.txt"
python "$APP/src/test_pipeline.py"
DATA=dataset
python "$APP/src/resolve.py" --data "$DATA" --cache .work --output output --threads 8
python "$APP/src/verify.py" --test-dir "$DATA/test" --output output
```

The smoke test generates synthetic records including a new country, tests threshold scoring, singletons, ties, batch boundaries and both validators, and deliberately breaks candidate coverage to check rejection.

The main command overwrites intermediates and results. It builds retrieve.cpp and assemble.cpp, indexes references, creates labeled training pairs, fits a classifier, selects a threshold and predicts test links. Packed pairs occupy 40 bytes each. NumPy memory maps them and scores batches of roughly 500,000 without splitting target groups. The cache contains train.json (local metrics), train.ubj (model) and temporary data. It can be deleted after the run.

- output/matching_results.tsv contains one row per test reference, including empty predictions. This is the leaderboard file.
- output/candidate_pairs.tsv records the exact pairs scored by the model.
- verify.py runs the supplied validator functions on aligned blocks of 75,000 references with a global target ID set. It requires reference order by block and treats a missing candidate as fatal.

## Build a final package

Confirm your registered team name and roster in Documentation_template.md. Change the archive name to your registered name if needed. The command repeats validation, writes only the required files and checks their CRCs.

```bash
python code/business_entity_resolution/src/package.py --test-dir dataset/test --output output --archive VydLabs_submission.zip
```

The model is trained from scratch on the challenge records with Apache-2.0 XGBoost. No external lookup service, API key or GPU is required.
