# Amazon ML Challenge 2026 · Business entity resolution

Given one reference business, which records from two other sources describe the same business? This project resolves noisy names and addresses at scale and can return zero, one or many matches per reference.

**Local holdout macro F0.5 · 0.9073** across 220,773 training references. The hidden test set has no public labels. This is a local estimate, not a leaderboard score.

[Original challenge](CHALLENGE.md) · [Method and error analysis](Documentation_template.md) · [Run instructions](code/business_entity_resolution/README.md) · [Metrics](metrics.json)

## Full test run

| Stage | Count |
| --- | ---: |
| Reference businesses | 1,732,544 |
| Searchable records | 9,969,589 |
| Candidate pairs scored | 27,735,195 |
| Links accepted | 5,450,748 |
| References left unmatched | 115,844 |

The C++ index retrieves up to three references for each incoming record. A Python XGBoost model compares 32 features, including name and address similarity, number conflicts and retrieval rank. The highest scoring reference wins only if it clears 0.63. The model can abstain when the evidence is weak.

## Quick start

Use Linux or WSL2 with Python 3.12, g++ and OpenMP. Extract the challenge dataset into dataset/ first. Only the tests run without the dataset.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
APP=code/business_entity_resolution
python -m pip install -r "$APP/requirements.txt"
python "$APP/src/test_pipeline.py"
python "$APP/src/resolve.py" --threads 8
python "$APP/src/verify.py"
python "$APP/src/package.py" --archive VydLabs_submission.zip
```

The leaderboard takes output/matching_results.tsv. The final ZIP also includes output/candidate_pairs.tsv, runnable code and the methodology. Confirm your registered team details before submitting. Raw data, model caches and generated predictions are excluded from Git.

## How to read the results

The training split covers India and the US. France adds 259,452 test references. The pipeline accepts unseen country labels, but French performance is unmeasured. Candidate generation retained 91.18% of holdout links, so improving retrieval is the most promising next experiment.

[Source code](code/business_entity_resolution/src) contains the active implementation. The original prototype and sample outputs are preserved in [the earlier revision](https://github.com/VydLabs/Amazon-ML---2026/tree/74f9ecdac404f148b63542f3ef15071e797b4e11). The organizer's validator remains in [utils](utils/validate_submission.py).
