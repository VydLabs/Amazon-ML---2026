# Amazon ML Challenge 2026 · Business entity resolution

**Project** VydLabs / Amazon-ML---2026  
**Contributors** [Repository contributors](https://github.com/VydLabs/Amazon-ML---2026/graphs/contributors)  
**Run date** 21 December 2026

## 1. Executive summary

For each business in Source 1, we need every corresponding record from Sources 2 and 3. There are over 17 trillion possible test pairs. A reverse index narrows those to 27.74 million comparisons. A boosted tree classifier selects 5.45 million links, leaving 115,844 reference businesses with no predicted match.

## 2. Methodology

### Data profile

| Split | Reference businesses | Source 2 | Source 3 |
| --- | ---: | ---: | ---: |
| Train | 2,206,821 | 5,034,616 | 5,285,603 |
| Test | 1,732,544 | 4,887,273 | 5,082,316 |

Neither reference file had empty names or addresses. Training covers India and the US. Test includes 259,452 French reference records, and 40,789 test reference names contain non-ASCII characters. Country is a blocking key with no fixed vocabulary. We normalize punctuation, case, common accented letters, address abbreviations and business suffixes while retaining other scripts. Character comparisons operate on UTF-8 bytes, which limits robustness across scripts.

There are 123,247 training references with no true link. A forced assignment would lose all of these points. The training label join also checks that each linked target has one owner. We use that pattern at inference, allowing many targets per reference and at most one reference per target.

### Evaluation design

Seed 2026 assigns references to ten folds. Eight folds supply examples, one selects the threshold and one measures performance. From about one million sampled target groups we exclude held-out owners and candidate references from fitting. This leaves 2,030,576 pairs including 538,692 positives. ID strings are join keys only. The unsupervised retrieval index and competing candidates span all training folds, so this evaluates held-out references in a shared catalog. It does not measure transfer to an entirely new country.

## 3. Candidate generation

Index Source 1 once per split. Stream the other sources in batches of 32,768. Each query votes for references using compact names and addresses, individual tokens, five-byte name and seven-byte address fragments, paired name words and combinations of name and address words. This lets a partial address retrieve a record even if the full name differs.

We hash the keys into 2²⁵ slots, skip extremely frequent slots and give rarer evidence more weight. Hash collisions can introduce irrelevant candidates. After the country check, retain up to three references per target scoring at least 1/7 of the strongest vote. The model scores exactly these pairs. Regrouping them by reference produces candidate_pairs.tsv.

Training yielded 29,085,695 candidates and test yielded 27,735,195. The holdout retained 91.18% of known links before classification. This is the recall ceiling for the current model.

## 4. Matching model

For each of name and address, 14 measures capture normalized equality, bounded longest common subsequence, length ratio, token overlap, directional containment, shared character coverage, longest common token, first and last character agreement, first word agreement and numeric overlap or conflict. Four further features capture retrieval strength, relative strength, rank and total name length.

XGBoost (Apache-2.0) fits 130 binary logistic trees of maximum depth 7 with histogram splits, learning rate 0.145 and minimum child weight 8. The entire ensemble has at most 33,150 nodes. No pretrained weights, business lookups, geocoding or extra records are used.

Keep the highest scoring reference per target, breaking ties by retrieval order. Search thresholds 0.10 through 0.99 in steps of 0.01 on the calibration fold. Choose 0.63 and freeze the model. For each reference compute 5 × TP / (4 × predicted + true), awarding 1 for two empty lists. Average over every reference.

## 5. Results and error analysis

| Local split | References | Macro F0.5 | Candidate recall |
| --- | ---: | ---: | ---: |
| Calibration | 220,563 | 0.907029 | 91.12% |
| Holdout | 220,773 | 0.907303 | 91.18% |

On the holdout, 640,792 links were correct and 20,292 were false positives. Pooled link precision was 96.93% and recall was 83.70%. These pooled rates answer a different question from the per-business score.

- **Wrong merges.** Of 12,241 references with no links, 10,711 were correctly left empty. The other 1,530 received at least one spurious match. Similar names at shared addresses are a plausible failure mode.
- **Missed links.** Of 124,822 missed links, 67,544 never reached the classifier. Another 57,278 lost to another candidate or failed the threshold. Changing the threshold alone cannot recover the first group.

## 6. Conclusion

The largest measured loss comes from candidate generation. A useful next experiment would expand retrieval only for targets with weak top votes and track both recall and false merges. Test accuracy remains unknown, especially for French text.

## Appendix · Reproduction

Follow code/business_entity_resolution/README.md. Run src/resolve.py to compile the C++ helpers, generate candidates, train, evaluate and write both TSVs. Run src/verify.py for full ID checks or src/package.py to validate and build the archive. The original validator is included in src/validate_submission.py.
