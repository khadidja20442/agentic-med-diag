# 10-minute oral defense

## 0:00–3:00 · Live execution

Before the defense, put the five private files in one local directory and install the pinned requirements. From `course_submission/`:

```bash
python -m unittest discover -s tests -v
python run_all.py --data /path/to/private_data --out results_live
```

Open the notebook or `results_live/metrics.csv`. Explain that these are fresh calculations using real cached predictions, not new image inference. If the GPU model is prepared, separately run the existing MedGraphRAG application using the root README; do not claim an unavailable GPU is running.

## 3:00–5:00 · Architecture and engineering change

1. RADAR uses agreement between an expert classifier and a preliminary report, then KL-based supplementary finding retrieval and a second generation stage.
2. We keep the agreement and retrieval logic but adapt it to nine masked labels and existing DenseNet/MedGemma cached outputs; the retrieval bank contains only IU training profiles.
3. On 131 real held-out cases, PF-only F1 = .0333, PF + SF = .1982, existing OR = .5421. Validation-only calibration chooses OR for every label and avoids retrieval. This improves the proxy, not the deployed OR baseline.
4. Exact KL optimization: rank only 36 distinct test profiles rather than all 131 queries; every retrieved neighbor and output is unchanged. Median CPU retrieval time falls by 62.3% and allocation by 72.4%.
5. Explain a concrete failure: the simple gate removed one false positive scoliosis but also removed a true positive opacity. The historical GraphRAG generation had lower F1 than image+OR; retrieval can introduce unsupported or lost findings.

## 5:00–10:00 · Individual code walkthrough

| Question | Short explanation |
|---|---|
| What are the shapes? | Train profiles [2579,9], validation predictions [155,9], test predictions [131,9]; KL score matrix [B,2579]. |
| Why is the retrieval rank dot product with log(p)? | The query-only term of KL is constant across the candidate reports. Maximizing q log(p) minimizes KL. |
| What is the mask? | M=1 indicates the reference label is known; unknown labels are not counted as negatives in scoring. |
| Why seed 42? | It fixes paired bootstrap sampling; deterministic stable ranking resolves equal scores. |
| Why top-2? | The paper retrieved two reports; our profile proxy uses the same K. Larger K may add evidence or irrelevant findings. |
| What if the two sources disagree? | AND loses a candidate; OR retains either source; the gate can select a validation-validated rule per class. |
| Why not claim .542 vs .325 means better? | Different label sets (9 vs 14), output types, cohorts, training and evaluation protocols. |
| Why train-only retrieval? | A test report must not serve as a retrieved example or train artifact. |
| What does R-GCN AUC measure? | Ranking held-out graph triples against sampled unknown edges, not diagnosis/report quality. |
| What is the main future experiment? | Build a training-only graph index and regenerate paired reports with the same frozen VLM, official 14-label scorer and GPU profiling. |

## Team roles to verify

Git evidence in the report links actual commits from both members. Each student should explain and review her own work; do not present the newly prepared evaluation code as an independently authored historical contribution. Confirm responsibilities before defense.
