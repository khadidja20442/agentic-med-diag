# MedGraphRAG · RADAR reproduction and extension
**Generative AI course · 5th-year engineering · Academic year 2026**

This standalone academic evaluation package accompanies the existing MedGraphRAG application. It implements the observation-level logic of Hou et al.'s [RADAR (ACL 2025)](https://aclanthology.org/2025.acl-long.1279/) using real saved IU X-ray visual predictions and a training-only retrieval bank. The original application, interface and upstream flat-layout package are unchanged.

**Scope:** this is a controlled CPU adaptation, not a reproduction of the original BLIP-3 training or full radiology report generation. The saved nine-label classification vectors, saved MedGemma reports, and original 14-label RADAR results use different protocols. Do not interpret the difference as evidence that MedGraphRAG achieves higher clinical accuracy. This is a research prototype, not a clinically validated diagnostic system.

## Deliverables

- [Technical report (6 pages)](report/MedGraphRAG_RADAR_Report.pdf)
- [Results CSV](results/metrics.csv) · [Experiment JSON](results/experiment.json) · [Lexical scoring](results/lexical.json)
- [Interactive notebook](notebooks/demo.ipynb) · [Defense guide](ORAL_DEFENSE.md)
- [Model and paper mapping](src/model.py) · [Evaluation](src/baseline_eval.py) · [Amelioration](src/amelioration.py)
- [Pinned dependencies](requirements.txt) · [Configuration](configs/default.yaml)

## Reproduce the tables

Python 3.12.16 was used for the CPU experiment. In your existing project clone, run:

```bash
cd course_submission
python -m venv .venv
```

Activate the venv (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell). Then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_all.py --data /path/to/private_data
```

Use `--out results_repeat` to keep the checked-in results intact. Open `notebooks/demo.ipynb` in VS Code or Jupyter using that environment. Set `DATA` to your local folder.

Place the following **unaltered** artifacts from the team's private Drive `IU_Xray_project` in the *same local directory* (do not commit them):

| Private source directory | File |
|---|---|
| `processed/` | `combined_labels_masks.npz` |
| `processed/` | `data_splits.npz` |
| `processed/` | `IU_OR_fusion_val_test.csv` |
| `iu/` | `radgraph_v1.zip` |
| `iu/medgemma_final_holdout/testing_42_bf16/` | `medgemma_final_holdout_results.zip` |

The CLI verifies study identities and split membership, masks missing labels, checks the saved OR vector, and writes SHA-256 fingerprints. It trains no new large model and does not generate new reports. Set seed 42; top-K = 2; smoothing 0.05; paired 2,000-study-bootstrap resamples. CPU timing excludes model inference, data loading, and index creation; zero VRAM is specific to this CPU stage. The saved MedGemma descriptions were originally generated on a Tesla T4.

For the existing real live inference and R-GCN training, follow [LIVE_GPU_GUIDE.md](../LIVE_GPU_GUIDE.md) and [REAL_DATA_RESULTS.md](../REAL_DATA_RESULTS.md). With the private integration bundle already extracted, the documented graph retraining command is:

```bash
python -m medgraph_app.graph_learning --edges data/medgraph/train_edges.json --output data/medgraph/gnn_repeat --epochs 60
```

Run it from the repository root with the graph environment described in the integration guide. This is a separate historical result; the CPU mini-project CLI does not retrain the graph network.

## Key results

### Paper benchmark (IU X-RAY, Table 2)

| Metric | RADAR backbone | RADAR |
|---|---:|---:|
| BLEU-4 | .112 | .116 |
| ROUGE-L | .275 | .276 |
| RadGraph F1 | .236 | .237 |
| RadCliQ0 (lower is better) | 2.79 | 2.78 |
| CheXpert macro F1 (14 labels) | .269 | .325 |
| CheXpert micro F1 (14 labels) | .514 | .546 |

RADAR used 3,199 frontal IU studies for evaluation only. Our saved MedGemma text comparison uses 42 frozen image-holdout studies, including lateral views and reference findings plus impression, with a local lexical scorer. MedGemma 4B: BLEU-4 .0199, ROUGE-L .1419; MedGemma 1.5 4B: .0524, .1873. These are context-setting, **not a head-to-head reproduction**.

### Actual observation-level experiment (131 held-out IU studies, nine masked labels)

| Method | Macro F1 | Micro F1 |
|---|---:|---:|
| DenseNet121 | .5341 | .5986 |
| Saved MedGemma labels | .0611 | .1111 |
| PF agreement | .0333 | .0857 |
| PF + KL top-2 supplementary labels (RADAR proxy) | .1982 | .2885 |
| Deduplicated KL (exact same neighbors) | .1982 | .2885 |
| Candidate-restricted supplementary labels | .1912 | .2745 |
| Existing OR | .5421 | .6040 |
| Validation-calibrated evidence gate | .5421 | .6040 |

Agreement alone misses most true positive findings. Supplementary retrieval improves the agreement proxy (+.1649 macro F1), but introducing other-study observations also causes false positives. The validation-calibrated gate chooses the existing OR for all nine labels and skips retrieval: this is a meaningful improvement over the **RADAR-style proxy**, not an improvement over the project's existing OR. The direct gate alone slightly reduces macro F1. **Exact retrieval optimization:** deduplicating 131 queries into 36 unique expert profiles preserves every neighbor ID and every prediction, reduces median CPU retrieval latency from 0.06758 to 0.02549 ms/study (62.3%), and reduces measured allocation from 7.749 to 2.136 MiB (72.4%). Six software tests passed. This is a genuine efficiency gain without quality loss. Historical GraphRAG report F1 was .485 vs .519 for image+OR generation on a different saved snapshot; potential historical retrieval leakage prevents a strict claim. R-GCN link prediction AUC .8739 vs frequency baseline .7325 is a different task.

## Directory layout

```text
course_submission/
  README.md
  requirements.txt
  configs/default.yaml
  src/model.py
  src/baseline_eval.py
  src/amelioration.py
  src/report_metrics.py
  notebooks/demo.ipynb
  results/metrics.csv
  report/MedGraphRAG_RADAR_Report.pdf
  tests/test_proxy.py
  run_all.py
  ORAL_DEFENSE.md
```

The required structure is nested to preserve the upstream application's established layout. `results/reference_metrics.csv` holds published and historical values; fresh results are independently computed by the scripts. The exact paper evaluator, full MIMIC-CXR training, new LLM calls, and end-to-end GPU latency/VRAM are not reproduced here.

## References

Hou, W. et al., “RADAR: Enhancing Radiology Report Generation with Supplementary Knowledge Injection.” ACL 2025, pp. 26366–26381. [Paper](https://aclanthology.org/2025.acl-long.1279/).

MedGraphRAG original results: [historical evaluation notebook](../notebooks/evaluation_graphrag.ipynb), [real data results](../REAL_DATA_RESULTS.md), and [graph learning implementation](../medgraph_app/graph_learning.py).

To rebuild the PDF, install the optional pinned report-only dependency from `requirements-report.txt` and run `python report/build_report.py`.
