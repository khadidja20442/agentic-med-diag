> **New interface and GPU setup:** [LIVE_GPU_GUIDE.md](LIVE_GPU_GUIDE.md) supersedes the old overlay installation steps for the published integration branch.

# MedGraphRAG — integration overlay

**Update, 14 December 2026:** read `REAL_DATA_RESULTS.md` first. This release includes the trained R-GCN, the selected DenseNet weights and matching thresholds, real evaluations, and a working partial research replay. The instructions below describe the original design and the steps for a complete, reviewed live GPU run; placeholder filenames should be replaced with the actual included files as specified in the update.

**Research prototype only. Not a medical device or validated diagnostic system.**
Base: `khadidja20442/agentic-med-diag`, main commit `140ab578d37b1e39eb1e04e84b7384b16c1de551` inspected on 14 December 2026. The overlay does not overwrite `am_diag`, notebooks, original Neo4j entities, or model outputs. It changes only three frontend files and adds a separate `medgraph_app` package. It does not contain the original frontend's assets or fonts: retain the assets in your uploaded `frontend(3).zip`.

## 1. Install on Windows (PowerShell)

Start from a clean branch of the existing repository. Extract your original `frontend(3).zip` at its root first, so `frontend/assets/` exists. Extract the integration overlay at the same root (accept replacement of `frontend/index.html`, `app.js`, `style.css`). Do not replace your `.env` or data folders.

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/medgraph-system-integration
# After extracting the original frontend and overlay:
py -3.11 -m venv .venv-medgraph
.\.venv-medgraph\Scripts\python.exe -m pip install -r requirements-medgraph.txt
.\.venv-medgraph\Scripts\python.exe -m pip install pytest httpx
```

If Python 3.11 is unavailable, use an installed supported Python (3.11/3.12 recommended). The integration venv is separate from the repository's uv environment; do not replace the upstream dependency lock. On macOS use `python3 -m venv .venv-medgraph` and `.venv-medgraph/bin/python`.

Keep real patient data, API tokens, local archives, model checkpoints and test outputs outside Git. Before committing use `git status --short` and stage only source files. Do not commit `frontend/assets/fonts` from this overlay (the original is not included). No API secrets should be in frontend JavaScript.

## 2. Required artifacts

Place real files in `data/medgraph/` locally (or adjust paths). The original overlay expected these files. See REAL_DATA_RESULTS.md for the files now included:

| Filename | Source |
| --- | --- |
| `combined_index.csv`, `combined_labels_masks.npz`, `data_splits.npz` | Khadija's vision data-prep notebook |
| `community_summaries_v2.zip` | Ikhlasse's final, complete, reviewed archive |
| `export_or_image_test.zip` or `graphrag_reports.zip` | Khadija's saved outputs |
| `IU_OR_fusion_val_test.csv` | OR fusion output |
| `densenet_checkpoint.pth` | selected DenseNet checkpoint (must have model_state_dict and image_labels) |
| `validation_predictions.npz` | validation-calibrated thresholds + labels, same selected checkpoint; rename only the matching file |
| frontal PNGs | `iu_images_frontal`, original study IDs as stems |

The previous Colab output looked in `IU_Xray_project/reports` and `vlm`, but the later repository notebooks use `IU_Xray_project/iu/reports` and `iu/vlm_v1` (or an export folder). Inspect the actual Drive hierarchy. Do not create empty substitutes. The GitHub repository does not contain the large data, weights, `.env` or these outputs.

### Finish community review first

Follow `docs/iu_community_review_v2/README.md` exactly. Use notebook `06_IUXray_Community_Review_v2_Kaggle.ipynb`, complete the pilot, inspect source excerpts/negation/uncertainty, resolve review queue, then run the full set (658 expected). Import with the existing script only when the archive is complete and has no unresolved review or failures:

```powershell
uv run --locked python .\tools\install_summary_review_import.py
docker compose -f compose.iu.yml up -d
uv run --locked --env-file .env python -m extensions.text_loader.enrich_radgraph import --graph iu_text --inputs .\data\iu\enrichment_v1\inputs --results .\data\iu\enrichment_v2\results_kaggle
```

The integration reader rejects incomplete archives by default. The new explicit partial research replay option reads only accepted-file raw source excerpts and is prohibited in live mode. It retrieves source excerpts from per-study audited units, not global summary prose, and filters all nontraining studies. This is safer than using test reports as context but does not validate extracted facts. A strictly inductive comparison should rebuild RadGraph/Leiden/summaries on the training studies only: existing communities may have been formed from all studies. Do not call the old results fully leakage-free. No acceptance status is changed by this overlay.

## 3. Prepare train / validation / test IDs and unified graph

All commands from repository root. Set `$py` once:

```powershell
$py = '.\.venv-medgraph\Scripts\python.exe'
& $py -m medgraph_app.prepare split --index data/medgraph/combined_index.csv --splits data/medgraph/data_splits.npz --out data/medgraph/splits
```

This filters the combined IU/NIH/CheXpert index to IU and checks study-level overlap. Review the resulting counts against the original notebook. Use the exact `NEO4J_PASSWORD` from your local `.env`; load into shell without committing it (prompt below):

```powershell
$secret = Read-Host 'Neo4j password' -AsSecureString
$env:NEO4J_PASSWORD = [System.Net.NetworkCredential]::new('', $secret).Password
& $py -m medgraph_app.prepare export --train-ids data/medgraph/splits/train_ids.txt --out data/medgraph/train_edges.json
& $py -m medgraph_app.prepare unify --edges data/medgraph/train_edges.json --vision-zip data/medgraph/export_or_image_test.zip --train-ids data/medgraph/splits/train_ids.txt --out data/medgraph/unified_graph.json
& $py -m medgraph_app.prepare import-overlay --graph data/medgraph/unified_graph.json --namespace medgraph-v1
```

The export reads original RadGraph nodes and edges. The unified overlay is a separate `MedGraphOverlay` namespace and preserves study/reference/prediction provenance. Model predictions remain unverified, never promoted to clinical truth. The train-only reference graph links label-matching predictions; test-image predictions can be inspected in the overlay but **do not use this mixed overlay for training or retrieval**. It does not overwrite or delete original nodes. Prefer a fresh namespace for each run, and restrict Neo4j to local access. The API uses the reviewed archive and optional GNN checkpoint rather than querying this overlay directly; the graph overlay is a separate exploration/export facility.

## 4. Graph Learning

Install PyTorch appropriate for your system; GPU is optional for the small relation-aware network. Use a separate GPU environment for live MedGemma (see below). The code uses a trainable R-GCN-style encoder and relation-specific DistMult decoder, groups all edges of a node pair into one partition, keeps validation/test edges out of message passing, excludes known positive triples from sampled negatives and uses validation AUC to select weights. It also compares a frequency baseline. Its evaluation is **concept link prediction**, not clinical diagnosis. DistMult's symmetric scoring is a known limitation for directed relations; a future comparison with an asymmetric decoder is recommended. Negative samples are unknown links, not guaranteed false facts.

```powershell
& $py -m pip install torch
& $py -m medgraph_app.graph_learning --edges data/medgraph/train_edges.json --output data/medgraph/gnn --epochs 60
```

Output: `rgcn.pt`, `metrics.json`. Inspect AUC, AP, frequency baseline, validation curves and split sizes. The API optionally uses learned embeddings to add a small bounded bonus to BM25 ranking. Exact term matches only; unmatched terms fall back to BM25. It never inserts predicted links as medical facts. The coefficient is an initial choice, not validated; tune on validation only and compare against no GNN. Do not report synthetic test results as actual model scores.

## 5. Start the integrated UI on CPU (replay, no fake predictions)

```powershell
$env:MEDGRAPH_MODE = 'replay'
$env:MEDGRAPH_COMMUNITIES = 'data/medgraph/community_summaries_v2.zip'
$env:MEDGRAPH_TRAIN_IDS = 'data/medgraph/splits/train_ids.txt'
$env:MEDGRAPH_REPLAY = 'data/medgraph/graphrag_reports.zip'
# Enable only after actual GNN training:
# $env:MEDGRAPH_GNN = 'data/medgraph/gnn/rgcn.pt'
& $py -m uvicorn medgraph_app.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 (NOT index.html via file://). Select an archived study in Reading room. The Study review shows saved reports, OR candidates, and newly retrieved reference examples. A historical GraphRAG report is explicitly marked historical; newly retrieved examples are not represented as its original citations. Uploading in replay mode only previews the image, it cannot generate new predictions. Clinical query is evidence retrieval for supported labels, not a diagnostic chatbot. API `/api/health`, `/api/studies`, `/api/studies/{sid}`, `/api/analyze`, `/api/query`; Swagger `/docs`. The full original design/background/morph stays in the frontend. The UI can be served even without data; inference returns a clear configuration error rather than fabricated results.

## 6. Live GPU inference

For a GPU-capable Linux/Colab/Kaggle machine or suitable local CUDA environment, install `requirements-medgraph-vision.txt` in a separate environment with compatible CUDA PyTorch/Torchvision, accept model terms and authenticate via Hugging Face (`hf auth login` or securely set `HF_TOKEN`). Keep credentials out of code. MedGemma 4B + DenseNet may exceed limited GPU memory; a T4 is not guaranteed to fit in every version. Live adapter uses the exact saved DenseNet checkpoint and matching validation thresholds, an image-only MedGemma report, conservative rule-based nine-label extraction, OR fusion, retrieval, and MedGemma report generation. It will not substitute pretrained ImageNet/random weights. The conservative extraction differs from the old regex in treating uncertainty as nonpositive, so evaluate anew. No live inference was tested in the delivery environment.

```powershell
& $py -m pip install -r requirements-medgraph-vision.txt
$env:MEDGRAPH_MODE = 'live'
$env:MEDGRAPH_DENSENET = 'data/medgraph/densenet_checkpoint.pth'
$env:MEDGRAPH_THRESHOLDS = 'data/medgraph/validation_predictions.npz'
& $py -m uvicorn medgraph_app.server:app --host 127.0.0.1 --port 8000
```

For cloud use, run the actual batch job on GPU with real data rather than exposing this unauthenticated local research API publicly. Do not send identifiable medical images to a public tunnel. The local frontend has no patient authentication or production security hardening.

## 7. Evaluate without claiming improvements

Run `medgraph_app.batch` on GPU with validation first. This regenerates OR, image+OR and GraphRAG reports under identical model and prompt policy, and retrieval excludes all nontraining study IDs. It saves one JSON per study and a ZIP. Run with and without `--gnn`, tune only on validation, then freeze settings and run `--split test` using `test_ids.txt`. Use a different output directory per condition. For example:

```powershell
& $py -m medgraph_app.batch --fusion data/medgraph/IU_OR_fusion_val_test.csv --images data/medgraph/iu_images_frontal --train-ids data/medgraph/splits/train_ids.txt --eval-ids data/medgraph/splits/val_ids.txt --communities data/medgraph/community_summaries_v2.zip --checkpoint data/medgraph/densenet_checkpoint.pth --thresholds data/medgraph/validation_predictions.npz --out data/medgraph/val_baseline --split val --limit 3
```

Remove `--limit 3` for full validation and use a new directory. After freezing settings, test command uses `--split test --eval-ids data/medgraph/splits/test_ids.txt --out data/medgraph/test_baseline` and no limit. Run evaluation (test only):

```powershell
& $py -m medgraph_app.evaluate --labels data/medgraph/combined_labels_masks.npz --fusion data/medgraph/IU_OR_fusion_val_test.csv --reports data/medgraph/test_baseline/reports.zip --test-ids data/medgraph/splits/test_ids.txt --train-ids data/medgraph/splits/train_ids.txt --out data/medgraph/test_baseline/metrics.json
```

The evaluation reports per-label/macro F1, paired bootstrap CI, missing test IDs. It is not a full clinical assessment. Add blinded expert review of negation, uncertainty, anatomy, hallucinations and citation support; assess latency, failure modes, E2 agent evaluation, usability. The old result 0.485 GraphRAG macro-F1 is not a result of this new code. Existing evaluation may involve test leakage, so do not compare as identical protocols. The separate upstream E2 agent (`agent_iu/README.md`) still needs its data and `AGENT_*` configuration; follow its commands and test 3 questions before running all. It is not wired into this local query endpoint, which intentionally abstains outside supported label retrieval.

## 8. Tests and Git

```powershell
& $py -m pytest -q tests_integration/test_medgraph.py
node --check frontend/app.js
git status --short
# Review paths and assets before staging. Add only files safe to publish.
git add medgraph_app tests_integration requirements-medgraph.txt requirements-medgraph-vision.txt INTEGRATION.md frontend/index.html frontend/app.js frontend/style.css
# Stage your original frontend assets separately after checking license and secrets.
git commit -m "Add MedGraphRAG integration, graph learning and evaluation pipeline"
git push -u origin feature/medgraph-system-integration
```

The first delivery tested synthetic data. The updated delivery trained R-GCN on actual IU X-Ray RadGraph relations, re-evaluated saved vision predictions, verified two CPU DenseNet inference samples, and exercised replay API with actual data. See REAL_DATA_RESULTS.md for metrics and limitations. No clinical validation, live GPU generation, browser verification, remote Neo4j import or remote repository write was performed.


## GitHub integration branch
The branch includes the frontend source and visual assets except WOFF binaries. Obtain the private `MedGraphRAG_data_and_weights.zip` from the project owner and extract it at the repository root; see `REAL_DATA_RESULTS.md`. Never commit the private bundle or data.
