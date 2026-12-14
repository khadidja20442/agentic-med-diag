> **UI and live-GPU update:** Follow [LIVE_GPU_GUIDE.md](LIVE_GPU_GUIDE.md) for the separated archive/live workflows and new train-only relation evidence. Historical metrics below remain unchanged.

# MedGraphRAG — actual IU X-Ray experiment (14 December 2026)

Research prototype only, not clinically validated. This release is an overlay for the existing repository, not a replacement for the upstream repository. Original frontend assets must be retained. The original source data and upstream main branch are preserved. The integration code is published separately; research artifacts remain in private Drive storage. Do not commit the `data/medgraph/` folder, medical data, or model checkpoints to a public repository.

## Results and provenance

Source: shared Drive `IU_Xray_project`. Actual data were copied to an isolated execution workspace. No synthetic results are included in the research metrics.

- IU split: 2,579 training, 556 validation, 554 test studies. RadGraph training reports available: 2,564; 15 training reports unavailable. 24,606 extracted relation instances from training only. Concept graph: 1,679 nodes, 3,941 unique non-self directed triples; 3,151 train, 397 validation, 393 held-out test edges. R-GCN-style encoder + DistMult decoder, 60 epochs, seed 42. Best validation AUC at epoch 45. Test AUC 0.873926, AP 0.870479, frequency baseline AUC 0.732494. Sampled unknown edges serve as negatives; they are not confirmed false medical facts. This is transductive link prediction, not a clinical test. The extracted annotations are not all clinically reviewed. DistMult is symmetric and not ideal for all directed relations.
- DenseNet checkpoint `stage1_best.pth`, run `20261211_223433_240438`, stage1_3datasets epoch 6. Matching stage1 validation thresholds. Full saved test predictions (554): macro-F1 0.545202, mean AUROC 0.863573. Independently ran CPU inference on 2 test images, 18/18 binary predictions matched. Did not retrain DenseNet or re-run all images.
- Saved fusion classification (131 test studies): DenseNet F1 0.5341, MedGemma-derived labels 0.0611, OR 0.5421, AND 0.0333. OR minus DenseNet paired bootstrap interval [-0.013468, 0.040404]. This is the current Drive CSV snapshot, not necessarily the same prediction snapshot as the historical Kaggle GraphRAG notebook (0.531 OR, 0.485 GraphRAG). Do not compare these as paired experiments. No new MedGemma inference was performed.
- Unified research graph: 8,229 nodes, 62,592 links, with 2,549 reference report nodes from training studies with relations and 286 held-out visual prediction sources. It is a separate JSON overlay. It is not the original Neo4j database, and the mixed overlay is not used as training or retrieval input.
- Current community archive: generation 658/658, 647 accepted files, 11 pending review, status partial, medical review status unreviewed. Do not import it as final or mark the pending reports accepted. The explicit partial research replay uses raw evidence excerpts from accepted files only (509 excerpts from 350 training studies). No pending draft is used. This is not a strict inductive evaluation: the source communities may have been built using all reports. Rebuild the community structure on the training corpus for that claim.
- Replay retrieval audit: 131 test studies, 286 OR-positive candidate queries, 255 retrieved at least one excerpt (89.16% coverage), 47 ranked lists changed vs BM25. No evidence relevance ground truth; coverage/change does not establish improved clinical correctness. All returned excerpts from training IDs only. 65/131 studies had at least one OR-positive candidate. No available emphysema excerpt matched the conservative extraction. No GPU-based new reports were generated.
- API checks on real artifacts: 286 saved studies loaded, 3 individual study calls, query and replay gating successful. Software unit/integration tests 5/5 passed; frontend served via API but not visually verified in a browser. Live mode remains disabled in replay.

See `data/medgraph/gnn/metrics.json` for all 60 training epochs, `vision_evaluation.json` for class-level scores, `retrieval_check.json`, `api_real_checks.json`, `densenet_inference_check.json`, `data_preparation.json`, `provenance.json` and the original `final_summary.json`.

## Start the CPU replay on Windows

1. Check out the integration branch. Download the private `MedGraphRAG_data_and_weights.zip` from the project owner’s Drive and extract it at the repository root, so `data/medgraph/` exists. Original visual assets are included except WOFF font binaries; use the original locally supplied licensed assets if desired (CSS has fallback fonts). Keep private data local.
2. From the repository root, in PowerShell:

```powershell
py -3.11 -m venv .venv-medgraph
.\.venv-medgraph\Scripts\python.exe -m pip install -r requirements-medgraph.txt
.\.venv-medgraph\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\Start-MedGraph-Replay.ps1
```

If the venv exists, reuse it and install only missing dependencies. If PowerShell policy blocks a trusted local script, use the equivalent manual environment variables below instead. Browse http://127.0.0.1:8000 and select a saved study in Reading Room. A study result is a deterministic rendering of saved OR predictions, NOT a generated MedGemma report. The model-assisted retrieval lists other-study examples, not patient-specific diagnoses. Upload inference intentionally returns 409 while replay is active.

```powershell
$env:MEDGRAPH_MODE='replay'
$env:MEDGRAPH_PARTIAL_RESEARCH='1'
$env:MEDGRAPH_COMMUNITIES='data/medgraph/community_summaries_v2.zip'
$env:MEDGRAPH_TRAIN_IDS='data/medgraph/splits/train_ids.txt'
$env:MEDGRAPH_REPLAY='data/medgraph/or_replay.zip'
$env:MEDGRAPH_GNN='data/medgraph/gnn/rgcn.pt'
.\.venv-medgraph\Scripts\python.exe -m uvicorn medgraph_app.server:app --host 127.0.0.1 --port 8000
```

The original partial community archive is preserved byte-for-byte. `MEDGRAPH_PARTIAL_RESEARCH=1` is an explicit opt-in only for CPU replay; live mode and batch generation still refuse incomplete archives. Remove this flag after review and provide the complete archive.

## Reproduce Graph Learning and vision metrics

This bundle contains the original train edges, split IDs, checkpoint and metrics. Retrain the model in a different output directory with the same seed to preserve the trained artifact:

```powershell
.\.venv-medgraph\Scripts\python.exe -m medgraph_app.graph_learning --edges data/medgraph/train_edges.json --output data/medgraph/gnn_repeat --epochs 60
```

Reproduce all data prep and vision scoring directly from source data. Download `combined_index.csv`, `combined_labels_masks.npz`, `data_splits.npz`, `IU_OR_fusion_val_test.csv` from `IU_Xray_project/processed`; `radgraph_v1.zip` from `IU_Xray_project/iu`; and `FINAL_test_iu_predictions.npz` plus `stage1_validation_predictions.npz` from `models_densenet_3datasets/run_20261211_223433_240438`. Place these seven source files in `data/medgraph/source`, then run:

```powershell
.\.venv-medgraph\Scripts\python.exe -m medgraph_app.real_data --source data/medgraph/source --output data/medgraph/reproduction --epochs 60
```

## Remaining work for a defensible integrated evaluation

1. Resolve the 11 pending community summaries using the existing review procedure, not by changing approval status manually. Build and verify a training-only community archive for a fully inductive experiment; do not include validation/test references in training.
2. Access Kaggle/Colab GPU, accept MedGemma model terms, configure the private HF token, and use frontal images plus the matching DenseNet weight and thresholds from this bundle. Use `medgraph_app.batch` with and without `--gnn`, validate first, freeze configuration, then evaluate on the unchanged test split. See `INTEGRATION.md` sections 6–7; substitute `stage1_best.pth`, `stage1_validation_predictions.npz` for old placeholder names. Never use this research partial archive for live generation. The previous generated report archives `graphrag_reports.zip` and `export_or_image_test.zip` were not found by targeted Drive search; they may be on Kaggle. No new end-to-end GraphRAG F1 has been computed. Evaluate report correctness and source support with clinical expert review.
3. If desired, import `data/medgraph/multimodal_graph.json` via `medgraph_app.prepare import-overlay` using a fresh namespace. This does not overwrite the original graph. This export contains held-out predictions, so do not use it for model training or as a reference knowledge base. Actual Neo4j import was not executed here.
