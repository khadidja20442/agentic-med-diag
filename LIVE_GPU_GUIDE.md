# MedGraphRAG — separated live and archive workflows

Research prototype only. Not clinically validated. No public deployment. Do not upload identifiable patient images to cloud compute or share the private preview URL.

## Local replay (Windows)

1. Keep the existing `.venv-medgraph` and original `data/medgraph/` artifacts. Extract the private `MedGraphRAG_live_additions.zip` at the repository root. It adds `data/medgraph/train_evidence.json` and `data/medgraph/replay_components.json`. The old weights and archives are not replaced.
2. Pull the integration branch. Run `./Start-MedGraph-Replay.ps1` and open `http://127.0.0.1:8000`. Refresh with Ctrl+F5.
3. Reading Room is for new images only; the local CPU replay shows a preview and explicitly disables GPU analysis. Archive is independent; choose a study, click **Open archived study**, then Findings (DenseNet121, MedGemma-derived binary labels, OR) or Knowledge Graph (select nodes, zoom, pan). No uploaded image is associated with an archived study. Study 1088 is a useful existing example (two OR candidates).
4. Optional original images: set `$env:MEDGRAPH_ARCHIVE_IMAGES='C:\path\to\iu_images_frontal'` before running the launcher. Images are looked up by exact numeric study ID and `.png` extension. The original images are not packaged. Without this directory, the UI explicitly says the archived image is unavailable.

## Live GPU in Colab

Open `notebooks/MedGraphRAG_Live_GPU.ipynb` from the integration branch in Colab. Select a GPU runtime; accept the terms for `google/medgemma-4b-it` on Hugging Face, and create a read token in Colab Secrets named `HF_TOKEN`. The notebook mounts your Drive, reads the two private ZIPs, loads the real model weights, and launches the same-origin frontend after preflight. The port preview is for interactive notebook compute only; the notebook-native upload cell is the alternative if the port preview is unavailable. No public tunnel. The Colab session must stay connected. A T4 may be insufficient depending on dependencies and runtime memory; use a GPU with sufficient VRAM. Do not use identifiable images. The model download and GPU execution were not available in the development environment; the notebook is a runnable setup, not a verified GPU run.

For a local CUDA GPU, install `requirements-medgraph-vision.txt` using a CUDA-compatible PyTorch/Torchvision pair into `.venv-medgraph`, authenticate with Hugging Face, and run `./Start-MedGraph-Live.ps1`. It preloads the models before starting the server. Do not install a CPU-only PyTorch build in the GPU environment.

## Live evidence and provenance

The original community archive remains incomplete (11 pending summaries). The new alternate index is built from original RadGraph relation annotations and exact source sentences for training IDs only. It is **not** a reviewed Leiden community archive, and it does not approve or modify pending summaries. It retains relations, source study IDs and raw quotes. Candidate labels must match an affirmative RadGraph observation and the same source sentence; both relation endpoints must appear in the quote. Retrieval uses BM25 plus the existing learned R-GCN bonus. The selected corpus contains 2,362 relation-backed excerpts from 727 training studies (2,564 training reports inspected); annotations remain unreviewed. This is a graph-grounded retrieval variant, not a reproduction of the prior community-summary experiment. A new end-to-end GPU evaluation is required; do not compare its results with historical GraphRAG metrics as a paired experiment.

The supplemental components derive from the actual IU_OR_fusion_val_test.csv, with study/split/OR checks against all 286 saved records. No individual predictions are inferred from OR alone. Missing components in legacy data display as unavailable. New reports are generated only in live mode and formatted using model-provided FINDINGS and IMPRESSION sections. Archived vector summaries are not generated reports. The graph visualizes actual prediction/evidence edges, not the entire Neo4j database or new clinical facts.

Reproduce the supplemental artifacts with `python -m medgraph_app.live_evidence --radgraph <radgraph_v1.zip> --train-ids <train_ids.txt> --fusion <IU_OR_fusion_val_test.csv> --replay <or_replay.zip> --output <private_directory>`.

## Local CPU alternative

See [LOCAL_CPU_GUIDE.md](LOCAL_CPU_GUIDE.md). The separate GGUF backend does not require CUDA or change the original GPU workflow.
