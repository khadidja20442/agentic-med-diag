<p align="center">
  <img src="frontend/assets/logo.svg" alt="MedGraphRAG logo" width="72">
</p>

<h1 align="center">MedGraphRAG</h1>

<p align="center">
  <strong>Multimodal chest X-ray decision support with Knowledge Graphs and Graph Learning</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Neo4j-Knowledge%20Graph-008CC1?logo=neo4j&logoColor=white" alt="Neo4j">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#architecture">Architecture</a> |
  <a href="#results">Results</a> |
  <a href="#getting-started">Getting started</a> |
  <a href="#presentation">Presentation</a> |
  <a href="#academic-mini-project--radar-acl-2025">Course submission</a>
</p>

<p align="center">
  <img src="docs/medgraphrag/images/home-interface.jpg" alt="MedGraphRAG home interface showing the title, project subtitle, Try the System and Learn More buttons, and animated lung artwork" width="100%">
</p>

> **Research prototype.** MedGraphRAG is not clinically validated and must not be used as a diagnostic device or as a substitute for professional medical judgment.

## Academic mini-project — RADAR (ACL 2025)

The [course submission package](course_submission/README.md) contains the eight-page technical report, an independent CPU adaptation of RADAR, real-data benchmarks and ablations, an empirically tested retrieval optimization, reproducible CLI commands, and a defense notebook. The published RADAR scores and the nine-label IU X-ray proxy use different evaluation protocols; they are not a direct clinical comparison.

- [Technical report (PDF)](course_submission/report/MedGraphRAG_RADAR_Report.pdf)
- [Reproduction instructions](course_submission/README.md) · [All metrics](course_submission/results/metrics.csv) · [Notebook](course_submission/notebooks/demo.ipynb)

## Overview

MedGraphRAG is a final-year AI research project by **Ikhlasse Ziati** and **Khadidja Cherifi**. It connects chest X-ray model predictions with structured evidence extracted from radiology reports.

The project combines visual classification, clinical entity and relation extraction, a knowledge graph, retrieval-augmented generation (GraphRAG), and a trained relational graph neural network (R-GCN). The system preserves the difference between a model-selected candidate finding and a statement in a reference report.

The `main` branch contains the integrated frontend, backend, text and vision notebooks, and graph-learning pipeline. Model weights, research data, and private artifacts are intentionally excluded from Git.

## Architecture

Two pipelines meet at the study level. The vision models propose candidate labels, while the text pipeline provides relation-backed evidence from training reports.

<p align="center">
  <img src="docs/medgraphrag/images/architecture.png" alt="MedGraphRAG text and vision pipelines joining at BM25 retrieval and R-GCN ranking for a research report" width="100%">
</p>

The diagram summarizes the multimodal research workflow described in the project presentation. The current local CPU execution mode runs DenseNet121, evidence retrieval, and R-GCN ranking without MedGemma or OR fusion. GPU workflows and saved predictions are handled separately.

### Text pipeline

- Export IU X-ray reference reports and preserve the original study IDs.
- Extract observations, anatomy, and typed relations with RadGraph (`located_at`, `modify`, `suggestive_of`).
- Build and enrich the knowledge graph with source provenance and Leiden communities.
- Index training-report evidence and train R-GCN to learn relation-specific concept representations.

### Image pipeline

DenseNet121 predicts nine shared finding labels using validation-derived thresholds. MedGemma 4B produces an image-only draft from which the same labels are extracted. In the experimental multimodal workflow, a logical OR selects a candidate if either model selects it.

**Shared labels:** Cardiomegaly, Effusion, Atelectasis, Opacity, Granuloma, Nodule, Scoliosis, Device, Emphysema.

A zero means that the model did not select the label. It is not a confirmed absence of a condition.

### Knowledge graph and graph learning

The inherited Agentic GraphRAG framework provides the graph storage and retrieval infrastructure. Its original graph schema is shown below.

<p align="center">
  <img src="img/graph_schema.png" alt="Original Agentic GraphRAG property graph schema" width="850">
</p>

MedGraphRAG adds a study-centered evidence graph and a train-only concept graph for R-GCN link prediction. BM25 retrieves reference excerpts, then the R-GCN representations support evidence ranking. Source study identifiers remain attached to the returned evidence.

The following diagram reproduces the saved study 1088 example documented in the presentation. The six evidence references are different studies, not evidence of confirmed conditions in study 1088.

<p align="center">
  <img src="docs/medgraphrag/images/study-1088.png" alt="Study 1088 connects model-selected atelectasis and nodule candidates to six reference studies" width="850">
</p>

## Data

| Source | Role |
| --- | --- |
| IU X-ray | Reference reports, image evaluation, training-report evidence, and graph learning |
| NIH ChestX-ray14 | Additional DenseNet121 training data |
| CheXpert | Additional DenseNet121 training data |

The IU corpus contains 3,851 inspected study rows and 3,826 exported reference reports. The image experiments use the study-level split below.

| Split | Studies |
| --- | ---: |
| Training | 2,579 |
| Validation | 556 |
| Test | 554 |

The live relation-backed evidence index uses training-report sources. Held-out reports are excluded from that index and the R-GCN training graph. The historical community archive has 11 pending summaries and must not be represented as fully reviewed.

## Results

The metrics below come from the saved research experiments. They evaluate distinct tasks and must not be interpreted as clinical accuracy.

### Image classification

| Experiment | Evaluation set | Metric | Result |
| --- | --- | --- | ---: |
| DenseNet121 | 554 held-out IU studies | Mean AUROC | **86.36%** |
| DenseNet121 | 554 held-out IU studies | Macro F1 | **54.52%** |
| DenseNet121 | 131 matched fusion test studies | Macro F1 | 53.41% |
| DenseNet + MedGemma (OR) | 131 matched fusion test studies | Macro F1 | **54.21%** |

The OR-fusion improvement is not statistically established: the paired bootstrap 95% confidence interval for the F1 difference includes zero.

### Graph learning

The training-report concept graph comprises 1,679 concepts and 3,941 unique directed relation triples (3,151 train, 397 validation, and 393 test). The R-GCN evaluation uses held-out links and sampled unknown edges as negatives.

| Link prediction method | ROC-AUC |
| --- | ---: |
| Frequency baseline | 73.25% |
| R-GCN + DistMult | **87.39%** |

The R-GCN also achieves **87.05% average precision**. These metrics measure transductive link prediction, not the correctness of generated radiology reports.

### Knowledge graph scale

| Research artifact | Count |
| --- | ---: |
| Extracted entity mentions | 67,068 |
| Extracted relation instances | 36,586 |
| Leiden communities | 658 |
| Unified research graph nodes | 8,229 |
| Unified research graph links | 62,592 |

The unified export is a research visualization overlay. It includes held-out prediction sources and is not used as training or retrieval input.

Read [REAL_DATA_RESULTS.md](REAL_DATA_RESULTS.md) for the experimental provenance, exact metrics, limitations, and reproduction instructions.

## Application

The frontend uses HTML, CSS, and JavaScript with the original animated medical artwork. The FastAPI backend provides study analysis, evidence retrieval, and graph data.

| View | Purpose |
| --- | --- |
| Home | Animated entry screen |
| Reading room | Image upload and execution-mode selection |
| Study review | Model outputs, evidence, and report or classification summary |
| Study archive | Saved IU study predictions, independent of live uploads |
| Knowledge graph | Source-linked candidate and evidence visualization |
| Clinical query | Research evidence exploration |

The interface distinguishes local CPU inference, archived predictions, and GPU-based generation. It does not substitute replayed results for new image inference.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Vision | DenseNet121, PyTorch, Torchvision, MedGemma 4B |
| Clinical NLP | RadGraph, typed entity and relation extraction |
| Graph and retrieval | Neo4j, Qdrant (upstream graph infrastructure), Leiden, BM25 |
| Graph learning | R-GCN, DistMult |
| Application | FastAPI, Uvicorn, HTML, CSS, JavaScript |
| Experimentation | Python, Jupyter, Kaggle, Colab |

## Getting started

### 1. Clone the integrated project

```bash
git clone https://github.com/khadidja20442/agentic-med-diag.git
cd agentic-med-diag
git switch main
```

### 2. Run the application on Windows

The integrated application requires Python 3.11 or 3.12, a local `.venv-medgraph` environment, and the private research artifact bundles. Install `uv` before running the following commands in PowerShell:

```powershell
uv venv .venv-medgraph --python 3.11
uv pip install --python .venv-medgraph\Scripts\python.exe -r requirements-medgraph.txt
uv pip install --python .venv-medgraph\Scripts\python.exe torch torchvision --index https://download.pytorch.org/whl/cpu
```

Extract the authorized private artifacts at the repository root as described in the [unified launch guide](UNIFIED_LAUNCH_GUIDE.md). Then start the application:

```powershell
.\Start-MedGraph.ps1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The default execution mode is local CPU. The launcher also supports VS Code through its default build task (`Ctrl+Shift+B`).

For GPU workflows, see the [live GPU guide](LIVE_GPU_GUIDE.md) and [Kaggle notebook](notebooks/MedGraphRAG_Live_Kaggle.ipynb). GPU quota, model access, private artifacts, and a successful availability probe are required where applicable. The unified Kaggle integration has not been fully verified end to end.

For the interface without the backend, run a local static server inside `frontend/` or open `frontend/index.html`. The standalone interface does not perform model inference.

### Project structure

```text
agentic-med-diag/
├── am_diag/                 # Inherited Agentic GraphRAG framework
├── agent_iu/                # IU-specific agent
├── extensions/text_loader/  # IU corpus, RadGraph, communities
├── medgraph_app/            # Integrated backend, inference and R-GCN
├── frontend/                # Research interface and visual assets
├── notebooks/               # Text, vision, GraphRAG and GPU experiments
├── docs/                    # Project documentation and presentation
├── tests/                   # Framework tests
├── tests_integration/       # Integrated application tests
└── Start-MedGraph.ps1       # Unified Windows launcher
```

### Documentation

- [Unified launcher](UNIFIED_LAUNCH_GUIDE.md) and [integration guide](INTEGRATION.md)
- [Live GPU workflow](LIVE_GPU_GUIDE.md) and [local GGUF alternative](LOCAL_CPU_GUIDE.md)
- [Research results and reproduction](REAL_DATA_RESULTS.md)
- [Data exchange contract](docs/exchange-contract.md)
- [Upstream framework documentation before the MedGraphRAG integration](https://github.com/khadidja20442/agentic-med-diag/blob/140ab578d37b1e39eb1e04e84b7384b16c1de551/README.md)

## Presentation

The project presentation covers the research motivation, dataset, two pipelines, knowledge graph, graph learning, example results, evaluation, and limitations.

<p align="center">
  <a href="docs/MedGraphRAG.pptx"><strong>View or download the 19-slide MedGraphRAG presentation (.pptx)</strong></a>
</p>

## Limitations and future work

- The current scope is chest X-rays and nine shared finding labels.
- Clinical validation and expert review of the generated reports, source evidence, and extracted relations are still required.
- The contribution of GraphRAG and learned evidence ranking needs a controlled ablation on an unchanged held-out split. Fusion gains are not statistically established.
- A fully reviewed community archive and independent external-dataset evaluation remain future work.

Never commit medical datasets, identifiable images, model checkpoints, API tokens, or private archives to the public repository. Use de-identified research images for experiments.

## Authors

| Name | GitHub |
| --- | --- |
| Ikhlasse Ziati | [ikhlasse07](https://github.com/ikhlasse07) |
| Khadidja Cherifi | [khadidja20442](https://github.com/khadidja20442) |

## Acknowledgments and license

MedGraphRAG extends [ontogr/agentic-med-diag](https://github.com/ontogr/agentic-med-diag), which provides the original graph infrastructure. The project retains its [Apache 2.0 license](LICENSE) and credits the maintainers of the upstream framework, IU X-ray, RadGraph, DenseNet, MedGemma, and related open-source tools. Dataset and model terms apply separately.

<details>
  <summary>Original upstream architecture</summary>
  <p align="center">
    <img src="img/agentic_graphrag_for_medical_diagnosis.png" alt="Original Agentic GraphRAG medical diagnosis architecture" width="850">
  </p>
</details>
