$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv-medgraph\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'Create the separate .venv-medgraph environment first.' }
$env:MEDGRAPH_MODE='live'
$env:MEDGRAPH_VISION_BACKEND='gpu'
$env:MEDGRAPH_PARTIAL_RESEARCH='0'
$env:MEDGRAPH_TRAIN_EVIDENCE='data/medgraph/train_evidence.json'
$env:MEDGRAPH_TRAIN_IDS='data/medgraph/splits/train_ids.txt'
$env:MEDGRAPH_REPLAY='data/medgraph/or_replay.zip'
$env:MEDGRAPH_REPLAY_COMPONENTS='data/medgraph/replay_components.json'
$env:MEDGRAPH_GNN='data/medgraph/gnn/rgcn.pt'
$env:MEDGRAPH_DENSENET='data/medgraph/stage1_best.pth'
$env:MEDGRAPH_THRESHOLDS='data/medgraph/stage1_validation_predictions.npz'
foreach ($f in @($env:MEDGRAPH_TRAIN_EVIDENCE,$env:MEDGRAPH_TRAIN_IDS,$env:MEDGRAPH_REPLAY,$env:MEDGRAPH_REPLAY_COMPONENTS,$env:MEDGRAPH_GNN,$env:MEDGRAPH_DENSENET,$env:MEDGRAPH_THRESHOLDS)) { if (-not (Test-Path $f)) { throw "Missing artifact: $f" } }
# Preload in the same process. Avoid a second copy of the models in GPU memory.
& $py -m medgraph_app.launch_live
