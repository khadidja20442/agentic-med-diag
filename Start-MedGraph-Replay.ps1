$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv-medgraph\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'Create the .venv-medgraph environment and install the replay requirements; see REAL_DATA_RESULTS.md.' }
$env:MEDGRAPH_MODE='replay'
$env:MEDGRAPH_PARTIAL_RESEARCH='1'
$env:MEDGRAPH_COMMUNITIES='data/medgraph/community_summaries_v2.zip'
$env:MEDGRAPH_TRAIN_IDS='data/medgraph/splits/train_ids.txt'
$env:MEDGRAPH_REPLAY='data/medgraph/or_replay.zip'
$env:MEDGRAPH_GNN='data/medgraph/gnn/rgcn.pt'
$env:MEDGRAPH_DENSENET='data/medgraph/stage1_best.pth'
Remove-Item Env:MEDGRAPH_TRAIN_EVIDENCE -ErrorAction SilentlyContinue
if (Test-Path 'data/medgraph/train_evidence.json') { $env:MEDGRAPH_TRAIN_EVIDENCE='data/medgraph/train_evidence.json'; $env:MEDGRAPH_PARTIAL_RESEARCH='0' }
Remove-Item Env:MEDGRAPH_REPLAY_COMPONENTS -ErrorAction SilentlyContinue
if (Test-Path 'data/medgraph/replay_components.json') { $env:MEDGRAPH_REPLAY_COMPONENTS='data/medgraph/replay_components.json' }
$env:MEDGRAPH_THRESHOLDS='data/medgraph/stage1_validation_predictions.npz'
$evidenceFile = if ($env:MEDGRAPH_TRAIN_EVIDENCE) { $env:MEDGRAPH_TRAIN_EVIDENCE } else { $env:MEDGRAPH_COMMUNITIES }
foreach ($f in @($evidenceFile,$env:MEDGRAPH_TRAIN_IDS,$env:MEDGRAPH_REPLAY,$env:MEDGRAPH_GNN)) { if (-not (Test-Path $f)) { throw "Missing artifact: $f" } }
if (-not (Test-Path 'frontend/assets')) { Write-Warning 'Original frontend assets missing. Extract frontend(3).zip assets before opening the UI.' }
Write-Host 'Research replay. Open http://127.0.0.1:8000. Import private Kaggle GPU result packages from Reading room.'
& $py -m uvicorn medgraph_app.server:app --host 127.0.0.1 --port 8000
