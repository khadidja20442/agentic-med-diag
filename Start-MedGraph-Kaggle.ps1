param([switch]$Probe,[string]$Owner='ikhlasseikhlasse',[string]$ModelKernel='')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py=Join-Path $PSScriptRoot '.venv-medgraph\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'Create .venv-medgraph first.' }
$env:MEDGRAPH_KAGGLE_OWNER=$Owner
$env:MEDGRAPH_KAGGLE_MODEL_KERNEL=$ModelKernel
$env:MEDGRAPH_MODE='kaggle'
$env:MEDGRAPH_PARTIAL_RESEARCH='0'
$env:MEDGRAPH_TRAIN_EVIDENCE='data/medgraph/train_evidence.json'
$env:MEDGRAPH_TRAIN_IDS='data/medgraph/splits/train_ids.txt'
$env:MEDGRAPH_REPLAY='data/medgraph/or_replay.zip'
$env:MEDGRAPH_REPLAY_COMPONENTS='data/medgraph/replay_components.json'
$env:MEDGRAPH_GNN='data/medgraph/gnn/rgcn.pt'
if ($Probe) { & $py -m medgraph_app.kaggle_batch --probe; exit $LASTEXITCODE }
& $py -m uvicorn medgraph_app.server:app --host 127.0.0.1 --port 8000
