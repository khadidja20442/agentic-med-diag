param(
    [string]$Owner='ikhlasseikhlasse',
    [string]$ModelKernel='ikhlasseikhlasse/medgemma-model-cache',
    [switch]$NoBrowser
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py=Join-Path $PSScriptRoot '.venv-medgraph\Scripts\python.exe'
if (-not (Test-Path $py)) {
    throw 'Missing .venv-medgraph. Follow UNIFIED_LAUNCH_GUIDE.md to set up the local environment.'
}
$env:MEDGRAPH_MODE='unified'
$env:MEDGRAPH_KAGGLE_OWNER=$Owner
$env:MEDGRAPH_KAGGLE_MODEL_KERNEL=$ModelKernel
$env:MEDGRAPH_PARTIAL_RESEARCH='0'
$env:MEDGRAPH_TRAIN_IDS='data/medgraph/splits/train_ids.txt'
$env:MEDGRAPH_REPLAY='data/medgraph/or_replay.zip'
$env:MEDGRAPH_GNN='data/medgraph/gnn/rgcn.pt'
$env:MEDGRAPH_DENSENET='data/medgraph/stage1_best.pth'
$env:MEDGRAPH_THRESHOLDS='data/medgraph/stage1_validation_predictions.npz'
Remove-Item Env:MEDGRAPH_TRAIN_EVIDENCE -ErrorAction SilentlyContinue
Remove-Item Env:MEDGRAPH_REPLAY_COMPONENTS -ErrorAction SilentlyContinue
if (Test-Path 'data/medgraph/train_evidence.json') { $env:MEDGRAPH_TRAIN_EVIDENCE='data/medgraph/train_evidence.json' }
else { $env:MEDGRAPH_COMMUNITIES='data/medgraph/community_summaries_v2.zip';$env:MEDGRAPH_PARTIAL_RESEARCH='1' }
if (Test-Path 'data/medgraph/replay_components.json') { $env:MEDGRAPH_REPLAY_COMPONENTS='data/medgraph/replay_components.json' }
$env:MEDGRAPH_OPEN_BROWSER=if ($NoBrowser) {'0'} else {'1'}
Write-Host 'MedGraphRAG: Local CPU and Kaggle GPU selectable inside Reading room.'
Write-Host 'No GPU job is submitted automatically. Keep this window open.'
& $py -m medgraph_app.launch_unified
exit $LASTEXITCODE
