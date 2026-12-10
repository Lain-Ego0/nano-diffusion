# 分阶段运行全部评估，日志分别写入 outputs/eval/stage_*.log
# 说明：脚本内不写任何中文字面量，全部基于 $PSScriptRoot 定位，避免 Windows PowerShell 以 ANSI 读取 UTF-8 时路径损坏。
$ErrorActionPreference = 'Continue'
$proj = Split-Path -Parent $PSScriptRoot
$py = Join-Path $proj 'env\Scripts\python.exe'
$eval = Join-Path $proj 'scripts\evaluate.py'
$out = Join-Path $proj 'outputs\eval'
New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Output "[eval] stage 1/5 final"
& $py -u $eval --mode final --n-fid 6000 *> (Join-Path $out 'stage_final.log')

Write-Output "[eval] stage 2/5 uncond"
& $py -u $eval --mode uncond --n-uncond 2000 *> (Join-Path $out 'stage_uncond.log')

Write-Output "[eval] stage 3/5 sweeps (CFG + DDIM + DDPM)"
& $py -u $eval --mode sweeps --n-sweep 2000 --steps 50 --guidance 2.0 `
    --guidances 0 0.5 1 1.5 2 3 5 --ddim-steps 10 20 50 100 *> (Join-Path $out 'stage_sweeps.log')

Write-Output "[eval] stage 4/5 checkpoint sweep"
& $py -u $eval --mode ckpts *> (Join-Path $out 'stage_ckpts.log')

Write-Output "[eval] stage 5/5 speed"
& $py -u $eval --mode speed *> (Join-Path $out 'stage_speed.log')

Write-Output "[eval] all stages done"
Get-Content (Join-Path $out 'metrics.json') -Raw
