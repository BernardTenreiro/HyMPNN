[CmdletBinding()]
param(
    [ValidateSet('Start','Pause','Resume','Status','Follow')][string]$Action='Start',
    [ValidateSet('PairwiseSignedGates','PairwiseResidualTanhK','PairwiseAlpha','AlphaBaselineComparison','SoftsignMultiTarget','SoftsignMultiTargetCv','SoftsignLumoGapG','SoftsignLumoGapR2','TanhLumoGapR2','DenseEGNNPush','DenseComponentAblation')][string]$Study='PairwiseAlpha',
    [string]$OutputRoot='',
    [switch]$NoFollow
)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
$python=Join-Path $repo 'qm9/gpu_benchmark_env/Scripts/python.exe'
$suite=if($Study -eq 'PairwiseSignedGates'){'pairwise_signed_gates'}elseif($Study -eq 'PairwiseResidualTanhK'){'pairwise_residual_tanh_k'}elseif($Study -eq 'PairwiseAlpha'){'pairwise_alpha'}elseif($Study -eq 'AlphaBaselineComparison'){'alpha_baseline_comparison'}elseif($Study -eq 'SoftsignMultiTarget'){'softsign_multitarget'}elseif($Study -eq 'SoftsignMultiTargetCv'){'softsign_multitarget_cv'}elseif($Study -eq 'SoftsignLumoGapG'){'softsign_lumo_gap_G_stable'}elseif($Study -eq 'SoftsignLumoGapR2'){'softsign_lumo_gap_r2'}elseif($Study -eq 'TanhLumoGapR2'){'tanh_lumo_gap_r2'}elseif($Study -eq 'DenseEGNNPush'){'dense_egnn_push'}else{'dense_component_ablation'}
if(-not $OutputRoot){$OutputRoot='qm9/experiments/hybrid_'+$suite+'_independent';if($Study -eq 'PairwiseAlpha'){$OutputRoot+='_paper_lr'};if($Study -eq 'AlphaBaselineComparison'){$OutputRoot+='_seed3'};if($Study -eq 'SoftsignLumoGapG'){$OutputRoot+='_original_settings'}}
if(-not [IO.Path]::IsPathRooted($OutputRoot)){$OutputRoot=Join-Path $repo $OutputRoot}
$OutputRoot=[IO.Path]::GetFullPath($OutputRoot)
$pause=Join-Path $OutputRoot 'pause.request';$log="$OutputRoot.log";$errors="$OutputRoot.errors.log"

if($Action -eq 'Pause'){
 if(-not(Test-Path $OutputRoot)){throw 'Study directory not found.'}
 New-Item -ItemType File -Path $pause -Force|Out-Null
 Write-Host 'Pause requested. Each worker saves after its current epoch.';return
}
if($Action -eq 'Status'){
 $control=Join-Path $OutputRoot 'controller.json';if(Test-Path $control){Get-Content $control}
 Get-ChildItem $OutputRoot -Filter status.json -Recurse -ErrorAction SilentlyContinue|ForEach-Object{
  $s=Get-Content $_.FullName -Raw|ConvertFrom-Json
  [pscustomobject]@{Seed=$s.seed;Model=$s.mode;Status=$s.status;Epoch=$s.epoch;Loss=$s.loss;ValMAE=$s.val.full_mae;TestMAE=$s.test.full_mae;k=$s.pairwise_k;Reason=$s.stop_reason}
 }|Sort-Object Model,Epoch|Format-Table -AutoSize;return
}
if($Action -in @('Start','Resume')){
 $control=Join-Path $OutputRoot 'controller.json'
 if(Test-Path $control){$s=Get-Content $control -Raw|ConvertFrom-Json;if($s.running -and (Get-Process -Id $s.pid -ErrorAction SilentlyContinue)){throw 'Controller is active.'}}
 if($Action -eq 'Start' -and (Test-Path $OutputRoot)){throw 'Output exists; choose a fresh OutputRoot or use Resume.'}
 if($Action -eq 'Resume' -and -not(Test-Path (Join-Path $OutputRoot 'config.json'))){throw 'Saved configuration missing.'}
 $argsList=@('-u',(Join-Path $PSScriptRoot 'triplet_experiments.py'),'--root',$OutputRoot,'--pause-existing','--independent-failures','--suite',$suite)
 if($Action -eq 'Resume'){$argsList+='--resume'}
 New-Item -ItemType Directory -Path (Split-Path $OutputRoot -Parent) -Force|Out-Null
 $quoted=@($argsList|ForEach-Object{'"'+$_.Replace('"','\"')+'"'})
 $proc=Start-Process -FilePath $python -ArgumentList $quoted -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $errors -PassThru
 Write-Host "Launched $Study (PID $($proc.Id))."
 Write-Host 'Each model is independent: a failed or errored worker is recorded, while the other workers continue.'
}
if(-not $NoFollow){
 Write-Host 'Ctrl+C closes this viewer only. Use -Action Pause to pause training.'
 while(-not(Test-Path $log)){Start-Sleep -Milliseconds 200}
 Get-Content $log -Tail 25 -Wait
}
