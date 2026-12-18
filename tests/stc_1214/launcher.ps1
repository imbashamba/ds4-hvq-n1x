# Exercise the launcher without a GPU or live process handles.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$launcher = Join-Path $root 'ds4-n1x.ps1'
$stc = Join-Path $root 'target/stc-test/ds4-stc.exe'
$gguf = Join-Path $root 'target/n1x/ds4-gguf-server.exe'
$qfn = Join-Path $root 'target/n1x/ds4-server.exe'
$stopped = [Collections.Generic.List[int]]::new()

function New-TestOwner($Id, $Path, $Arguments) {
    [pscustomobject]@{ ProcessId=$Id; ExecutablePath=$Path; CommandLine='"' + $Path + '" ' + $Arguments }
}
function Get-CimInstance($ClassName, $Filter) {
    if ($Filter -notmatch 'ParentProcessId') { $fixtures }
}
function Get-Process($Name, $Id, $ErrorAction) {
    if (!$Id) { return }
    $item = $fixtures | Where-Object ProcessId -eq $Id
    $proc = [pscustomobject]@{ Id=$Id; Path=$item.ExecutablePath }
    $proc | Add-Member -MemberType ScriptMethod -Name WaitForExit -Value {}
    $proc
}
function Stop-Process([Parameter(ValueFromPipeline)]$InputObject) {
    process { $stopped.Add($InputObject.Id) }
}
function Invoke-RestMethod($Uri, $TimeoutSec) {
    if (!$servedModel) { throw 'Simulate model loading' }
    switch ($Uri) {
        'http://127.0.0.1:8081/health' { @{status='ok'} }
        'http://127.0.0.1:8081/v1/models' {
            @{data=@(@{id=$servedModel; default_reasoning_effort=90})}
        }
        default { throw "Unexpected endpoint $Uri" }
    }
}

$ignored = @(
    New-TestOwner 11 "$root/other/ds4-stc.exe" '--stc2 serve weights'
    New-TestOwner 12 $stc '--stc2 run weights 3 4096 auto "please serve tea"'
    New-TestOwner 13 $gguf '--native-profile child'
    New-TestOwner 14 $gguf '--native-one-shot'
)
$fixtures = $ignored
& $launcher stop | Out-Null
if ($stopped.Count) { throw 'Stopped an unrelated process' }

foreach ($case in @(
    @($stc, '--stc2 --reasoning-effort 90 serve weights', 'ds41f-1214-2.19'),
    @($stc, 'serve weights', 'ds41f-1214'),
    @($gguf, '-m model.gguf', 'ds41f-1017'),
    @($qfn, '--profile qwen38fn-best', 'qwen38fn-best')
)) {
    $fixtures = $ignored + (New-TestOwner 21 $case[0] $case[1])
    $status = & $launcher status
    if ($status.Profile -ne $case[2] -or $status.ServerPid -ne '21') { throw "Wrong owner for $($case[2])" }
    if ($status.Ready) { throw 'Loading model reported ready' }
    $servedModel = 'different-model'
    if ((& $launcher status).Ready) { throw 'Wrong model reported ready' }
    $servedModel = switch ($case[2]) {
        'ds41f-1214-2.19' { 'DeepSeek-V4.1-Flash-1214-STC2-2.19' }
        'ds41f-1214' { 'DeepSeek-V4.1-Flash-1214-STC-1.5' }
        'ds41f-1017' { 'DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS' }
        'qwen38fn-best' { 'qwen/qwen38fn-best' }
    }
    $status = & $launcher status
    if (!$status.Ready) { throw "Missing ready model $servedModel" }
    if ($case[0] -eq $stc -and $status.ReasoningEffort -ne 90) { throw 'Missing effort' }
    $servedModel = $null
    & $launcher stop | Out-Null
    if (($stopped -join ',') -ne '21') { throw "Wrong stop for $($case[2])" }
    $stopped.Clear()
}

$fixtures = @(
    New-TestOwner 31 $stc '--stc2 serve weights'
    New-TestOwner 32 $gguf '-m model.gguf'
)
try {
    & $launcher stop | Out-Null
    throw 'Ambiguous stop accepted'
} catch {
    if ($_.Exception.Message -notlike 'Multiple N1X servers*') { throw }
}
& $launcher stop -Profile ds41f-1214 | Out-Null
& $launcher stop -Profile ds41f-1214-2.19 | Out-Null
if (($stopped -join ',') -ne '31') { throw 'Explicit stop crossed profiles' }
$stopped.Clear()
$servedModel = 'DeepSeek-V4.1-Flash-1214-hVQ'
$fixtures = @(
    New-TestOwner 41 $stc '--stc2 serve weights'
    New-TestOwner 42 $qfn "--model-id $servedModel"
)
$status = & $launcher status -Profile ds41f
if (!$status.Ready -or $status.Profile -ne 'ds41f-1214-hVQ' -or $status.ServerPid -ne '42') {
    throw 'ds41f must select the native 1214 hVQ server'
}
& $launcher stop -Profile ds41f | Out-Null
if (($stopped -join ',') -ne '42') { throw 'ds41f stopped the wrong server' }
try {
    & $launcher start -Profile ds41f -ReasoningEffort 90
    throw 'hVQ accepted startup effort'
} catch {
    if ($_.Exception.Message -notlike 'Start hVQ without*run -Profile ds41f -ReasoningEffort 90*') { throw }
}
'Launcher ownership checks passed.'
