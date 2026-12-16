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
function Invoke-RestMethod { throw 'Simulate model loading' }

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
& $launcher stop -Profile ds41f | Out-Null
if (($stopped -join ',') -ne '31') { throw 'Explicit stop crossed profiles' }
'Launcher ownership checks passed.'
