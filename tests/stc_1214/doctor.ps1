# Simulate a cold machine and a busy port without launching a model.
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot '../../ds4-n1x.ps1'
function Get-CimInstance($ClassName, $Filter) {
    if ($ClassName -eq 'Win32_OperatingSystem') { @{FreePhysicalMemory = 3000 * 1024} }
}
function Get-Process($Name, $Id, $ErrorAction) {}
function Start-Process { throw 'Doctor started a process' }
function Stop-Process { throw 'Doctor stopped a process' }
function Invoke-RestMethod($Uri, $TimeoutSec) {
    if (!$busy) { throw 'Offline' }
    @{data=@(@{id='other-model'})}
}
$busy = $false
$report = (& $launcher doctor -Model "$PSScriptRoot/missing.gguf") -join "`n"
foreach ($expected in 'ds41f-1214-hVQ','Check the model path','Server stopped','3000 MiB available RAM','context 524288','Image special token') {
    if (!$report.Contains($expected)) { throw "Missing $expected in $report" }
}
if ($report -match 'Low memory|Large context') { throw "Unexpected hVQ warning in $report" }
$busy = $true
if (!((& $launcher doctor) -match 'Port 8081 already serves other-model')) { throw 'Missing busy port warning' }
'Doctor checks passed.'
