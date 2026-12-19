# Regression check for the hVQ child environment. No weights or GPU required.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent | Split-Path -Parent
$source = Join-Path $root 'ds4-n1x.ps1'
$baseline = Join-Path $root 'docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/windows-settings.json'
$expected = Get-Content -LiteralPath $baseline -Raw | ConvertFrom-Json -AsHashtable
$expected.DS41_N1X_GRAPH_IDLE_SEC = '60'
$expected.DS41_N1X_CHAT_CACHE = '1'
$expected.DS41_N1X_CHAT_SLOTS = '4'
$expected.DS41_N1X_CHUNK = 'auto'
$expected.DS41_N1X_PREFIX = 'tail'
$expected.DS41_N1X_ADAPTIVE = '1'
$expected.DS41_N1X_Q4K_PIPE = '1'
$expected.DS41_N1X_FP8_PAIR = '1'
# Evaluate the launcher's function alone, without CIM, a port or an installed model.
$ast = [Management.Automation.Language.Parser]::ParseFile($source, [ref]$null, [ref]$null)
$fn = $ast.Find({
    param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
        $node.Name -eq 'Get-HvqLaunchSettings'
}, $false)
if (!$fn) { throw "Cannot find the hVQ settings function in $source" }
$settings = $fn.Body.GetScriptBlock()
$budget = $ast.Find({
    param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
        $node.Name -eq 'Resolve-HvqPagerBudget'
}, $false)
. ([scriptblock]::Create($budget.Extent.Text))
# Reserve controls the usage target. Chat parking must not cap weight release.
foreach ($case in @(
    @(3584, 6, @{}, '6,3072,5120'),
    @(3584, 6, @{ParkingLimitMiB=768}, '6,3072,5120'),
    @(2048, 6, @{}, '6,2048,5120'),
    @(0, 6, @{}, '6,3072,5120'),
    @(6144, 6, @{}, '7,3072,6144'),
    @(16384, 6, @{}, '15,3072,14336'),
    @(6144, 4, @{PagerLayers=4}, '4,3072,3072'),
    @(3584, 6, @{ReclaimLimitMiB=2048}, '6,2048,2048'),
    @(3584, 6, @{ReclaimMiB=1024; ReclaimLimitMiB=4096}, '6,1024,4096')
)) {
    $actual = Resolve-HvqPagerBudget $case[0] $case[1] $case[2]
    if (($actual -join ',') -ne $case[3]) { throw "Expected $($case[3]), got $actual" }
}
foreach ($invalid in @(@{ReclaimMiB=4096; ReclaimLimitMiB=3072}, @{ReclaimLimitMiB=5121})) {
    try {
        Resolve-HvqPagerBudget 3584 6 $invalid
        throw 'Accepted an invalid expert offload limit'
    } catch {
        if ($_.Exception.Message -notlike 'Require ReclaimMiB*') { throw }
    }
}
# Simulate an idle checkout even if the developer has a server running.
function Test-HvqModes {
    function Get-CimInstance { param($ClassName, $Filter) }
    $default = & $source status -WarningAction SilentlyContinue
    if (!$default.ExpertPager -or $default.Profile -ne 'ds41f-1214-hVQ') { throw 'Expected hVQ by default' }
    foreach ($name in 'ds41f','ds41f-1214-hVQ') {
        $state = & $source status -Profile $name -WarningAction SilentlyContinue
        if (!$state.ExpertPager -or $state.Executable -ne (Join-Path $root 'target/n1x-pager/ds4-server.exe')) {
            throw "Expected ExpertPager by default for $name"
        }
        $state = & $source status -Profile $name -ExpertPager:$false -WarningAction SilentlyContinue
        if ($state.ExpertPager -or $state.Executable -ne (Join-Path $root 'target/n1x-pager/ds4-server.exe')) {
            throw "Resident opt-out failed for $name"
        }
    }
    $env:DS41_N1X_STREAM_VQ = '1'
    try {
        $state = & $source status -Profile ds41f -WarningAction SilentlyContinue
        if ($state.ExpertPager) { throw 'Aligned prefill requires resident weights' }
    } finally {
        Remove-Item Env:DS41_N1X_STREAM_VQ
    }
}
$prior = @{}
try {
    foreach ($key in @($expected.Keys) + 'DS41_N1X_STREAM_VQ') {
        $prior[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $null)
    }
    Test-HvqModes
    $ExpertPager = $false
    $values = & $settings
    if (!$values.ContainsKey('DS41_N1X_RECLAIM_MIB') -or $null -ne $values.DS41_N1X_RECLAIM_MIB) {
        throw 'Resident launch must clear inherited paging'
    }
    if ($values.Keys -match '^DS41_N1X_(RECLAIM_LIMIT|PAGER|PARKING|SPLIT|VMM|GPU_RESERVE|RAM_RESERVE)') {
        throw 'Resident launch inherited pager settings'
    }
    foreach ($key in $expected.Keys) {
        if ($values[$key] -cne $expected[$key]) {
            throw "$key expected $($expected[$key]), got $($values[$key])"
        }
    }
    $ExpertPager = $true
    $PagerLayers = 6
    $ParkingLimitMiB = 1536
    $GpuReserveMiB = 3584
    $RamReserveMiB = 0
    $ReclaimMiB = 2048
    $ReclaimLimitMiB = 4096
    $values = & $settings
    $pager = @{
        DS41_N1X_RECLAIM_MIB = '2048'
        DS41_N1X_RECLAIM_LIMIT_MIB = '4096'
        DS41_N1X_GPU_RESERVE_MIB = '3584'
        DS41_N1X_RAM_RESERVE_MIB = '0'
        DS41_N1X_PARKING_MIB = '1536'
        DS41_N1X_PAGER_LAYERS = '6'
        DS41_N1X_VMM_LAYERS = '6'
        DS41_N1X_SPLIT_LAYERS = '6'
        DS41_N1X_PAGER_OVERLAP = '1'
    }
    foreach ($key in $pager.Keys) {
        if ($values[$key] -cne $pager[$key]) { throw "Unexpected pager setting $key" }
    }
    $ExpertPager = $false
    $env:DS41_N1X_READERS = '1'
    $env:DS41_N1X_GRAPH_REUSE = '0'
    $env:DS41_N1X_PREFETCH = '0'
    $env:DS41_N1X_CHAT_CACHE = '0'
    $env:DS41_N1X_CHAT_SLOTS = '2'
    $env:DS41_N1X_CHUNK = '2048'
    $env:DS41_N1X_PREFIX = '0'
    $env:DS41_N1X_ADAPTIVE = '0'
    $env:DS41_N1X_Q4K_PIPE = '0'
    $env:DS41_N1X_FP8_PAIR = '0'
    $env:DS41_N1X_STREAM_VQ = '1'
    foreach ($precision in '0','1') {
        $env:DS4_DS41_VQ_FP8 = $precision
        $values = & $settings
        if (!$values.ContainsKey('DS4_CUDA_NO_VQ_ALIGN') -or $null -ne $values.DS4_CUDA_NO_VQ_ALIGN -or
            $values.DS4_DS41_VQ_FP8 -cne $precision) { throw 'Aligned VQ precision override failed' }
        foreach ($key in 'DS41_N1X_READERS','DS41_N1X_GRAPH_REUSE','DS41_N1X_PREFETCH',
                         'DS41_N1X_CHAT_CACHE','DS41_N1X_CHAT_SLOTS','DS41_N1X_CHUNK','DS41_N1X_PREFIX',
                         'DS41_N1X_ADAPTIVE','DS41_N1X_Q4K_PIPE','DS41_N1X_FP8_PAIR') {
            if ($values.ContainsKey($key)) { throw "Launcher overwrote $key" }
        }
    }
    "Matched $($expected.Count) hVQ settings, including automatic chunk sizing. Override checks passed."
} finally {
    foreach ($key in $prior.Keys) { [Environment]::SetEnvironmentVariable($key, $prior[$key]) }
}
