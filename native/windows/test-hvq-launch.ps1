# Regression check for the hVQ child environment. No weights or GPU required.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent | Split-Path -Parent
$source = Join-Path $root 'ds4-n1x.ps1'
$baseline = Join-Path $root 'docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/windows-settings.json'
$expected = Get-Content -LiteralPath $baseline -Raw | ConvertFrom-Json -AsHashtable
$expected.DS41_N1X_GRAPH_IDLE_SEC = '60'
$expected.DS41_N1X_CHAT_CACHE = '1'
$expected.DS41_N1X_CHAT_SLOTS = '4'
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
$prior = @{}
try {
    foreach ($key in @($expected.Keys) + 'DS41_N1X_STREAM_VQ') {
        $prior[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $null)
    }
    $values = & $settings
    # A missing chunk override leaves the compiled 2,048-row limit in force.
    if (!$values.ContainsKey('DS41_N1X_CHUNK')) {
        $forward = Get-Content -LiteralPath (Join-Path $root 'ds4_ds41_forward.inc') -Raw
        if ($forward -notmatch '(?m)^#define DS4_V41_CHUNK\s+(\d+)u\s*$') { throw 'Missing native chunk limit' }
        $values.DS41_N1X_CHUNK = $Matches[1]
    }
    foreach ($key in $expected.Keys) {
        if ($values[$key] -cne $expected[$key]) {
            throw "$key expected $($expected[$key]), got $($values[$key])"
        }
    }
    $env:DS41_N1X_READERS = '1'
    $env:DS41_N1X_GRAPH_REUSE = '0'
    $env:DS41_N1X_PREFETCH = '0'
    $env:DS41_N1X_CHAT_CACHE = '0'
    $env:DS41_N1X_CHAT_SLOTS = '2'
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
                         'DS41_N1X_CHAT_CACHE','DS41_N1X_CHAT_SLOTS','DS41_N1X_PREFIX',
                         'DS41_N1X_ADAPTIVE','DS41_N1X_Q4K_PIPE','DS41_N1X_FP8_PAIR') {
            if ($values.ContainsKey($key)) { throw "Launcher overwrote $key" }
        }
    }
    "Matched $($expected.Count) hVQ settings, including native chunk size. Override checks passed."
} finally {
    foreach ($key in $prior.Keys) { [Environment]::SetEnvironmentVariable($key, $prior[$key]) }
}
