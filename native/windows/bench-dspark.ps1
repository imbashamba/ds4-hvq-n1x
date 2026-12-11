# Compare the N1X resident DSpark profile with target-only decode on the same GGUF.
param([Parameter(Mandatory)][string]$OutputDir, [ValidateRange(1,20)][int]$Repeats = 3)
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot '../../ds4-n1x.ps1'
if ((& $launcher status -Profile ds41f).ServerPid) { throw 'Release the resident server before benchmarking.' }
$dir = New-Item -ItemType Directory -Path $OutputDir -ErrorAction Stop
$cache = $env:LLAMA_ARG_MOE_CACHE_MIB
$prompts = @(
    'Write a Python function that returns the first n Fibonacci numbers, then explain the two initial values and the update step.',
    'Explain how binary search locates a key in a sorted list. Include an example, the termination condition and the time complexity.'
)
try {
    $env:LLAMA_ARG_MOE_CACHE_MIB = '32768'
    foreach ($r in 1..$Repeats) {
        $order = if ($r % 2) { 'off','on' } else { 'on','off' }
        foreach ($mode in $order) {
            & $launcher start -Profile ds41f -MtpMode $mode -Context 4096 -MaxSeqs 1
            try {
                foreach ($prompt in $prompts) {
                    $body = @{
                        model='DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS'
                        messages=@(@{role='user'; content=$prompt})
                        temperature=0; seed=42; max_tokens=64; ignore_eos=$true; cache_prompt=$false
                    } | ConvertTo-Json -Depth 5
                    $watch = [Diagnostics.Stopwatch]::StartNew()
                    $reply = Invoke-RestMethod 'http://127.0.0.1:8081/v1/chat/completions' -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 600
                    $watch.Stop()
                    if ($reply.timings.predicted_n -ne 64 -or !$reply.choices[0].message.content) { throw 'Incomplete generation' }
                    $row = @{repeat=$r; mode=$mode; prompt=$prompt; seconds=$watch.Elapsed.TotalSeconds; timings=$reply.timings; answer=$reply.choices[0].message.content}
                    Add-Content -LiteralPath (Join-Path $dir.FullName 'samples.jsonl') -Value ($row | ConvertTo-Json -Depth 6 -Compress) -Encoding utf8
                    Write-Host "$r $mode $($reply.timings.predicted_per_second) decode tokens/s"
                }
                $log = (& $launcher status -Profile ds41f).ServerLog
                Copy-Item -LiteralPath $log -Destination (Join-Path $dir.FullName "$r-$mode.log")
                $accepted = Select-String -LiteralPath $log -Pattern 'draft acceptance'
                if (($mode -eq 'on') -ne [bool]$accepted) { throw "Unexpected draft activity for $mode" }
            } finally { & $launcher stop -Profile ds41f }
        }
    }
} finally { $env:LLAMA_ARG_MOE_CACHE_MIB = $cache }
