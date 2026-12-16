# Compare fresh servers on a full conversation. Use -Smoke for short requests.
param(
    [Parameter(Mandatory)][string]$OutputDir,
    [ValidateRange(1,20)][int]$Repeats = 2,
    [switch]$Smoke,
    # Administrator only. Return GPU 0 to automatic clocks after each arm.
    [switch]$LockGpuClock,
    # The OEM performance mode can change independently of powercfg.
    [string]$PowerMode = 'unrecorded',
    [ValidateSet('DSpark','Slots','Rows','Confidence','Depth','Prune','IndexSkip','LayerSweep','DecoderRows','PredictExperts','SweepTiles','ExpertCache','ExpertBanks','ExtraBanks','ReadOverlap','CheckpointSweep','EarlyGate','AttentionRows','CompactAttention')][string]$Compare = 'DSpark',
    [ValidateRange(0,1)][double[]]$Cutoffs = @(0,0.4,0.55,0.7),
    # Compare selected pairs without a full depth-by-cutoff sweep.
    [ValidatePattern('^[1-3]@(0\.[0-9]{2}|1\.00)$')]
    [string[]]$DraftPolicies = @('2@0.55','3@0.55'),
    [ValidateRange(1,4)][int]$MaxSeqs,
    [ValidateSet('Guide','CodeReview','LongCodeReview','Operations','LongSession')][string]$Workload = 'Guide'
)
$ErrorActionPreference = 'Stop'
if ($Compare -eq 'Slots' -and $MaxSeqs) { throw 'The slot comparison sets both slot counts.' }
if ($Smoke -and $Compare -ne 'DSpark') { throw 'Use full sessions to compare tuning options.' }
if ($Smoke -and $PSBoundParameters.ContainsKey('Workload')) { throw 'Smoke uses its own short prompts.' }
if ($Workload -eq 'LongSession' -and $Compare -ne 'CompactAttention') { throw 'Use LongSession with CompactAttention.' }
if ($Compare -eq 'CompactAttention') {
    if ($PSBoundParameters.ContainsKey('Workload') -and $Workload -ne 'LongSession') { throw 'CompactAttention uses a fixed long session.' }
    $Workload = 'LongSession'
}
if ($Compare -eq 'IndexSkip') {
    if ($PSBoundParameters.ContainsKey('Workload') -and $Workload -ne 'LongCodeReview') {
        throw 'Only LongCodeReview crosses the 16,384-key cutoff.'
    }
    $Workload = 'LongCodeReview'
    if ($env:LLAMA_DSV41_SPARSE -eq '0') { throw 'IndexSkip requires sparse attention.' }
}
if ($PSBoundParameters.ContainsKey('Cutoffs') -and $Compare -ne 'Confidence') { throw 'Use -Cutoffs with -Compare Confidence.' }
if ($PSBoundParameters.ContainsKey('DraftPolicies') -and $Compare -ne 'Depth') {
    throw 'Use -DraftPolicies with -Compare Depth.'
}
if ($Compare -eq 'Depth' -and ($DraftPolicies.Count -lt 2 -or
        ($DraftPolicies | Sort-Object -Unique).Count -ne $DraftPolicies.Count)) {
    throw 'Provide at least two distinct depth@cutoff pairs, e.g. 2@0.55 and 3@0.55.'
}
if ($Cutoffs.Count -lt 2 -or ($Cutoffs | Sort-Object -Unique).Count -ne $Cutoffs.Count) {
    throw 'Provide at least two distinct confidence cutoffs.'
}
$launcher = Join-Path $PSScriptRoot '../../ds4-n1x.ps1'
function Get-ServerReadBytes([int]$ServerPid) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $ServerPid"
    if (!$process) { throw 'The server exited during the benchmark.' }
    return [uint64]$process.ReadTransferCount
}

function Get-FixturePrefix([string]$File, [int]$Length, [string]$Revision = 'd65b5e69') {
    # Read the UTF-8 blob directly. The Windows console code page changed
    # the guide by 43 tokens even with the same Git revision.
    $reader = [Diagnostics.Process]::new()
    try {
        $reader.StartInfo = [Diagnostics.ProcessStartInfo]@{
            FileName = 'git'
            WorkingDirectory = "$PSScriptRoot/../.."
            Arguments = "show ${Revision}:$File"
            UseShellExecute = $false
            CreateNoWindow = $true
            RedirectStandardOutput = $true
            StandardOutputEncoding = [Text.Encoding]::UTF8
        }
        [void]$reader.Start()
        $doc = $reader.StandardOutput.ReadToEnd()
        $reader.WaitForExit()
        if ($reader.ExitCode -or $doc.Length -lt $Length) { throw "Missing $File at $Revision." }
        if (!$Length) { return $doc }
        return $doc.Substring(0, $Length)
    } finally {
        $reader.Dispose()
    }
}

if ((& $launcher status -Profile ds41f-1017).ServerPid) { throw 'Release the resident server before benchmarking.' }
$dir = New-Item -ItemType Directory -Path $OutputDir -ErrorAction Stop
$powerScheme = (powercfg /getactivescheme) -join ' '
$cache = $env:LLAMA_ARG_MOE_CACHE_MIB
$adaptive = $env:DS4_N1X_ADAPTIVE_CACHE
$balance = $env:DS4_N1X_BANK_BALANCE
$extra = $env:DS4_N1X_EXTRA_BANKS
$overlap = $env:DS4_N1X_OVERLAP_READS
$rows = $env:DS4_N1X_PREFILL_ROWS
$threshold = $env:LLAMA_ARG_SPEC_DRAFT_P_MIN
$prune = $env:DS4_N1X_PRUNE
$indexSkip = $env:DS4_N1X_INDEX_SKIP
$sweep = $env:DS4_N1X_LAYER_SWEEP
$tiles = $env:DS4_N1X_SWEEP_TILES
$checkpoint = $env:DS4_N1X_CHECKPOINT_SWEEP
$gate = $env:DS4_N1X_EARLY_GATE
$attention = $env:DS4_N1X_TRIM_ATTN
$compact = $env:DS4_N1X_COMPACT_ATTN
$hash = $env:DS4_N1X_CHECKPOINT_HASH
$decoderRows = $env:DS4_N1X_DECODER_ROWS
$predict = $env:DS4_N1X_PREDICT_EXPERTS
$launch = @{MaxSeqs = 3}
if ($MaxSeqs) { $launch.MaxSeqs = $MaxSeqs }
if (!$Smoke) {
    # Pin inputs so local edits cannot change the benchmark.
    if ($Compare -eq 'CompactAttention') {
        $files = 'README.md','crates/ds4-server/src/bin/ds4-server-rs.rs','docs/architecture/runtime.md',
                 'docs/serving/host-memory-guard.md','docs/playbooks/optimization.md','docs/models/families.md'
        $parts = foreach ($file in $files) { Get-FixturePrefix $file 0 }
        $prefix = $parts -join "`n`n"
        $request = 'Review this Rust server and its operator documentation. Give three concrete checks for diagnosing a slowdown during a long session.'
        $followup = (Get-FixturePrefix 'docs/playbooks/profiling.md' 34000) + "`n`n" +
                    'Use this additional profiling guide to refine those checks. Cite the measurements you would use.'
    } elseif ($Workload -eq 'Operations') {
        $parts = foreach ($file in 'architecture/runtime','serving/host-memory-guard','playbooks/optimization') {
            Get-FixturePrefix "docs/$file.md" 0 'a19a758b'
        }
        $prefix = ($parts -join "`n`n").Substring(0, 36200)
        $request = 'Explain how to investigate a slowdown after a long conversation on this server. Distinguish prefill, decode and memory pressure. Include actionable checks and explain why each one helps.'
        $followup = 'Give three concrete tests with expected results.'
    } elseif ($Workload -ne 'Guide') {
        $fixture = 'crates/ds4-server/src/bin/ds4-server-rs.rs'
        if ($Workload -eq 'LongCodeReview') {
            $prefix = (Get-FixturePrefix 'README.md' 28200) + "`n`n" + (Get-FixturePrefix $fixture 48000)
        } else {
            $prefix = Get-FixturePrefix $fixture 34400
        }
        $request = 'Review this Rust server for error handling, configuration and maintainability. Cite specific functions and give practical improvements.'
        $followup = 'Now propose three tests with concrete example inputs and assertions. Include Rust snippets.'
    } else {
        $prefix = Get-FixturePrefix 'README.md' 28200
        $request = 'Write a detailed operator guide for the N1X. Cover setup, startup, cache sizing and safe shutdown. Give concrete PowerShell examples.'
        $followup = 'Now write a Python client for a two-turn cached chat with this server. Include streaming and timing checks.'
    }
    $prompts = @(($prefix + "`n`n" + $request), $followup)
    $limits = if ($Compare -eq 'CompactAttention') { 48,32 } else { 256,192 }
} else {
    $launch.Context = 4096
    if (!$MaxSeqs) { $launch.MaxSeqs = 1 }
    $prompts = @(
        'Write a Python function that returns the first n Fibonacci numbers, then explain the two initial values and the update step.',
        'Explain how binary search locates a key in a sorted list. Include an example, the termination condition and the time complexity.'
    )
    $limits = 64,64
}
try {
    # Each comparison inherits the earlier prefill optimizations.
    $sampled = $Compare -in 'ExtraBanks','ReadOverlap'
    $earlyGate = $sampled -or $Compare -in 'Depth','AttentionRows','CompactAttention'
    $useCheckpoint = $earlyGate -or $Compare -eq 'EarlyGate'
    $balanced = $useCheckpoint -or $Compare -eq 'CheckpointSweep'
    $checkStates = $balanced -and $Compare -ne 'Depth'
    $adaptiveBanks = $balanced -or $Compare -eq 'ExpertBanks'
    $fourTiles = $adaptiveBanks -or $Compare -eq 'ExpertCache'
    $checkTiles = $fourTiles -or $Compare -eq 'SweepTiles'
    $checkParity = $Compare -in 'LayerSweep','DecoderRows','PredictExperts' -or ($checkTiles -and $Compare -ne 'Depth')

    $env:DS4_N1X_EARLY_GATE = if ($earlyGate) { '1' } else { '0' }
    $env:DS4_N1X_CHECKPOINT_SWEEP = '0'
    if ($useCheckpoint) {
        $env:DS4_N1X_CHECKPOINT_SWEEP = '1'
        $env:DS4_N1X_PREDICT_EXPERTS = '1'
    }
    if ($balanced) { $env:DS4_N1X_BANK_BALANCE = '1' }
    if ($checkStates) {
        $env:DS4_N1X_CHECKPOINT_HASH = '1'
    }
    # Keep prior benchmarks at their original capacity.
    $env:DS4_N1X_EXTRA_BANKS = if ($Compare -eq 'ReadOverlap' -and $extra -eq '1') { '1' } else { '0' }
    $env:DS4_N1X_OVERLAP_READS = '0'
    if ($sampled) {
        $depth = 3
        $cutoff = '0.55'
        $launch.MtpDraft = $depth
        $env:LLAMA_ARG_SPEC_DRAFT_P_MIN = $cutoff
    }
    if ($adaptiveBanks) {
        $env:LLAMA_ARG_MOE_CACHE_MIB = $null
        $env:DS4_N1X_ADAPTIVE_CACHE = '1'
    } else {
        $env:DS4_N1X_ADAPTIVE_CACHE = '0'
    }
    if ($Smoke) { $env:LLAMA_ARG_MOE_CACHE_MIB = '32768' }
    if ($Compare -in 'DSpark','Rows','Slots') { $env:DS4_N1X_LAYER_SWEEP = '0' }
    if ($Compare -in 'LayerSweep','DecoderRows','PredictExperts') { $env:DS4_N1X_SWEEP_TILES = '2' }
    if ($checkTiles -or $Compare -eq 'PredictExperts') {
        if ($launch.MaxSeqs -ne 3) { throw "$Compare requires three slots." }
        $env:DS4_N1X_LAYER_SWEEP = '1'
        $env:DS4_N1X_PREFILL_ROWS = '2048'
        if ($fourTiles) { $env:DS4_N1X_SWEEP_TILES = '4' }
    } elseif ($Compare -eq 'DecoderRows') {
        $env:DS4_N1X_PRUNE = '1'
        $env:DS4_N1X_LAYER_SWEEP = '1'
        $env:DS4_N1X_PREFILL_ROWS = '2048'
    } elseif ($Compare -eq 'LayerSweep') {
        # Pairing also enables prediction on the default profile.
        $env:DS4_N1X_PREDICT_EXPERTS = '0'
        $env:DS4_N1X_DECODER_ROWS = '0'
        $env:DS4_N1X_PREFILL_ROWS = '2048'
    } elseif ($Compare -eq 'IndexSkip') {
        $env:DS4_N1X_PRUNE = '1'
    } elseif ($Compare -ne 'DSpark') {
        $env:LLAMA_ARG_MOE_CACHE_MIB = '47104'
        $env:DS4_N1X_PREFILL_ROWS = '4096'
    }
    $arms = switch ($Compare) {
        'DSpark' { 'off','on' }
        'Slots' { '3','4' }
        'Rows' { '2048','4096' }
        'Depth' { $DraftPolicies }
        'Confidence' { foreach ($value in $Cutoffs) { $value.ToString([cultureinfo]::InvariantCulture) } }
        'Prune' { '0','1' }
        'IndexSkip' { '0','1' }
        'LayerSweep' { '0','1' }
        'DecoderRows' { '0','1' }
        'PredictExperts' { '0','1' }
        'SweepTiles' { '2','4' }
        # Pin both capacities so desktop memory use cannot resize the control.
        'ExpertCache' { '48640','55296' }
        'ExpertBanks' { '0','1' }
        'ExtraBanks' { '0','1' }
        'ReadOverlap' { '0','1' }
        'CheckpointSweep' { '0','1' }
        'EarlyGate' { '0','1' }
        'AttentionRows' { '0','1' }
        'CompactAttention' { '0','1' }
    }
    $results = @{}
    foreach ($arm in $arms) {
        $results[$arm] = @{ seconds=@(); decode_ms=0.0; bytes=0.0; accepted=0; proposed=0 }
    }
    foreach ($r in 1..$Repeats) {
        $reference = @{}
        $order = $arms.Clone()
        if ($r % 2 -eq 0) { [array]::Reverse($order) }
        foreach ($arm in $order) {
            $summary = $results[$arm]
            $mode = 'on'
            switch ($Compare) {
                'DSpark' { $mode = $arm }
                'Slots' { $launch.MaxSeqs = [int]$arm }
                'Rows' { $env:DS4_N1X_PREFILL_ROWS = $arm }
                'Depth' {
                    $depth, $cutoff = $arm.Split('@')
                    $launch.MtpDraft = [int]$depth
                    $env:LLAMA_ARG_SPEC_DRAFT_P_MIN = $cutoff
                }
                'Confidence' { $env:LLAMA_ARG_SPEC_DRAFT_P_MIN = $arm }
                'Prune' { $env:DS4_N1X_PRUNE = $arm }
                'IndexSkip' { $env:DS4_N1X_INDEX_SKIP = $arm }
                'LayerSweep' { $env:DS4_N1X_LAYER_SWEEP = $arm }
                'DecoderRows' { $env:DS4_N1X_DECODER_ROWS = $arm }
                'PredictExperts' { $env:DS4_N1X_PREDICT_EXPERTS = $arm }
                'SweepTiles' { $env:DS4_N1X_SWEEP_TILES = $arm }
                'ExpertCache' { $env:LLAMA_ARG_MOE_CACHE_MIB = $arm }
                'ExpertBanks' { $env:DS4_N1X_BANK_BALANCE = $arm }
                'ExtraBanks' { $env:DS4_N1X_EXTRA_BANKS = $arm }
                'ReadOverlap' { $env:DS4_N1X_OVERLAP_READS = $arm }
                'CheckpointSweep' { $env:DS4_N1X_CHECKPOINT_SWEEP = $arm }
                'EarlyGate' { $env:DS4_N1X_EARLY_GATE = $arm }
                'AttentionRows' { $env:DS4_N1X_TRIM_ATTN = $arm }
                'CompactAttention' { $env:DS4_N1X_COMPACT_ATTN = $arm }
            }
            $locked = $false
            & $launcher start -Profile ds41f-1017 -MtpMode $mode @launch
            try {
                if ($LockGpuClock) {
                    $reply = nvidia-smi -i 0 -lgc 1800,1800
                    $locked = $LASTEXITCODE -eq 0
                    if (!$locked -or "$reply" -notmatch 'GPU clocks set') { throw "Clock lock failed. $reply" }
                }
                $server = & $launcher status -Profile ds41f-1017
                $messages = @()
                $seconds = 0
                for ($turn = 0; $turn -lt $prompts.Count; $turn++) {
                    $prompt = $prompts[$turn]
                    $messages += @{role='user'; content=$prompt}
                    $body = @{
                        model='DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS'
                        messages=$messages
                        temperature=0; seed=42; max_tokens=$limits[$turn]; ignore_eos=$true; cache_prompt=(!$Smoke)
                    }
                    if ($sampled) {
                        $body.temperature = 1.0
                        $body.top_p = 1.0
                        $body.top_k = 0
                        $body.min_p = 0.0
                    }
                    $body = $body | ConvertTo-Json -Depth 5
                    $before = Get-ServerReadBytes $server.ServerPid
                    $watch = [Diagnostics.Stopwatch]::StartNew()
                    $reply = Invoke-RestMethod 'http://127.0.0.1:8081/v1/chat/completions' -Method Post -Body $body -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
                    $watch.Stop()
                    $readBytes = (Get-ServerReadBytes $server.ServerPid) - $before
                    if ($reply.timings.predicted_n -ne $limits[$turn] -or !$reply.choices[0].message.content) { throw 'Incomplete generation' }
                    if (!$Smoke) {
                        if ($Compare -eq 'IndexSkip' -and ($reply.timings.prompt_n + $reply.timings.cache_n) -le 16384) {
                            throw 'Session did not cross the index block cutoff.'
                        }
                        if (!$turn -and $reply.timings.prompt_n -lt 8192) { throw 'Session started below 8K tokens.' }
                        if ($turn -and $reply.timings.cache_n -lt 8192) { throw 'Session lost its 8K prefix.' }
                        $messages += @{role='assistant'; content=$reply.choices[0].message.content}
                    } else { $messages = @() }
                    $row = @{
                        repeat=$r; mode=$mode; compare=$Compare; arm=$arm; slots=$launch.MaxSeqs; turn=$turn
                        workload=if ($Smoke) { 'Smoke' } else { $Workload }
                        lock_mhz=if ($locked) {1800} else {$null}
                        sm_mhz_after_reply=$(if ($locked) { [int](nvidia-smi -i 0 --query-gpu=clocks.sm --format=csv,noheader,nounits) })
                        power_mode=$PowerMode; power_scheme=$powerScheme
                        rows=$env:DS4_N1X_PREFILL_ROWS; cache_mib=$env:LLAMA_ARG_MOE_CACHE_MIB
                        prompt=$prompt; seconds=$watch.Elapsed.TotalSeconds; read_bytes=$readBytes
                        timings=$reply.timings; answer=$reply.choices[0].message.content
                    }
                    Add-Content -LiteralPath (Join-Path $dir.FullName 'samples.jsonl') -Value ($row | ConvertTo-Json -Depth 6 -Compress) -Encoding utf8
                    if ($checkParity -or $Compare -eq 'Depth') {
                        $t = $reply.timings
                        $expectedPrompt = @{ Guide=9113; CodeReview=8461; LongCodeReview=20635; Operations=9570; LongSession=58747 }[$Workload]
                        if (!$turn -and $expectedPrompt -and $t.prompt_n -ne $expectedPrompt) {
                            throw "Expected $expectedPrompt prompt tokens, got $($t.prompt_n)."
                        }
                    }
                    if ($Compare -eq 'Depth') {
                        # Different verification widths can change generated text.
                        if ($reference.ContainsKey($turn) -and $reference[$turn] -cne $row.answer) {
                            Write-Warning "Depth changed turn $turn text. Check samples.jsonl before comparing speed."
                        } else {
                            $reference[$turn] = $row.answer
                        }
                    } elseif ($checkParity) {
                        $signature = @($t.prompt_n, $t.cache_n, $t.draft_n, $t.draft_n_accepted, $row.answer) -join '|'
                        if ($reference.ContainsKey($turn) -and $reference[$turn] -cne $signature) {
                            throw "$Compare changed turn $turn text, prompt reuse or draft counts."
                        }
                        $reference[$turn] = $signature
                    }
                    $seconds += $watch.Elapsed.TotalSeconds
                    $summary.decode_ms += $reply.timings.predicted_ms
                    $summary.bytes += $readBytes
                    $summary.accepted += [int]$reply.timings.draft_n_accepted
                    $summary.proposed += [int]$reply.timings.draft_n
                    Write-Host "$r $arm $($reply.timings.prompt_n) new, $($reply.timings.cache_n) reused, $($reply.timings.predicted_per_second) decode tokens/s"
                }
                $log = $server.ServerLog
                Copy-Item -LiteralPath $log -Destination (Join-Path $dir.FullName "$r-$arm.log")
                if ($Compare -eq 'CompactAttention') {
                    $hit = Select-String -LiteralPath $log -SimpleMatch 'compact attention active'
                    if (($arm -eq '1') -ne [bool]$hit) { throw "Unexpected compact attention in arm $arm." }
                }
                if ($Compare -eq 'AttentionRows') {
                    $hit = Select-String -LiteralPath $log -SimpleMatch 'decoder attention rows'
                    if (($arm -eq '1') -ne [bool]$hit) { throw "Unexpected attention pruning in arm $arm." }
                }
                if ($Compare -eq 'ReadOverlap') {
                    $hit = Select-String -LiteralPath $log -SimpleMatch 'predicted reads before final confirmed upload'
                    if (($arm -eq '1') -ne [bool]$hit) { throw "Unexpected prediction timing in arm $arm." }
                }
                if ($Compare -eq 'EarlyGate') {
                    $hit = Select-String -LiteralPath $log -SimpleMatch 'launched gate/up before down read completion'
                    if (($arm -eq '1') -ne [bool]$hit) { throw "Unexpected gate schedule for arm $arm." }
                }
                if ($checkStates) {
                    $joined = Select-String -LiteralPath $log -Pattern '^ds41: staged \d+ checkpoint slices'
                    # LongSession reaches both checkpoint splits beyond the staging limit.
                    $expectJoined = $Workload -ne 'LongSession' -and ($Compare -ne 'CheckpointSweep' -or $arm -eq '1')
                    if ($expectJoined -ne [bool]$joined) { throw "Unexpected checkpoint sweep in arm $arm." }
                    $states = @(Select-String -LiteralPath $log -Pattern '^ds41: checkpoint ' | ForEach-Object { $_.Line })
                    if (!$states.Count) { throw 'Missing checkpoint hashes.' }
                    $digest = $states -join '|'
                    if ($reference.ContainsKey('states') -and $reference.states -cne $digest) {
                        throw 'Target or draft checkpoint changed.'
                    }
                    $reference.states = $digest
                }
                if ($adaptiveBanks) {
                    $active = Select-String -LiteralPath $log -SimpleMatch 'balanced banks active'
                    if (($Compare -ne 'ExpertBanks' -or $arm -eq '1') -ne [bool]$active) { throw "Unexpected bank allocation in arm $arm." }
                    $expectedMiB = if ($env:DS4_N1X_EXTRA_BANKS -eq '1') { 58624 } else { 55296 }
                    if (!(Select-String -LiteralPath $log -SimpleMatch "adaptive expert cache $expectedMiB MiB") -or
                        (Select-String -LiteralPath $log -Pattern '^ds41: expert cache ')) {
                        throw "$Compare requires stable adaptive capacity at $expectedMiB MiB."
                    }
                }
                if ($checkTiles) {
                    $expectedTiles = if ($Compare -eq 'SweepTiles') { [int]$arm } else { 4 }
                    if ($env:DS4_N1X_CHECKPOINT_SWEEP -eq '1' -and $Workload -notin 'LongCodeReview','LongSession') {
                        $expectedTiles = 5
                    }
                    $groups = Select-String -LiteralPath $log -Pattern 'sharing expert reads across (\d+(?: \+ \d+)*) rows'
                    $widths = foreach ($group in $groups) { ($group.Matches[0].Groups[1].Value -split ' \+ ').Count }
                    if (($widths | Measure-Object -Maximum).Maximum -ne $expectedTiles) {
                        throw "Expected a maximum of $expectedTiles tiles in a sweep."
                    }
                }
                if ($Compare -eq 'LayerSweep') {
                    $paired = Select-String -LiteralPath $log -SimpleMatch 'sharing expert reads across'
                    if (($arm -eq '1') -ne [bool]$paired) { throw "Unexpected layer sweep activity for arm $arm" }
                }
                if ($Compare -eq 'PredictExperts') {
                    $hit = Select-String -LiteralPath $log -SimpleMatch 'reused predicted expert read'
                    if (($arm -eq '1') -ne [bool]$hit) { throw "Unexpected expert read-ahead for arm $arm" }
                }
                if ($Compare -eq 'DecoderRows') {
                    $trimmed = Select-String -LiteralPath $log -SimpleMatch 'decoder FFN rows'
                    if (($arm -eq '1') -ne [bool]$trimmed) { throw "Unexpected decoder pruning for arm $arm" }
                    if (!(Select-String -LiteralPath $log -SimpleMatch 'sharing expert reads across')) {
                        throw "DecoderRows requires a layer sweep in both arms."
                    }
                }
                $accepted = Select-String -LiteralPath $log -Pattern 'draft acceptance'
                # A strict confidence cutoff can reject the entire draft.
                if ($sampled -or $Compare -eq 'Depth') {
                    $expected = "n_max=$depth, n_min=0, p_min=$cutoff"
                    if (!(Select-String -LiteralPath $log -SimpleMatch $expected)) { throw "Expected $expected" }
                    if (!(Select-String -LiteralPath $log -SimpleMatch 'launched gate/up before down read completion')) {
                        throw 'Early gate launch was inactive.'
                    }
                } elseif ($Compare -eq 'Confidence') {
                    $expected = ([double]$arm).ToString('F2',[cultureinfo]::InvariantCulture)
                    if (!(Select-String -LiteralPath $log -SimpleMatch "p_min=$expected")) { throw "Expected cutoff $expected" }
                } elseif (($mode -eq 'on') -ne [bool]$accepted) { throw "Unexpected draft activity for $mode" }
                $summary.seconds += $seconds
            } finally {
                try {
                    if ($locked) {
                        nvidia-smi -i 0 -rgc
                        if ($LASTEXITCODE) { throw 'Could not restore automatic GPU clocks.' }
                    }
                } finally { & $launcher stop -Profile ds41f-1017 }
            }
        }
    }
    foreach ($arm in $arms) {
        $summary = $results[$arm]
        $stats = $summary.seconds | Measure-Object -Average -Minimum -Maximum
        Write-Host ("$Compare $arm mean {0:N2} s, range {1:N2} to {2:N2} s" -f $stats.Average,$stats.Minimum,$stats.Maximum)
        Write-Host ("Mean decode {0:N2} s, reads {1:N2} GB, drafts {2}/{3} accepted overall" -f
            ($summary.decode_ms / $Repeats / 1000),($summary.bytes / $Repeats / 1e9),$summary.accepted,$summary.proposed)
    }
} finally {
    $env:LLAMA_ARG_SPEC_DRAFT_P_MIN = $threshold
    $env:DS4_N1X_PRUNE = $prune
    $env:DS4_N1X_INDEX_SKIP = $indexSkip
    $env:DS4_N1X_LAYER_SWEEP = $sweep
    $env:DS4_N1X_SWEEP_TILES = $tiles
    $env:DS4_N1X_EARLY_GATE = $gate
    $env:DS4_N1X_TRIM_ATTN = $attention
    $env:DS4_N1X_COMPACT_ATTN = $compact
    $env:DS4_N1X_CHECKPOINT_SWEEP = $checkpoint
    $env:DS4_N1X_CHECKPOINT_HASH = $hash
    $env:DS4_N1X_DECODER_ROWS = $decoderRows
    $env:DS4_N1X_PREDICT_EXPERTS = $predict
    $env:LLAMA_ARG_MOE_CACHE_MIB = $cache
    $env:DS4_N1X_ADAPTIVE_CACHE = $adaptive
    $env:DS4_N1X_BANK_BALANCE = $balance
    $env:DS4_N1X_EXTRA_BANKS = $extra
    $env:DS4_N1X_OVERLAP_READS = $overlap
    $env:DS4_N1X_PREFILL_ROWS = $rows
}
