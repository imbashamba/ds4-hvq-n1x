# Manage the native N1X CLI and resident GGUF endpoint.
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0)]
    [ValidateSet('status', 'build', 'prepare', 'test', 'run', 'start', 'stop', 'help')]
    [string]$Action = 'status',
    [Parameter(Position = 1)]
    [string]$Prompt,
    [ValidateSet('ds41f','ds41f-1017','ds41f-1214', 'qwen38fn-best')]
    [string]$Profile = 'qwen38fn-best',
    [string]$Model = "$HOME/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/unsloth/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf",
    [ValidateSet('cuda', 'cpu')]
    [string]$Backend = 'cuda',
    [ValidateRange(1, 2147483647)]
    [int]$MaxTokens = 64,
    [ValidateRange(1, 2147483647)]
    [int]$Context = 512,
    [ValidateRange(1, 2147483647)]
    [int]$MaxSeqs,
    [ValidateSet('auto', 'on', 'off')]
    [string]$MtpMode = 'auto',
    [string]$DraftModel,
    [ValidateRange(1, 5)]
    [int]$MtpDraft = 3,
    [ValidateSet('1','2','3','4','auto','auto3','auto4')]
    [string]$LoopPasses = '1',
    [ValidateRange(0.0, 1.0)]
    [double]$LoopCD = 0,
    [string]$LoopDir = "$PSScriptRoot/target/qfn-loop",
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
# Experimental 1214 STC profile. Keep the installed GGUF profiles independent.
$stcExe = Join-Path $PSScriptRoot 'target/stc-test/ds4-stc.exe'
$stcLog = Join-Path $PSScriptRoot 'target/stc-test/server.stderr.log'
$stcUrl = 'http://127.0.0.1:8081'
$stcResident = @(Get-Process -Name ds4-stc -ErrorAction SilentlyContinue)
$requestedProfile = $Profile
if ($Profile -eq 'ds41f-1017') { $Profile = 'ds41f' }
if ($Profile -ne 'ds41f-1214' -and $stcResident -and $Action -in @('start','test','run')) {
    throw 'Stop the 1214 process before loading a different model.'
}
if ($Profile -eq 'ds41f-1214' -and $Action -ne 'help') {
    if (!$PSBoundParameters.ContainsKey('Model')) {
        $Model = Join-Path $HOME 'models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant'
    }
    if (!$PSBoundParameters.ContainsKey('Context')) { $Context = 16384 }
    if ($Backend -ne 'cuda' -or $Context -gt 16384 -or $MaxSeqs -gt 1 -or $DraftModel -or
        (@('LoopPasses','LoopCD','LoopDir') | Where-Object { $PSBoundParameters.ContainsKey($_) })) {
        throw '1214 STC supports CUDA, one sequence, up to 16384 positions and the embedded DSpark drafter.'
    }
    $modelId = 'DeepSeek-V4.1-Flash-1214-STC-1.5'
    function Test-StcReady {
        try {
            return (Invoke-RestMethod "$stcUrl/v1/models" -TimeoutSec 2).data.id -contains $modelId
        } catch { return $false }
    }
    $owner = @(Get-CimInstance Win32_Process -Filter "Name = 'ds4-stc.exe'" | Where-Object {
        $_.ExecutablePath -eq $stcExe -and $_.CommandLine -match '\sserve\s'
    })
    switch ($Action) {
        'status' {
            [pscustomobject]@{
                Profile=$Profile
                Target=$Model
                Executable=$stcExe
                Built=(Test-Path -LiteralPath $stcExe)
                ServerPid=$owner.ProcessId -join ', '
                Endpoint="$stcUrl/v1"
                Ready=($owner.Count -gt 0 -and (Test-StcReady))
                ServerLog=$stcLog
            }
            return
        }
        'stop' {
            foreach ($item in $owner) {
                $proc = Get-Process -Id $item.ProcessId
                if ($proc.Path -eq $stcExe) { Stop-Process -InputObject $proc; $proc.WaitForExit() }
            }
            return
        }
        'prepare' { throw 'No conversion needed. Use build for the native STC binaries.' }
        'build' {
            if ($stcResident) { throw 'Stop the 1214 process before rebuilding.' }
            & pwsh -NoProfile -File "$PSScriptRoot/native/windows/stc/build.ps1"
            if ($LASTEXITCODE) { throw 'STC build failed.' }
            return
        }
    }
    if ($Action -eq 'start' -and $owner.Count) {
        if (@('Model','Context','MtpMode','MtpDraft','MaxTokens') | Where-Object { $PSBoundParameters.ContainsKey($_) }) {
            throw 'Stop the running 1214 server before changing options.'
        }
        if (Test-StcReady) { "Ready: $stcUrl/v1/models"; return }
        throw "Already starting. See $stcLog"
    }
    if ($stcResident -or (Get-Process -Name ds4,ds4-server,ds4-gguf-server -ErrorAction SilentlyContinue)) {
        throw 'Stop the current model process before loading 1214.'
    }
    if (!(Test-Path -LiteralPath $stcExe)) { throw 'Run .\ds4-n1x.ps1 build -Profile ds41f-1214 first.' }
    $Model = (Resolve-Path -LiteralPath $Model).Path
    $depth = if ($MtpMode -eq 'off') { 0 } else { $MtpDraft }
    $previousPath = $env:Path
    try {
        $env:Path = "$env:CUDA_PATH/bin/arm64;$previousPath"
        if ($Action -eq 'start') {
            if (Get-NetTCPConnection -LocalPort 8081 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8081 is in use.' }
            $proc = Start-Process -FilePath $stcExe -ArgumentList @('serve',('"{0}"' -f $Model),$depth,$Context,$MaxTokens) -WindowStyle Hidden -PassThru -RedirectStandardError $stcLog
            Write-Host "Starting $modelId (PID $($proc.Id), draft depth $depth). Log: $stcLog"
            for ($attempt=0; $attempt -lt 180; $attempt++) {
                if ($proc.HasExited) { throw "STC server exited. See $stcLog" }
                if (Test-StcReady) { "Ready: $stcUrl/v1/models"; return }
                Start-Sleep -Seconds 1
            }
            throw "Server still loading. See $stcLog"
        }
        if ($Action -eq 'run' -and !$Prompt) { throw 'Supply a prompt with -Prompt.' }
        & $stcExe $Action $Model $depth $Context $MaxTokens $Prompt
        if ($LASTEXITCODE) { throw "STC $Action failed ($LASTEXITCODE)." }
        return
    } finally { $env:Path = $previousPath }
}
if ($PSBoundParameters.ContainsKey('MaxSeqs') -and $Action -ne 'start') {
    throw 'Choose -MaxSeqs when starting the resident server.'
}
$Backend = $Backend.ToLowerInvariant()
if ($PSBoundParameters.ContainsKey('MtpMode') -and $Action -ne 'start') { throw 'Choose -MtpMode at startup.' }
if (($DraftModel -or $PSBoundParameters.ContainsKey('MtpDraft')) -and
    ($Profile -ne 'ds41f' -or $Action -ne 'start')) { throw 'Choose DSpark settings with start -Profile ds41f.' }
$exe = Join-Path $PSScriptRoot 'target/n1x/ds4.exe'
$server = Join-Path $PSScriptRoot 'target/n1x/ds4-gguf-server.exe'
$url = 'http://127.0.0.1:8081'
$log = Join-Path $PSScriptRoot 'target/n1x/http.stderr.log'
$qwen = $Profile -eq 'qwen38fn-best'
$loopOptions = @('LoopPasses', 'LoopDir', 'LoopCD') | Where-Object { $PSBoundParameters.ContainsKey($_) }
if ($loopOptions -and (!$qwen -or $Action -ne 'start')) { throw 'Use loop settings with start -Profile qwen38fn-best.' }
if ($LoopPasses -eq '1' -and $LoopCD -ne 0) { throw 'LoopCD needs at least two passes.' }
$LoopPasses = $LoopPasses.ToLowerInvariant()
if ($LoopPasses -like 'auto*' -and $MaxSeqs -gt 1) { throw 'Automatic depth needs one slot.' }
$modelId = 'DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS'
if ($qwen) {
    $server = Join-Path $PSScriptRoot 'target/n1x/ds4-server.exe'
    $log = Join-Path $PSScriptRoot 'target/n1x/qwen38fn-best.stderr.log'
    $modelId = 'qwen/qwen38fn-best'
    if (!$PSBoundParameters.ContainsKey('Model')) {
        $Model = Join-Path $HOME 'models/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid'
        $nativeTarget = Join-Path $HOME 'models/qwen38fn-best-native/target.gguf'
        if (Test-Path -LiteralPath $nativeTarget -PathType Leaf) { $Model = $nativeTarget }
    }
}
function Get-ResidentServer([switch]$OtherProfile) {
    if ($OtherProfile) {
        if ($qwen) {
            $qwen = $false
            $server = Join-Path $PSScriptRoot 'target/n1x/ds4-gguf-server.exe'
        } else {
            $qwen = $true
            $server = Join-Path $PSScriptRoot 'target/n1x/ds4-server.exe'
        }
    }
    $name = [IO.Path]::GetFileName($server)
    foreach ($candidate in Get-CimInstance Win32_Process -Filter "Name = '$name'") {
        if ($candidate.ExecutablePath -ne $server) { continue }
        if ($qwen) {
            if ($candidate.CommandLine -notmatch '(?:^|\s)--profile\s+"?qwen38fn-best"?(?:\s|$)') { continue }
        } elseif ($candidate.CommandLine -match '(?:^|\s)--native-(?:profile|one-shot)(?:\s|$)') { continue }
        Get-Process -Id $candidate.ProcessId -ErrorAction SilentlyContinue
    }
}
function Test-ProfileReady {
    try {
        if ((Invoke-RestMethod "$url/health" -TimeoutSec 2).status -ne 'ok') { return $false }
        return (Invoke-RestMethod "$url/v1/models" -TimeoutSec 2).data.id -contains $modelId
    } catch { return $false }
}
if (!$qwen -and $PSBoundParameters.ContainsKey('Profile') -and $PSBoundParameters.ContainsKey('Model') -and
    $Action -in @('start', 'run', 'test', 'status')) {
    & $exe --profile $Profile -m $Model --identify | Out-Host
    if ($LASTEXITCODE) { throw 'Model does not match the selected profile.' }
}
if ($Action -in @('run','start','test','build') -and (Get-ResidentServer -OtherProfile)) {
    throw 'Stop the other native profile before using the GPU or rebuilding its binaries.'
}
switch ($Action) {
    'prepare' {
        if (!$qwen) { throw 'prepare applies to -Profile qwen38fn-best.' }
        if (Test-Path -LiteralPath $Model -PathType Leaf) {
            & $server --profile $Profile -m $Model --check-config
            if ($LASTEXITCODE) { throw "Existing native artifacts did not pass --check-config for $Model." }
            return
        }
        $source = (Get-Item -LiteralPath $Model).FullName
        $models = Split-Path -LiteralPath $source
        $output = Join-Path $models 'qwen38fn-best-native'
        if (Test-Path -LiteralPath $output) {
            & $server --profile $Profile -m (Join-Path $output 'target.gguf') --check-config
            if ($LASTEXITCODE) { throw "Existing native artifacts did not pass --check-config in $output." }
            return
        }
        & $exe --profile $Profile -m $source --inventory
        if ($LASTEXITCODE) { throw 'W4 target inventory failed.' }
        $stage = New-Item -ItemType Directory -Path "$output.partial-$PID" -ErrorAction Stop
        # Keep operator-provided sidecars. A fresh table only lives through conversion.
        $ple = Join-Path $models 'ds4-qwen38fn-ple-fp8'
        $temporaryPle = !(Test-Path -LiteralPath $ple)
        if ($temporaryPle) {
            $ple = Join-Path $stage.FullName 'ple'
            & $exe --profile $Profile -m $source --prepare-ple $ple
            if ($LASTEXITCODE) { throw 'FP8 PLE preparation failed.' }
        }
        $draft = Join-Path $models 'Qwen3.8-Flash-Next-DFlash2'
        & $Python "$PSScriptRoot/target/n1x/llama-src/convert_hf_to_gguf.py" $draft --target-model-dir $source --outtype bf16 --outfile (Join-Path $stage.FullName 'dflash2.gguf')
        if ($LASTEXITCODE) { throw "DFlash2 conversion failed in $stage." }
        & $Python "$PSScriptRoot/native/windows/prepare-qwen38fn.py" $source $ple (Join-Path $stage.FullName 'target.gguf')
        if ($LASTEXITCODE) { throw "W4 conversion failed in $stage." }
        & $server --profile $Profile -m (Join-Path $stage.FullName 'target.gguf') --check-config
        if ($LASTEXITCODE) { throw "Native target/draft validation failed in $stage." }
        if ($temporaryPle) {
            $table = Get-Item -LiteralPath $ple
            if ($table.Parent.FullName -ne $stage.FullName -or $table.LinkType) { throw "Unexpected table path $ple" }
            foreach ($i in 1..4) {
                Remove-Item -LiteralPath (Join-Path $ple ('ple-fp8-{0:D5}-of-00004.bin' -f $i))
            }
            Remove-Item -LiteralPath (Join-Path $ple 'ple-manifest.json'), (Join-Path $ple 'ple-fp8-weight-scale.bf16.bin')
            [IO.Directory]::Delete($ple)
        }
        # Publish both files together. Directory.Move fails if another preparer won.
        [IO.Directory]::Move($stage.FullName, $output)
        "Prepared $output"
        return
    }
    'help' {
        @'
.\ds4-n1x.ps1 build -Profile ds41f-1214   Build the Windows ARM64 STC host
.\ds4-n1x.ps1 start -Profile ds41f-1214   Experimental STC 1.5 text server with embedded DSpark
.\ds4-n1x.ps1 test -Profile ds41f-1214    Run four greedy answer checks
.\ds4-n1x.ps1 start -Profile ds41f-1017   Same GGUF profile as ds41f
.\ds4-n1x.ps1 status                       Show the selected profile, target, and server readiness
.\ds4-n1x.ps1 start                        Serve Qwen3.8 Flash Next on localhost:8081
.\ds4-n1x.ps1 start -LoopPasses auto       Stock direct answers, two passes for thinking (one slot)
.\ds4-n1x.ps1 start -LoopPasses 3          Fixed three passes with the T3 adapter
.\ds4-n1x.ps1 stop                         Release the resident model and GPU cache
.\ds4-n1x.ps1 prepare -Profile qwen38fn-best   Convert the W4 target, PLE and DFlash2 for native serving
.\ds4-n1x.ps1 build                        Build the native hosts and run model-free smoke checks
.\native\windows\build.ps1 -GgufServerOnly   Build the standalone DeepSeek server for start -Profile ds41f
.\ds4-n1x.ps1 test                         Test the resident HTTP server, or the CLI when stopped
.\ds4-n1x.ps1 run "What is two plus two?"  Generate one answer and exit

The default profile is qwen38fn-best. Use -Profile ds41f for DeepSeek. Qwen uses the prepared W4 target and DFlash2 drafter.
Qwen start accepts -LoopPasses 1 (default), 2, 3, 4, auto, auto3 or auto4. LoopCD defaults to zero.
Prepare the matching loop-tN.gguf in -LoopDir first. Use -MtpMode off for a draft-free comparison.
Start, run and test accept -Backend cuda|cpu and -Model <first-shard.gguf>.
Start accepts -MaxSeqs and -Context. DeepSeek defaults to three slots of 250,000 tokens each. Qwen shares context across slots.
DeepSeek CUDA start detects the 1017 DSpark Q8_0 GGUF beside the target quant directory.
The DSpark confidence cutoff defaults to 0.55. Set LLAMA_ARG_SPEC_DRAFT_P_MIN=0 to disable the cutoff.
With the default DSpark profile, one active prompt can share reads across up to four 2048-row tiles. Set DS4_N1X_LAYER_SWEEP=0 to disable.
DeepSeek can resize the expert cache between 47.5 and 57.25 GiB when memory permits.
Set DS4_N1X_EXTRA_BANKS=0 to cap it at 54 GiB or DS4_N1X_ADAPTIVE_CACHE=0 for prior automatic sizing.
The adaptive worker polls GPU and host memory every second. Set DS4_N1X_BUDGET_NOTIFY=0 to disable extra CUDA wakeups.
Set DS4_N1X_BANK_BALANCE=0 to keep resizing with the original proportional split across expert groups.
Set DS4_N1X_INSPECT_PROMPT=1 before DeepSeek startup to enable localhost POST /apply-template. Off by default.
Set DS4_N1X_DECODER_ROWS=0 to keep shared reads and disable decoder row pruning.
Set DS4_N1X_TRIM_ATTN=0 to keep decoder FFN pruning but run all attention layers.
Set DS4_N1X_COMPACT_ATTN=0 to rebuild dense selection masks during long DeepSeek prefill.
DeepSeek CUDA skips fully hidden index tiles above 16,384 keys by default. Set DS4_N1X_INDEX_SKIP=0 to disable it.
Use -MtpMode on|auto|off, -DraftModel <GGUF> and -MtpDraft 1..5 to control drafting.
DeepSeek CUDA start reads DS4_N1X_PREFILL_ROWS (default 2048). Set DS4_N1X_PREFILL_TARGET_MS
to enable live slicing for competing text requests. The startup cap sets scratch size.
Run also accepts -MaxTokens (default 64) and -Context (default 512).
'@
        return
    }
    'status' {
        $running = Get-Process -Name ds4 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }
        $resident = Get-ResidentServer
        $ready = $false
        if ($resident) {
            $ready = Test-ProfileReady
        }
        [pscustomobject]@{
            Profile = $requestedProfile
            ServerPid = @($resident | Select-Object -ExpandProperty Id) -join ', '
            Endpoint = "$url/v1"
            Ready = $ready
            ServerLog = $log
            Executable = $exe
            Built = Test-Path -LiteralPath $exe -PathType Leaf
            ServerBuilt = Test-Path -LiteralPath $server -PathType Leaf
            Target = $Model
            FirstShard = $Model
            FirstShardPresent = Test-Path -LiteralPath $Model
            RunningPids = @($running | Select-Object -ExpandProperty Id) -join ', '
        }
        return
    }
    'stop' {
        $resident = Get-ResidentServer
        if ($resident) {
            $children = if ($qwen) {
                foreach ($p in $resident) {
                    Get-CimInstance Win32_Process -Filter "Name = 'ds4-gguf-server.exe' AND ParentProcessId = $($p.Id)" |
                        ForEach-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
                }
            }
            $resident | Stop-Process -ErrorAction Stop
            foreach ($p in $resident) { $p.WaitForExit() }
            foreach ($child in $children) { $child.WaitForExit() }
            'Stopped resident GGUF server.'
        } else { 'Resident GGUF server is stopped.' }
        return
    }
    'start' {
        $resident = Get-ResidentServer
        if ($resident) {
            if (@('Model', 'Context', 'Backend', 'MaxSeqs', 'MtpMode', 'DraftModel', 'MtpDraft','LoopPasses','LoopCD','LoopDir') | Where-Object { $PSBoundParameters.ContainsKey($_) }) {
                throw "Stop the running $Profile server before applying launch options."
            }
            if (Test-ProfileReady) {
                Write-Host "$Profile is already ready (PID $($resident.Id))."
                Write-Host "Models: $url/v1/models"
                Write-Host "OpenAI API base URL: $url/v1"
                return
            }
            Write-Host "Waiting for $Profile (PID $($resident.Id)). Log: $log"
        }
        if (!$resident) {
            if (Get-Process -Name ds4 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) {
                throw 'Wait for the active one-shot generation to finish before starting the resident server.'
            }
            if (!(Test-Path -LiteralPath $server -PathType Leaf)) { throw 'Run .\ds4-n1x.ps1 build first.' }
            $shard = (Get-Item -LiteralPath $Model -ErrorAction Stop).FullName
            $network = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
            if ($network.GetActiveTcpListeners().Port -contains 8081) {
                throw 'Port 8081 is in use.'
            }
            if (!$PSBoundParameters.ContainsKey('Context')) { $Context = 250000 }
            $launch = @{
                FilePath = $server
                ArgumentList = @(('"{0}"' -f $shard), $Backend, $Context, 8081)
                WindowStyle = 'Hidden'
                RedirectStandardError = $log
                RedirectStandardOutput = "$log.stdout"
                PassThru = $true
            }
            if ($qwen) {
                $launch.ArgumentList = @('--profile', $Profile, '-m', ('"{0}"' -f $shard), '--backend', $Backend, '--port', 8081)
                if ($PSBoundParameters.ContainsKey('MtpMode')) { $launch.ArgumentList += @('--mtp-mode', $MtpMode.ToLowerInvariant()) }
                if ($LoopPasses -like 'auto*') { $launch.ArgumentList += @('--max-seqs', 1) }
                if ($PSBoundParameters.ContainsKey('Context')) { $launch.ArgumentList += @('--ctx', $Context) }
                if ($PSBoundParameters.ContainsKey('MaxSeqs') -and $LoopPasses -notlike 'auto*') { $launch.ArgumentList += @('--max-seqs', $MaxSeqs) }
            } elseif ($PSBoundParameters.ContainsKey('MaxSeqs')) { $launch.ArgumentList += $MaxSeqs }
            if ($qwen) {
                $adapter = $null
                if ($LoopPasses -ne '1') {
                    $depth = if ($LoopPasses -eq 'auto') { 2 } else { [int]($LoopPasses -replace '^auto', '') }
                    $adapter = (Get-Item -LiteralPath (Join-Path $LoopDir "loop-t$depth.gguf")).FullName
                    Write-Host "Flash Next passes=$LoopPasses LoopCD=$LoopCD adapter=$adapter"
                }
                $settings = @{
                    DS4_QFN_PASSES = $LoopPasses
                    DS4_QFN_ADAPTER = $adapter
                    DS4_QFN_LOOP_CD = $LoopCD.ToString([Globalization.CultureInfo]::InvariantCulture)
                }
            } else {
                $quantDir = (Get-Item -LiteralPath $shard).Directory
                $draftName = 'dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf'
                $candidate = Join-Path $quantDir.Parent.FullName $draftName
                if ($DraftModel) { $candidate = (Get-Item -LiteralPath $DraftModel).FullName }
                $enabled = $Backend -eq 'cuda' -and $MtpMode -ne 'off' -and (Test-Path -LiteralPath $candidate -PathType Leaf)
                if (!$enabled -and ($MtpMode -eq 'on' -or $DraftModel -or $PSBoundParameters.ContainsKey('MtpDraft'))) {
                    throw 'DSpark requires CUDA, enabled MTP and a matching draft GGUF.'
                }
                # Pass options to this child only. The backend verifies the DFLASH graph on load.
                $settings = @{
                    LLAMA_ARG_SPEC_TYPE = 'none'; LLAMA_ARG_SPEC_DRAFT_MODEL = $null
                    LLAMA_ARG_SPEC_DRAFT_N_MAX = $null; LLAMA_ARG_N_GPU_LAYERS_DRAFT = $null
                }
                if ($enabled) {
                    $settings.LLAMA_ARG_SPEC_TYPE = 'draft-dspark'
                    $settings.LLAMA_ARG_SPEC_DRAFT_MODEL = $candidate
                    $settings.LLAMA_ARG_SPEC_DRAFT_N_MAX = "$MtpDraft"
                    $settings.LLAMA_ARG_N_GPU_LAYERS_DRAFT = '99'
                    Write-Host "DSpark: $candidate (maximum $MtpDraft draft tokens)"
                } else { Write-Host 'DSpark off.' }
            }
            $prior = @{}
            try {
                foreach ($key in $settings.Keys) {
                    $prior[$key] = [Environment]::GetEnvironmentVariable($key)
                    if ($null -eq $settings[$key]) { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
                    else { [Environment]::SetEnvironmentVariable($key, $settings[$key]) }
                }
                $process = Start-Process @launch
            } finally {
                foreach ($key in $prior.Keys) {
                    if ($null -eq $prior[$key]) { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
                    else { [Environment]::SetEnvironmentVariable($key, $prior[$key]) }
                }
            }
            Write-Host "Loading the model (PID $($process.Id)). Log: $log"
        } else {
            $process = $resident
        }
        $deadline = (Get-Date).AddMinutes(5)
        while (!$process.HasExited -and (Get-Date) -lt $deadline) {
            try {
                if (Test-ProfileReady) {
                    Write-Host "Ready. Models: $url/v1/models"
                    Write-Host "OpenAI API base URL: $url/v1"
                    return
                }
            } catch {}
            Start-Sleep -Milliseconds 500
        }
        if ($process.HasExited) { throw "Server exited with $($process.ExitCode). See $log" }
        throw "Server is still loading. Use status or inspect $log."
    }
    'build' {
        if (Get-ResidentServer) { throw 'Stop the resident server before rebuilding its DLLs.' }
        & "$PSScriptRoot/native/windows/build.ps1" -Smoke
        return
    }
}

if ($Action -eq 'run' -and [string]::IsNullOrWhiteSpace($Prompt)) {
    throw 'Supply a prompt, for example: .\ds4-n1x.ps1 run "What is two plus two?"'
}
if (Get-ResidentServer) {
    if (!(Test-ProfileReady)) { throw "Profile $Profile is not ready on $url." }
    if ($PSBoundParameters.ContainsKey('Model') -or $PSBoundParameters.ContainsKey('Backend') -or
        $PSBoundParameters.ContainsKey('Context')) { throw 'Choose the model, backend and context when starting the server.' }
    if ($qwen -and $Action -eq 'test') {
        $payload = @{model=$modelId; messages=@(@{role='user';content='What is two plus two? Reply with just the digit.'});
            temperature=0; max_tokens=12; chat_template_kwargs=@{enable_thinking=$false}} | ConvertTo-Json -Depth 5
        $reply = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -Body $payload -ContentType 'application/json' -TimeoutSec 1200
        if ($reply.choices[0].message.content.Trim() -ne '4') { throw "Unexpected smoke response: $($reply.choices[0].message.content)" }
        'qwen38fn-best chat smoke passed.'
        return
    }
    if ($Action -eq 'test') {
        & python "$PSScriptRoot/native/windows/smoke-http.py"
        exit $LASTEXITCODE
    }
    $request = @{
        model = $modelId
        messages = @(@{role = 'user'; content = $Prompt})
        max_tokens = $MaxTokens
        temperature = 0
    }
    if ($qwen) { $request.chat_template_kwargs = @{enable_thinking=$false} }
    $request = $request | ConvertTo-Json -Depth 4 -Compress
    $answer = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -Body $request -ContentType 'application/json; charset=utf-8' -TimeoutSec 3600
    $answer.choices[0].message.content
    return
}
if ($qwen) {
    $promptText = if ($Action -eq 'test') { 'What is two plus two? Reply with just the digit.' } else { $Prompt }
    & $exe --profile $Profile -m $Model --backend $Backend --ctx $Context --nothink --temp 0 -n $MaxTokens -p $promptText
    exit $LASTEXITCODE
}
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Run .\ds4-n1x.ps1 build first.' }
if (!(Test-Path -LiteralPath $Model -PathType Leaf)) { throw "First shard missing: $Model" }
if ($Action -eq 'test') {
    & python "$PSScriptRoot/native/windows/smoke-gguf.py" $exe $Model --backend $Backend
} else {
    & $exe -m $Model --backend $Backend --ctx $Context --threads 12 --nothink --temp 0 -n $MaxTokens -p $Prompt
}
exit $LASTEXITCODE
