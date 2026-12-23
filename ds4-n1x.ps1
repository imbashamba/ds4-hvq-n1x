# Manage the native N1X CLI and resident servers.
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0)]
    [ValidateSet('doctor', 'status', 'build', 'prepare', 'test', 'bench', 'run', 'start', 'stop', 'help')]
    [string]$Action = 'status',
    [Parameter(Position = 1)]
    [string]$Prompt,
    [ValidateSet('ds41f','ds41f-1017','ds41f-1214','ds41f-1214-2.19','ds41f-1214-hVQ','qwen38fn-best')]
    [string]$Profile = 'ds41f',
    [string]$Model = "$HOME/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/unsloth/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf",
    [ValidateSet('cuda', 'cpu')]
    [string]$Backend = 'cuda',
    [ValidateRange(1, 2147483647)]
    [int]$MaxTokens = 64,
    [ValidatePattern('^(none|minimal|low|medium|high|xhigh|max|[1-9][0-9]?|100)$')]
    [string]$ReasoningEffort,
    [ValidateRange(1, 2147483647)]
    [int]$Context = 512,
    [ValidateRange(1, 2147483647)]
    [int]$MaxSeqs,
    [ValidateSet('auto', 'on', 'off')]
    [string]$MtpMode = 'auto',
    [string]$DraftModel,
    [ValidateRange(1, 5)]
    [int]$MtpDraft = 3,
    [ValidateRange(0, 5)]
    [int]$DSparkVerify = 0,
    [switch]$ExpertPager,
    [ValidateRange(0, 16384)]
    [int]$GpuReserveMiB = 3584,
    [ValidateRange(0, 32768)]
    [int]$RamReserveMiB = 3584,
    [ValidateRange(1, 14336)]
    [int]$ReclaimMiB,
    [ValidateRange(1, 14336)]
    [int]$ReclaimLimitMiB,
    [ValidateRange(2, 15)]
    [int]$PagerLayers = 6,
    [ValidateRange(768, 4096)]
    [int]$ParkingLimitMiB = 1280,
    [ValidateSet('1','2','3','4','auto','auto3','auto4')]
    [string]$LoopPasses = '1',
    [ValidateRange(0.0, 1.0)]
    [double]$LoopCD = 0,
    [string]$LoopDir = "$PSScriptRoot/target/qfn-loop",
    [string]$ListenHost = '127.0.0.1',
    [string]$KvDiskDir,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
# Experimental 1214 STC profile. Keep the installed GGUF profiles independent.
$stcExe = Join-Path $PSScriptRoot 'target/stc-test/ds4-stc.exe'
$stcLog = Join-Path $PSScriptRoot 'target/stc-test/server.stderr.log'
$port = 8081
function Get-EndpointUrl([string]$BindHost, [int]$Port) {
    # Wildcard binds (0.0.0.0 / ::) are not connectable client targets on Windows.
    $probe = if (!$BindHost -or $BindHost -eq '0.0.0.0') { '127.0.0.1' }
             elseif ($BindHost -in @('::', '[::]')) { '[::1]' }
             elseif ($BindHost -like '*:*' -and $BindHost -notmatch '^\[.*\]$') { "[$BindHost]" }
             else { $BindHost }
    return "http://${probe}:$Port"
}
$url = Get-EndpointUrl $ListenHost $port
$stcResident = @(Get-Process -Name ds4-stc -ErrorAction SilentlyContinue)
$nativeServer = Join-Path $PSScriptRoot 'target/n1x/ds4-server.exe'
$pagerServer = Join-Path $PSScriptRoot 'target/n1x-pager/ds4-server.exe'
$hvqId = 'DeepSeek-V4.1-Flash-1214-hVQ'

function Resolve-HvqPagerBudget([int]$Reserve, [int]$Layers, $Options) {
    # The live controller uses DXGI capacity minus the GPU reserve. Give
    # it enough pageable layers for larger reserves, keeping one layer backed.
    if (!$Options.ContainsKey('PagerLayers') -and $Reserve -gt ($Layers - 1) * 1024) {
        $Layers = [Math]::Min(15, 1 + [int][Math]::Ceiling($Reserve / 1024))
    }
    $capacity = ($Layers - 1) * 1024
    $limit = if ($Options.ContainsKey('ReclaimLimitMiB')) { $Options.ReclaimLimitMiB } else { $capacity }
    # Seed the pool before the first Windows counter sample. This is
    # included in the limit. Subsequent offload follows measured usage.
    $initial = [Math]::Min(3072, $limit)
    if ($Reserve -gt 0) { $initial = [Math]::Min($initial, $Reserve) }
    if ($Options.ContainsKey('ReclaimMiB')) { $initial = $Options.ReclaimMiB }
    if ($initial -gt $limit -or $limit -gt $capacity) {
        throw "Require ReclaimMiB <= ReclaimLimitMiB <= $capacity MiB for $Layers pager layers."
    }
    return $Layers, $initial, $limit
}

# Use the same hVQ binary for paging and fully resident weights.
if ($Action -eq 'prepare' -and !$PSBoundParameters.ContainsKey('Profile')) { $Profile = 'qwen38fn-best' }
$pagerExplicit = $PSBoundParameters.ContainsKey('ExpertPager')
$hvqProfile = $Profile -in @('ds41f','ds41f-1214-hVQ')
if (!$pagerExplicit -and $hvqProfile -and $Action -in @('start','build','status')) {
    $ExpertPager = $Action -eq 'build' -or $env:DS41_N1X_STREAM_VQ -ne '1'
}
$pagerOptions = @('GpuReserveMiB','RamReserveMiB','ReclaimMiB','ReclaimLimitMiB','PagerLayers','ParkingLimitMiB')
if ($pagerOptions | Where-Object { $PSBoundParameters.ContainsKey($_) }) {
    if (!$ExpertPager -or $Action -ne 'start') {
        throw 'Memory controls require a flat hVQ start with ExpertPager enabled.'
    }
}
if ($ExpertPager) {
    if (!$hvqProfile -or $Action -notin @('start','build','status')) {
        throw 'Use -ExpertPager with start, build or status -Profile ds41f.'
    }
    $PagerLayers, $ReclaimMiB, $ReclaimLimitMiB = Resolve-HvqPagerBudget $GpuReserveMiB $PagerLayers $PSBoundParameters
    if ($Action -eq 'start' -and $env:DS41_N1X_STREAM_VQ -eq '1') {
        throw 'ExpertPager requires flat hVQ weights. Unset DS41_N1X_STREAM_VQ first.'
    }
}
if ($PSBoundParameters.ContainsKey('ListenHost')) {
    if ($Action -ne 'start' -or !($hvqProfile -or $Profile -eq 'qwen38fn-best')) {
        throw 'Use -ListenHost with start -Profile ds41f or qwen38fn-best.'
    }
    if ([string]::IsNullOrWhiteSpace($ListenHost) -or $ListenHost -match '\s') {
        throw 'ListenHost must be a non-empty hostname or IP address without whitespace.'
    }
    if ($ListenHost -match '^\[(.+)\]$') { $ListenHost = $Matches[1] }
    $url = Get-EndpointUrl $ListenHost $port
}
if ($PSBoundParameters.ContainsKey('KvDiskDir')) {
    if (!$hvqProfile -or $Action -ne 'start') {
        throw 'Use -KvDiskDir with start -Profile ds41f-1214-hVQ.'
    }
    if ([string]::IsNullOrWhiteSpace($KvDiskDir)) {
        throw 'KvDiskDir must be a non-empty directory path.'
    }
    if (Test-Path -LiteralPath $KvDiskDir -PathType Leaf) {
        throw "KvDiskDir points to a file, not a directory: $KvDiskDir"
    }
    if ($LoopPasses -ne '1' -or $PSBoundParameters.ContainsKey('LoopDir')) {
        throw 'Disk KV cannot be combined with layer replay (-LoopPasses or -LoopDir).'
    }
    $KvDiskDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($KvDiskDir).TrimEnd('\', '/')
    if ($KvDiskDir -match '^[A-Za-z]:$') {
        throw 'Point -KvDiskDir at a subdirectory, not a drive root.'
    }
}
$ggufServer = Join-Path $PSScriptRoot 'target/n1x/ds4-gguf-server.exe'

function Get-ProfileModel {
    try {
        (Invoke-RestMethod "$url/v1/models" -TimeoutSec 2).data | Where-Object { $_.id -eq $modelId }
    } catch { return $null }
}

function Get-HvqLaunchSettings {
    # Allow alignment only through the bounded Windows staging pool.
    $settings = @{
        DS4_CUDA_NO_VQ_ALIGN = $(if ($env:DS41_N1X_STREAM_VQ -ne '1') { '1' })
        # Alignment enables another arithmetic path. Request FP8 explicitly.
        DS4_DS41_VQ_FP8 = $(if ($env:DS4_DS41_VQ_FP8 -eq '1') { '1' } else { '0' })
        DS4_WEIGHT_RESIDENCY = 'eager'
        # Unset on stock launches, including when inherited from this shell.
        DS41_N1X_LOOP_CD = $(if (!$trainedLoop -and $LoopPasses -eq '2') {
            $LoopCD.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
        })
        # Two unbuffered reads share the existing four upload buffers.
        DS4_N1X_DIRECT_WEIGHTS = $(if ($env:DS4_N1X_DIRECT_WEIGHTS -eq '1') { '1' }
                                  elseif ($env:DS4_N1X_DIRECT_WEIGHTS -ne '0') { '2' })
        DS41_N1X_ENGRAM = $(if ($env:DS41_N1X_ENGRAM -ne '0') { '1' })
        Path = "$env:CUDA_PATH/bin/arm64;$env:Path"
    }
    # Inherit explicit values, including '0' and single-width MMA modes.
    # Only missing or empty settings need a launcher default.
    $defaults = @{
        DS41_N1X_ASYNC = '1'
        DS41_N1X_READERS = '4'  # Per Engram shard
        DS41_N1X_PREFETCH = '1'
        DS41_N1X_GRAPH_REUSE = '1'
        DS41_N1X_GRAPH_IDLE_SEC = '60'
        DS41_N1X_CHAT_CACHE = '1'
        DS41_N1X_CHUNK = 'auto'    # Reduce prefill scratch when available RAM is low.
        DS41_N1X_CHAT_SLOTS = '4'  # One active conversation and up to three parked histories.
        DS41_N1X_PREFIX = 'tail'  # Save an existing prefill boundary before the last short user turn.
        DS41_N1X_ADAPTIVE = '1'  # Choose two, three or five proposals for sampled text.
        DS41_N1X_VERIFY_TRIAL = 'recover'  # Correct a stale capture sample after repeated single-token steps.
        DS41_N1X_COPY_RETRY = '1'  # Verify matching parts of the previous reply on greedy retries.
        DS41_N1X_SUFFIX = '1'
        DS41_N1X_VQ_STAGE = '1'
        DS41_N1X_VQ_GROUPS = '1'
        DS41_N1X_Q4K_PIPE = '1'
        DS41_N1X_FP8_PAIR = '1'  # Decode existing E4M3 weights in pairs, independent of expert prefill.
        DS41_N1X_FLAT_MMA = '1'
        DS41_N1X_PACK_MMA = '1'
        DS41_N1X_PACK_Q = '1'
    }
    foreach ($key in $defaults.Keys) {
        if (![Environment]::GetEnvironmentVariable($key)) { $settings[$key] = $defaults[$key] }
    }
    if ($ExpertPager) {
        # Pin the live configuration so inherited diagnostic overrides cannot
        # change the layout or turn a disabled budget back on.
        $settings.DS41_N1X_RECLAIM_MIB = "$ReclaimMiB"
        $settings.DS41_N1X_RECLAIM_LIMIT_MIB = "$ReclaimLimitMiB"
        $settings.DS41_N1X_GPU_RESERVE_MIB = "$GpuReserveMiB"
        $settings.DS41_N1X_RAM_RESERVE_MIB = "$RamReserveMiB"
        $settings.DS41_N1X_RESERVE_MIB = '0'
        $settings.DS41_N1X_PARKING_MIB = "$ParkingLimitMiB"
        $settings.DS41_N1X_PAGER_LAYERS = "$PagerLayers"
        $settings.DS41_N1X_VMM_LAYERS = "$PagerLayers"
        $settings.DS41_N1X_SPLIT_LAYERS = "$PagerLayers"
        $settings.DS41_N1X_PAGER_OVERLAP = '1'
    } else {
        # The engine checks for the presence of this variable. Zero
        # still enables graph splits, so remove it for resident mode.
        $settings.DS41_N1X_RECLAIM_MIB = $null
    }
    return $settings
}

function Assert-PortFree {
    $network = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
    if ($network.GetActiveTcpListeners().Port -contains $port) {
        $ownerIds = @()
        try {
            $ownerIds = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction Stop |
                Select-Object -ExpandProperty OwningProcess -Unique)
        } catch { } # The listener can exit while we query it.
        foreach ($ownerId in $ownerIds) {
            $listener = Get-Process -Id $ownerId -ErrorAction SilentlyContinue
            if (!$listener) { continue }
            $detail = "Port $port is in use by $($listener.ProcessName) (PID $ownerId)."
            if ($listener.ProcessName -in @('ds4-server','ds4-gguf-server','ds4-stc')) {
                throw "$detail Cannot verify this checkout and profile. Check the original shell. If started as administrator, run .\ds4-n1x.ps1 stop as administrator in that checkout."
            }
            throw "$detail No process was stopped."
        }
        throw "Port $port is in use."
    }
}

function Get-N1xOwners {
    # Match the executable and its serving mode even while the model is loading.
    $filter = "Name = 'ds4-stc.exe' OR Name = 'ds4-server.exe' OR Name = 'ds4-gguf-server.exe'"
    foreach ($item in Get-CimInstance Win32_Process -Filter $filter) {
        $cmd = $item.CommandLine
        if (!$cmd) { continue }
        if ($item.ExecutablePath -eq $stcExe) {
            if ($cmd -notmatch '^(?:"[^"]+"|\S+)\s+(?<fixed>--stc2\s+)?(?:--reasoning-effort\s+\S+\s+)?serve\s+') { continue }
            $name = if ($Matches.fixed) { 'ds41f-1214-2.19' } else { 'ds41f-1214' }
        } elseif ($item.ExecutablePath -in @($nativeServer, $pagerServer)) {
            if ($item.ExecutablePath -eq $nativeServer -and $cmd -match '(?:^|\s)--profile\s+"?qwen38fn-best"?(?:\s|$)') {
                $name = 'qwen38fn-best'
            } elseif ($cmd -match ('(?:^|\s)--model-id\s+"?{0}"?(?:\s|$)' -f [regex]::Escape($hvqId))) {
                $name = 'ds41f-1214-hVQ'
            } else { continue }
        } elseif ($item.ExecutablePath -eq $ggufServer) {
            # A native wrapper can own a GGUF child. Only count the parent.
            if ($cmd -match '(?:^|\s)--native-(?:profile|one-shot)(?:\s|$)') { continue }
            $name = 'ds41f-1017'
        } else { continue }
        $boundHost = if ($cmd -match '(?:^|\s)--host\s+(?:"([^"]+)"|(\S+))') {
            if ($Matches[1]) { $Matches[1] } else { $Matches[2] }
        } else { '127.0.0.1' }
        $diskDir = if ($cmd -match '(?:^|\s)--kv-disk-dir\s+(?:"([^"]+)"|(\S+))') {
            if ($Matches[1]) { $Matches[1] } else { $Matches[2] }
        } else { $null }
        [pscustomobject]@{
            Profile=$name; ProcessId=$item.ProcessId; ExecutablePath=$item.ExecutablePath
            ListenHost=$boundHost; KvDiskDir=$diskDir
        }
    }
}

if ($Action -eq 'doctor') {
    # Reuse status for profile detection and model paths without starting a server.
    $options = @{}
    foreach ($key in 'Profile','Model') {
        if ($PSBoundParameters.ContainsKey($key)) { $options[$key] = $PSBoundParameters[$key] }
    }
    if (!$options.Profile -and !(Get-N1xOwners)) { $options.Profile = 'ds41f-1214-hVQ' }
    $state = & $PSCommandPath status @options
    "N1X diagnostics for $($state.Profile) ($($state.ModelId))"
    if ($state.Built -and $state.ServerBuilt -ne $false) { '[OK] Server installed' }
    else { "[FIX] Missing binaries. Run .\ds4-n1x.ps1 build -Profile $($state.Profile)" }
    if (Test-Path -LiteralPath $state.Target -PathType Leaf) { '[OK] Model file found' }
    else { "[FIX] Check the model path or pass -Model. Expected $($state.Target)" }
    if ($state.ModelId -eq $hvqId) {
        $folder = Split-Path -LiteralPath $state.Target
        foreach ($name in 'DeepSeek-V4.1-Flash.vision.gguf','deepseek-engram/model-00047-of-00048.safetensors','deepseek-engram/model-00048-of-00048.safetensors') {
            if (!(Test-Path -LiteralPath (Join-Path $folder $name) -PathType Leaf)) {
                "[FIX] Missing hVQ file. Restore $name under $folder"
            }
        }
    }
    if ($state.Ready) { "[OK] Server PID $($state.ServerPid) ready at $($state.Endpoint)" }
    else {
        $ids = try { (Invoke-RestMethod "$($state.Endpoint)/models" -TimeoutSec 2).data.id } catch { $null }
        if ($ids) { "[FIX] Port 8081 already serves $($ids -join ', '). Check the running profile before starting another." }
        elseif ($state.ServerPid) { '[WAIT] Server is starting or unresponsive. Check the log below.' }
        else { "[INFO] Server stopped. Run .\ds4-n1x.ps1 start -Profile $($state.Profile)" }
    }
    try {
        $mb = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
        "[INFO] $mb MiB available RAM"
        if ($state.ModelId -ne $hvqId -and $mb -lt 4096) { '[WARN] Low memory. Close unused apps before sending long prompts.' }
    } catch { '[WARN] Cannot query available RAM. Check Task Manager > Performance > Memory.' }
    try {
        $config = Get-Content "$PSScriptRoot/opencode.jsonc" -Raw | ConvertFrom-Json -AsHashtable
        $entry = $config.providers['ds4-hvq-n1x'].models[$state.ModelId]
        if (!$entry.limit.context) { throw 'Missing model' }
        "[OK] Project OpenCode model ds4-hvq-n1x/$($state.ModelId), context $($entry.limit.context)"
        if ($state.ModelId -ne $hvqId -and $entry.limit.context -gt 262144) { '[WARN] Large context. Reduce limit.context in opencode.jsonc if memory runs low.' }
    } catch { '[WARN] Check opencode.jsonc for this model under ds4-hvq-n1x.' }
    if ($state.ModelId -eq $hvqId) {
        '[TIP] For less prefill scratch, set $env:DS41_N1X_CHUNK="512" before starting hVQ. This can slow prompt processing.'
        '[TIP] Image special token error? Update the server and retry. On older builds rewind before the file read.'
    }
    "Server log: $($state.ServerLog)"
    return
}

$owners = @()
if ($Action -notin @('help','prepare')) { $owners = @(Get-N1xOwners) }
if ($Action -in @('status','stop') -and !$PSBoundParameters.ContainsKey('Profile')) {
    if ($owners.Count -gt 1) { throw 'Multiple N1X servers found. Specify -Profile.' }
    if ($owners.Count -eq 1) { $Profile = $owners[0].Profile }
    elseif ($Action -eq 'stop') {
        Assert-PortFree
        'No resident N1X server is running in this checkout.'
        return
    }
}
if ($Action -eq 'status' -and !$owners.Count) {
    try { Assert-PortFree } catch { Write-Warning $_.Exception.Message }
}
if ($Profile -eq 'ds41f') { $Profile = 'ds41f-1214-hVQ' }
$activeOwner = $owners | Where-Object { $_.Profile -eq $Profile } | Select-Object -First 1
if ($activeOwner -and !$PSBoundParameters.ContainsKey('ListenHost')) {
    $ListenHost = $activeOwner.ListenHost
    $url = Get-EndpointUrl $ListenHost $port
}
$fixedStc = $Profile -eq 'ds41f-1214-2.19'
$loopOptions = @('LoopPasses', 'LoopDir', 'LoopCD') | Where-Object { $PSBoundParameters.ContainsKey($_) }
$isStc = $fixedStc -or $Profile -eq 'ds41f-1214'
$hvq = $Profile -eq 'ds41f-1214-hVQ'
if ($PSBoundParameters.ContainsKey('DSparkVerify')) {
    if (!$hvq -or $Action -ne 'start') { throw 'Use -DSparkVerify with start -Profile ds41f-1214-hVQ.' }
    if ($DSparkVerify -gt 0 -and $MtpMode -eq 'off') { throw 'Fixed verification requires enabled MTP.' }
}
$canSetEffort = ($isStc -and $Action -in @('start','run')) -or ($hvq -and $Action -eq 'run')
if ($ReasoningEffort -and !$canSetEffort) {
    if ($hvq -and $Action -eq 'start') {
        throw "Start hVQ without -ReasoningEffort. Use run -Profile ds41f -ReasoningEffort $ReasoningEffort with your prompt."
    }
    throw 'Use -ReasoningEffort with STC start/run or hVQ run.'
}
if (!$isStc -and !$hvq -and $Action -eq 'bench') { throw 'Select a 1214 profile for the 8K benchmark.' }
if (!$isStc -and $stcResident -and $Action -in @('start','test','run')) {
    throw 'Stop the 1214 process before loading a different model.'
}
if ($isStc -and $Action -ne 'help') {
    if (!$PSBoundParameters.ContainsKey('Model')) {
        $Model = Join-Path $HOME 'models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant'
    }
    if (!$PSBoundParameters.ContainsKey('Context')) { $Context = 262144 }
    $replyLimit = if ($PSBoundParameters.ContainsKey('MaxTokens')) { $MaxTokens } else { 'auto' }
    if ($Backend -ne 'cuda' -or $Context -gt 262144 -or $MaxSeqs -gt 1 -or $DraftModel -or
        $loopOptions) {
        throw '1214 STC supports CUDA, one sequence, up to 262144 positions and the embedded DSpark drafter.'
    }
    $modelId = if ($fixedStc) { 'DeepSeek-V4.1-Flash-1214-STC2-2.19' } else { 'DeepSeek-V4.1-Flash-1214-STC-1.5' }
    $formatArgs = @()
    if ($fixedStc) { $formatArgs += '--stc2' }
    if ($ReasoningEffort) { $formatArgs += @('--reasoning-effort', $ReasoningEffort.ToLowerInvariant()) }
    $ownerProfile = if ($fixedStc) { 'ds41f-1214-2.19' } else { 'ds41f-1214' }
    $owner = @($owners | Where-Object Profile -eq $ownerProfile)
    switch ($Action) {
        'status' {
            $active = if ($owner.Count) { Get-ProfileModel }
            [pscustomobject]@{
                Profile=$Profile
                ModelId=$modelId
                Target=$Model
                Executable=$stcExe
                Built=(Test-Path -LiteralPath $stcExe)
                ServerPid=$owner.ProcessId -join ', '
                Endpoint="$url/v1"
                Ready=($null -ne $active)
                ReasoningEffort=$active.default_reasoning_effort
                ServerLog=$stcLog
            }
            return
        }
        'stop' {
            if (!$owner.Count) { "No resident $Profile server is running."; return }
            foreach ($item in $owner) {
                $proc = Get-Process -Id $item.ProcessId
                if ($proc.Path -ne $stcExe) { throw 'The server process changed. Check status.' }
                Stop-Process -InputObject $proc
                $proc.WaitForExit()
                "Stopped $ownerProfile (PID $($item.ProcessId))."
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
        if (@('Model','Context','MtpMode','MtpDraft','MaxTokens','ReasoningEffort') | Where-Object { $PSBoundParameters.ContainsKey($_) }) {
            throw "Run .\ds4-n1x.ps1 stop -Profile $Profile before changing launch options."
        }
        if (Get-ProfileModel) { "Ready: $url/v1/models"; return }
        throw "Already starting. See $stcLog"
    }
    if ($stcResident -or (Get-Process -Name ds4,ds4-server,ds4-gguf-server -ErrorAction SilentlyContinue)) {
        throw 'Stop the current model process before loading 1214.'
    }
    if (!(Test-Path -LiteralPath $stcExe)) { throw "Run .\ds4-n1x.ps1 build -Profile $Profile first." }
    $Model = (Resolve-Path -LiteralPath $Model).Path
    $depth = if ($MtpMode -eq 'off') { 0 } else { $MtpDraft }
    $previousPath = $env:Path
    try {
        $env:Path = "$env:CUDA_PATH/bin/arm64;$previousPath"
        if ($Action -eq 'start') {
            Assert-PortFree
            $serveArgs = $formatArgs + @('serve',('"{0}"' -f $Model),$depth,$Context,$replyLimit)
            $proc = Start-Process -FilePath $stcExe -ArgumentList $serveArgs -WindowStyle Hidden -PassThru -RedirectStandardError $stcLog
            Write-Host "Starting $modelId (PID $($proc.Id), draft depth $depth). Log: $stcLog"
            for ($attempt=0; $attempt -lt 180; $attempt++) {
                if ($proc.HasExited) { throw "STC server exited. See $stcLog" }
                if (Get-ProfileModel) { "Ready: $url/v1/models"; return }
                Start-Sleep -Seconds 1
            }
            throw "Server still loading. See $stcLog"
        }
        if ($Action -eq 'run' -and !$Prompt) { throw 'Supply a prompt with -Prompt.' }
        & $stcExe @formatArgs $Action $Model $depth $Context $replyLimit $Prompt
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
    ($Profile -ne 'ds41f-1017' -or $Action -ne 'start')) { throw 'Choose external DSpark settings with start -Profile ds41f-1017.' }
$exe = Join-Path $PSScriptRoot 'target/n1x/ds4.exe'
$server = $ggufServer
$log = Join-Path $PSScriptRoot 'target/n1x/http.stderr.log'
$qwen = $Profile -eq 'qwen38fn-best'
# The GGUF executable uses its original internal name for 1017.
$ggufProfile = if ($qwen) { $Profile } else { 'ds41f' }
if ($loopOptions -and ($Action -ne 'start' -or !($qwen -or $hvq))) {
    throw 'Use loop settings with start -Profile ds41f or qwen38fn-best.'
}
$trainedLoop = $hvq -and $PSBoundParameters.ContainsKey('LoopDir')
if ($trainedLoop) {
    if (!$PSBoundParameters.ContainsKey('LoopPasses')) { $LoopPasses = '3' }
    if (!$PSBoundParameters.ContainsKey('LoopCD')) { $LoopCD = 0.15 }
    if ($LoopPasses -notin @('2','3')) { throw '1214 LoopLoRA supports -LoopPasses 2 or 3.' }
    if (!$LoopDir -or !(Test-Path -LiteralPath $LoopDir -PathType Container)) {
        throw 'Point -LoopDir at the extracted v41-1214-step000060 directory.'
    }
    $LoopDir = (Get-Item -LiteralPath $LoopDir).FullName
    foreach ($file in 'loop.json','entry.safetensors','core/adapter.safetensors','coda/adapter.safetensors') {
        if (!(Test-Path -LiteralPath (Join-Path $LoopDir $file) -PathType Leaf)) {
            throw "Missing 1214 LoopLoRA file $file in $LoopDir"
        }
    }
} elseif ($hvq -and $LoopPasses -notin @('1','2')) {
    throw 'Without an adapter 1214 hVQ supports -LoopPasses 1 or 2. Use -LoopDir for trained replay.'
}
if ([double]::IsNaN($LoopCD)) { throw 'LoopCD requires a finite number between zero and one.' }
if ($LoopPasses -eq '1' -and $LoopCD -ne 0) { throw 'LoopCD needs at least two passes.' }
$LoopPasses = $LoopPasses.ToLowerInvariant()
if ($LoopPasses -like 'auto*' -and $MaxSeqs -gt 1) { throw 'Automatic depth needs one slot.' }
$modelId = 'DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS'
if ($hvq) {
    if ($Backend -ne 'cuda' -or $MaxSeqs -gt 1 -or $PSBoundParameters.ContainsKey('Context')) {
        throw '1214 hVQ uses CUDA, one sequence and the checkpoint context. Omit -Context.'
    }
    # Retain discovery of an older resident server during upgrades.
    $hvqOwner = $owners | Where-Object { $_.Profile -eq $Profile } | Select-Object -First 1
    $server = if ($hvqOwner) { $hvqOwner.ExecutablePath } else { $pagerServer }
    $usingPager = [bool]$ExpertPager
    $log = Join-Path (Split-Path -Parent $server) 'ds41f-1214-hVQ.stderr.log'
    $modelId = $hvqId
    if (!$PSBoundParameters.ContainsKey('Model')) {
        $Model = Join-Path $HOME 'models/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF'
    }
    if (Test-Path -LiteralPath $Model -PathType Container) {
        $Model = Join-Path $Model 'DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf'
    }
} elseif ($qwen) {
    $server = $nativeServer
    $log = Join-Path $PSScriptRoot 'target/n1x/qwen38fn-best.stderr.log'
    $modelId = 'qwen/qwen38fn-best'
    if (!$PSBoundParameters.ContainsKey('Model')) {
        $Model = Join-Path $HOME 'models/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid'
        $nativeTarget = Join-Path $HOME 'models/qwen38fn-best-native/target.gguf'
        if (Test-Path -LiteralPath $nativeTarget -PathType Leaf) { $Model = $nativeTarget }
    }
}
function Get-ResidentServer([switch]$OtherProfile) {
    foreach ($candidate in $owners) {
        # Qwen and hVQ run the same executable. Match the selected model before stopping either.
        $sameProfile = $candidate.Profile -eq $Profile
        if ($sameProfile -eq $OtherProfile.IsPresent) { continue }
        $proc = Get-Process -Id $candidate.ProcessId -ErrorAction SilentlyContinue
        if ($proc -and $proc.Path -eq $candidate.ExecutablePath) { $proc }
    }
}
function Test-ProfileReady {
    try {
        if (!$hvq -and (Invoke-RestMethod "$url/health" -TimeoutSec 2).status -ne 'ok') { return $false }
        return [bool](Get-ProfileModel)
    } catch { return $false }
}
if (!$qwen -and !$hvq -and $PSBoundParameters.ContainsKey('Profile') -and $PSBoundParameters.ContainsKey('Model') -and
    $Action -in @('start', 'run', 'test', 'status')) {
    & $exe --profile $ggufProfile -m $Model --identify | Out-Host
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
.\ds4-n1x.ps1 start -Profile ds41f-1214-2.19  Experimental fixed STC2 text server with embedded DSpark
.\ds4-n1x.ps1 bench -Profile ds41f-1214-2.19  8K retrieval, reuse and 128-token decode (also accepts ds41f-1214)
.\ds4-n1x.ps1 build -Profile ds41f    Build the native hosts and the default hVQ pager
.\ds4-n1x.ps1 build -Profile ds41f -ExpertPager   Rebuild only the pager after a normal build
.\ds4-n1x.ps1 start -Profile ds41f -ExpertPager:$false   Keep weights fully resident
.\ds4-n1x.ps1 start -Profile ds41f        Alias for ds41f-1214-hVQ
.\ds4-n1x.ps1 start -Profile ds41f-1214-hVQ   Native Baekpica 1214 GGUF with its own Engram and vision files
.\ds4-n1x.ps1 test -Profile ds41f-1214-hVQ    Check the resident hVQ server
.\ds4-n1x.ps1 bench -Profile ds41f-1214-hVQ   Measure retrieval, resend and 128-token decode over HTTP
.\ds4-n1x.ps1 start -Profile ds41f-1017   Original GGUF server for tools and multiple slots
.\ds4-n1x.ps1 doctor                       Check setup, memory and OpenCode without loading a model
.\ds4-n1x.ps1 status                       Detect the running server or check a specific -Profile
.\ds4-n1x.ps1 start                        Serve DeepSeek 1214 hVQ on localhost:8081
.\ds4-n1x.ps1 start -ListenHost 0.0.0.0 -KvDiskDir C:\models\ds4-cache   Bind all interfaces with disk KV cache
.\ds4-n1x.ps1 start -Profile qwen38fn-best -LoopPasses auto   Stock direct answers, two passes for thinking (one slot)
.\ds4-n1x.ps1 start -Profile qwen38fn-best -LoopPasses 3   Fixed three passes with the T3 adapter
.\ds4-n1x.ps1 stop                         Stop the active server in this checkout or specify -Profile
.\ds4-n1x.ps1 prepare -Profile qwen38fn-best   Convert the W4 target, PLE and DFlash2 for native serving
.\ds4-n1x.ps1 build                        Build the native hosts and run model-free smoke checks
.\native\windows\build.ps1 -GgufServerOnly   Build the standalone DeepSeek server for start -Profile ds41f-1017
.\ds4-n1x.ps1 test                         Test the resident HTTP server, or the CLI when stopped
.\ds4-n1x.ps1 run "What is two plus two?"  Generate one answer and exit

Start defaults to ds41f (1214 hVQ). The older Qwen profile requires a separate source build.
.\ds4-n1x.ps1 start -Profile ds41f -LoopPasses 2 -LoopCD 0.15
hVQ without an adapter repeats layers 15-18 once with -LoopPasses 2. LoopCD defaults to zero.
.\ds4-n1x.ps1 start -Profile ds41f -LoopDir "$HOME\models\unpopulist\DS4.1-Flash-1214-LoopLoRA\v41-1214-step000060"
With -LoopDir, hVQ repeats layers 24-35 instead. Defaults are -LoopPasses 3 -LoopCD 0.15.
Omit both options for normal single-pass inference. No adapter is needed.
Qwen start accepts -LoopPasses 1 (default), 2, 3, 4, auto, auto3 or auto4. LoopCD defaults to zero.
Prepare the matching loop-tN.gguf in -LoopDir first. Use -MtpMode off for a draft-free comparison.
ExpertPager is the default for flat hVQ. -GpuReserveMiB and -RamReserveMiB default to 3584 each. Zero disables that check.
Use -GpuReserveMiB 4096 to target 4 GiB free across dedicated and shared GPU memory.
The pager starts with up to 3072 MiB offloaded, then adapts to measured usage.
-ParkingLimitMiB defaults to 1280 for four chats and does not set the offload limit.
Advanced overrides: -PagerLayers, -ReclaimMiB (initial), -ReclaimLimitMiB (total including initial).
The reserve is a soft target. Use -ExpertPager:$false to keep weights resident. Aligned prefill uses resident weights.
1214 hVQ uses the checkpoint context and one sequence. OpenCode defaults to 524288 tokens. Select -MtpMode at startup.
Expert prefill defaults to flat BF16. Restart after changing either variable below.
Set DS41_N1X_STREAM_VQ=1 and DS4_DS41_VQ_FP8=1 for FP8 on eligible aligned layers.
With DS41_N1X_STREAM_VQ=1, set DS4_DS41_VQ_FP8=0 for aligned BF16. Set both to 0 for flat BF16.
1214 hVQ enables Engram prefetch, guarded CUDA graph reuse, adaptive scratch and VQ input staging.
Set DS4_N1X_DIRECT_WEIGHTS=1 for single reads or 0 for buffered reads. The default queues two disk reads.
Set DS41_N1X_PREFETCH=0, DS41_N1X_GRAPH_REUSE=0, DS41_N1X_SUFFIX=0 or DS41_N1X_VQ_STAGE=0 to disable each.
Set DS41_N1X_VQ_GROUPS=0 to disable parallel expert grouping and down projection staging.
Set DS41_N1X_Q4K_PIPE=0 or DS41_N1X_FP8_PAIR=0 to disable fixed pipeline tiles or paired E4M3 decoding.
These decode settings require a rebuilt server and leave BF16 expert prefill unchanged.
Set DS41_N1X_VERIFY_TRIAL=0 to disable recovery after repeated single-token steps in greedy text generation.
Set DS41_N1X_FLAT_MMA=0 to disable register-direct BF16 prefill on flat 1214 hVQ weights.
Set DS41_N1X_PACK_MMA=0 to keep separate BF16 input, gate and output buffers.
Set DS41_N1X_PACK_Q=0 to keep post-attention buffers separate from the query.
Set DS41_N1X_PACK_O=1 to save 77.25 MiB at 2,048 rows. Retrieval can be slower.
Set DS41_N1X_ATTN_REUSE=1 for rapid large appends. Retains 512 MiB for five idle seconds and can slow short prompts.
Idle verification workspace is released after 60 seconds. DS41_N1X_GRAPH_IDLE_SEC=0 disables the timer.
Use -DSparkVerify 1 through 5 to pin hVQ verification width for comparisons. Zero selects automatic.
Use -ListenHost <addr> with start -Profile ds41f or qwen38fn-best to bind a non-loopback address (default 127.0.0.1).
Use -KvDiskDir <dir> with start -Profile ds41f to persist V4.1 KV checkpoints on disk (incompatible with -LoopPasses/-LoopDir).
The 1214 STC profiles use CUDA, a single text sequence and embedded DSpark.
Start and run default to high reasoning (75). Use -ReasoningEffort none, low, high, max or 1-100.
An API reasoning_effort overrides the server default for one request.
They default to 262144 total tokens. Replies can use all remaining context unless you set -MaxTokens.
GGUF start, run and test accept -Backend cuda|cpu and -Model <first-shard.gguf>.
Start accepts -MaxSeqs and -Context. Qwen shares context across slots.

The following GGUF settings apply to ds41f-1017, which defaults to three slots of 250,000 tokens each.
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
        $executable = if ($hvq) { $server } else { $exe }
        $resident = Get-ResidentServer
        $ready = $false
        if ($resident) {
            $ready = Test-ProfileReady
        }
        $gpuBudget = @{}
        $passes = $guidance = $loopLayers = $adapter = $null
        if ($resident -and $hvq) {
            # Both modes share the same executable. Read its actual startup
            # configuration, independent of the current shell's settings.
            $startup = @(Get-Content -LiteralPath $log -TotalCount 256 -ErrorAction SilentlyContinue)
            $passes = 1
            $loopLine = $startup -match '\[v41-loop\]' | Select-Object -First 1
            if ($loopLine -match 'passes=(\d+) LoopCD=([0-9.eE+-]+)') {
                $passes = [int]$Matches[1]
                $guidance = [double]::Parse($Matches[2], [Globalization.CultureInfo]::InvariantCulture)
            }
            if ($loopLine -match 'layers=(\d+-\d+)') { $loopLayers = $Matches[1] }
            if ($loopLine -match 'adapter=(\S+)') { $adapter = $Matches[1] }
            $usingPager = [bool]($startup -match '^\[pager\] paged=[1-9]')
            $line = $startup -match '^\[pager\] capacity_mib=' | Select-Object -First 1
            if ($line -match 'capacity_mib=(\d+) reserve_mib=(\d+) ceiling_mib=(\d+)') {
                $gpuBudget = @{ Capacity = [int]$Matches[1]; Reserve = [int]$Matches[2]; Ceiling = [int]$Matches[3] }
            }
        }
        [pscustomobject]@{
            Profile = $Profile
            ModelId = $modelId
            ServerPid = @($resident | Select-Object -ExpandProperty Id) -join ', '
            ListenHost = $ListenHost
            Endpoint = "$url/v1"
            Ready = $ready
            KvDiskDir = if ($activeOwner) { $activeOwner.KvDiskDir } else { $null }
            ServerLog = $log
            Executable = $executable
            Built = Test-Path -LiteralPath $executable -PathType Leaf
            ExpertPager = $hvq -and $usingPager
            LoopAdapter = $adapter
            LoopLayers = $loopLayers
            LoopPasses = $passes
            LoopCD = $guidance
            GpuCapacityMiB = $gpuBudget.Capacity
            GpuReserveMiB = $gpuBudget.Reserve
            GpuCeilingMiB = $gpuBudget.Ceiling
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
        } else {
            if (!$owners.Count) { Assert-PortFree }
            "Resident $Profile server is stopped."
        }
        return
    }
    'start' {
        $resident = Get-ResidentServer
        if ($resident) {
            $launchOptions = @('Model','Context','Backend','MaxSeqs','MtpMode','DraftModel','MtpDraft',
                               'DSparkVerify','ExpertPager','LoopPasses','LoopCD','LoopDir','ListenHost','KvDiskDir') + $pagerOptions
            if ($launchOptions | Where-Object { $PSBoundParameters.ContainsKey($_) }) {
                throw "Stop the running $Profile server before applying launch options."
            }
            if (Test-ProfileReady) {
                Write-Host "$Profile is already ready (PID $($resident.Id))."
                if ($ListenHost -ne '127.0.0.1') { Write-Host "Listening on ${ListenHost}:$port" }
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
            if (!(Test-Path -LiteralPath $server -PathType Leaf)) {
                if ($hvq) { throw 'Missing hVQ server. Extract the full Windows ZIP or run .\ds4-n1x.ps1 build -Profile ds41f from source.' }
                throw "This profile needs a separate source build. Run .\ds4-n1x.ps1 build -Profile $Profile."
            }
            $shard = (Get-Item -LiteralPath $Model -ErrorAction Stop).FullName
            Assert-PortFree
            if (!$PSBoundParameters.ContainsKey('Context')) { $Context = 250000 }
            $launch = @{
                FilePath = $server
                ArgumentList = @(('"{0}"' -f $shard), $Backend, $Context, $port)
                WindowStyle = 'Hidden'
                RedirectStandardError = $log
                RedirectStandardOutput = "$log.stdout"
                PassThru = $true
            }
            if ($hvq) {
                # 1017 uses identical sidecar names. Resolve both beside this checkpoint.
                $root = Split-Path -LiteralPath $shard
                $vision = Join-Path $root 'DeepSeek-V4.1-Flash.vision.gguf'
                $engram = Join-Path $root 'deepseek-engram'
                foreach ($file in @($vision, "$engram/model-00047-of-00048.safetensors", "$engram/model-00048-of-00048.safetensors")) {
                    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing 1214 sidecar: $file" }
                }
                $launch.ArgumentList = @('--cuda', '-m', ('"{0}"' -f $shard), '--model-id', $modelId,
                    '--engram-dir', ('"{0}"' -f $engram), '--vision-gguf', ('"{0}"' -f $vision),
                    '--host', $ListenHost, '--port', $port, '--mtp-mode', $MtpMode.ToLowerInvariant(), '--mem-budget-mb', 110000, '--mem-floor-gb', 2)
                if ($KvDiskDir) { $launch.ArgumentList += @('--kv-disk-dir', ('"{0}"' -f $KvDiskDir)) }
                # The embedded drafter always proposes five. Only verification width varies.
                if ($DSparkVerify -gt 0) { $launch.ArgumentList += @('--dspark-verify', $DSparkVerify) }
                if ($trainedLoop) {
                    $launch.ArgumentList += @('--ds41-loop-adapter', ('"{0}"' -f $LoopDir), $LoopPasses,
                        $LoopCD.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
                }
                $settings = Get-HvqLaunchSettings
                if ($ExpertPager) {
                    Write-Host "hVQ ExpertPager ($PagerLayers layers). GPU reserve $GpuReserveMiB MiB, RAM reserve $RamReserveMiB MiB."
                    Write-Host "Initial offload $ReclaimMiB MiB of $ReclaimLimitMiB MiB total. Chat parking up to $ParkingLimitMiB MiB."
                }
                if ($KvDiskDir) { Write-Host "KV disk cache: $KvDiskDir" }
            } elseif ($qwen) {
                $launch.ArgumentList = @('--profile', $Profile, '-m', ('"{0}"' -f $shard), '--backend', $Backend, '--host', $ListenHost, '--port', $port)
                if ($PSBoundParameters.ContainsKey('MtpMode')) { $launch.ArgumentList += @('--mtp-mode', $MtpMode.ToLowerInvariant()) }
                if ($LoopPasses -like 'auto*') { $launch.ArgumentList += @('--max-seqs', 1) }
                if ($PSBoundParameters.ContainsKey('Context')) { $launch.ArgumentList += @('--ctx', $Context) }
                if ($PSBoundParameters.ContainsKey('MaxSeqs') -and $LoopPasses -notlike 'auto*') { $launch.ArgumentList += @('--max-seqs', $MaxSeqs) }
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
                if ($PSBoundParameters.ContainsKey('MaxSeqs')) { $launch.ArgumentList += $MaxSeqs }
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
            if (Test-ProfileReady) {
                if ($hvq -and $LoopPasses -ne '1') {
                    $marker = Get-Content -LiteralPath $log -TotalCount 256 | Where-Object { $_ -match '\[v41-loop\]' }
                    if (!$marker -or !($marker -match "passes=$LoopPasses ") -or
                        ($trainedLoop -and !($marker -match 'adapter=step000060'))) {
                        throw 'The server did not confirm layer replay. Stop it and rebuild the hVQ server.'
                    }
                    Write-Host ($marker | Select-Object -First 1)
                }
                if ($ListenHost -ne '127.0.0.1') { Write-Host "Listening on ${ListenHost}:$port" }
                Write-Host "Ready. Models: $url/v1/models"
                Write-Host "OpenAI API base URL: $url/v1"
                return
            }
            Start-Sleep -Milliseconds 500
        }
        if ($process.HasExited) { throw "Server exited with $($process.ExitCode). See $log" }
        throw "Server is still loading. Use status or inspect $log."
    }
    'build' {
        if (Get-ResidentServer) { throw 'Stop the resident server before rebuilding its DLLs.' }
        # Explicit -ExpertPager keeps the incremental pager-only build.
        if (!$ExpertPager -or !$pagerExplicit) {
            & "$PSScriptRoot/native/windows/build.ps1" -Smoke
        }
        if ($hvq) {
            & "$PSScriptRoot/native/windows/build.ps1" -ExpertPager
        }
        return
    }
}

if ($Action -eq 'run' -and [string]::IsNullOrWhiteSpace($Prompt)) {
    throw 'Supply a prompt, for example: .\ds4-n1x.ps1 run "What is two plus two?"'
}
$resident = Get-ResidentServer
if ($hvq -and !$resident) { throw "Run .\ds4-n1x.ps1 start -Profile $Profile first." }
if ($resident) {
    if (!(Test-ProfileReady)) { throw "Profile $Profile is not ready on $url." }
    if ($PSBoundParameters.ContainsKey('Model') -or $PSBoundParameters.ContainsKey('Backend') -or
        $PSBoundParameters.ContainsKey('Context')) { throw 'Choose the model, backend and context when starting the server.' }
    if ($hvq -and $Action -in @('test','bench')) {
        & "$PSScriptRoot/native/windows/hvq-check.ps1" -Endpoint $url -ModelId $modelId -Action $Action
        return
    }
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
    if ($hvq) {
        $request.reasoning_effort = if (!$ReasoningEffort) { 'none' }
            elseif ($ReasoningEffort -match '^\d+$') { [int]$ReasoningEffort }
            else { $ReasoningEffort.ToLowerInvariant() }
    }
    $request = $request | ConvertTo-Json -Depth 4 -Compress
    $answer = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -Body $request -ContentType 'application/json; charset=utf-8' -TimeoutSec 3600
    $answer.choices[0].message.content
    return
}
if ($qwen) {
    $promptText = if ($Action -eq 'test') { 'What is two plus two? Reply with just the digit.' } else { $Prompt }
    & $exe --profile $ggufProfile -m $Model --backend $Backend --ctx $Context --nothink --temp 0 -n $MaxTokens -p $promptText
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
