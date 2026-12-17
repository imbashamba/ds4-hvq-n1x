# Greedy HTTP checks for a resident 1214 server.
param(
    [Parameter(Mandatory)][string]$Endpoint,
    [Parameter(Mandatory)][string]$ModelId,
    [ValidateSet('test','bench','review','session','readers','prefix','tune','boundary')][string]$Action = 'test',
    [string]$Topic = 'sliding window maximum'
)
$ErrorActionPreference = 'Stop'

if ($Action -in 'session','readers','prefix','tune','boundary') {
    python "$PSScriptRoot/hvq_session.py" --endpoint $Endpoint --model $ModelId --action $Action --topic $Topic
    if ($LASTEXITCODE) { throw "The hVQ $Action check failed." }
    return
}

function Invoke-Check($Name, $Text, $Limit, $Expected) {
    $body = @{
        model = $ModelId
        messages = @(@{role='user'; content=$Text})
        max_tokens = $Limit
        temperature = 0
        reasoning_effort = 'none'
    } | ConvertTo-Json -Depth 4 -Compress
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $reply = Invoke-RestMethod "$Endpoint/v1/chat/completions" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 1800
    $timer.Stop()
    $answer = $reply.choices[0].message.content.Trim()
    if ($reply.model -ne $ModelId -or $answer -notmatch $Expected) { throw "Unexpected $Name response from $($reply.model): $answer" }
    $long = $Name -in 'guide','merge','count'
    if ($long -and $reply.usage.completion_tokens -ne $Limit) { throw "Short $Name reply: $answer" }
    $result = [ordered]@{
        Case = $Name
        Prompt = $reply.usage.prompt_tokens
        Cached = $reply.usage.prompt_tokens_details.cached_tokens
        Output = $reply.usage.completion_tokens
        Seconds = [math]::Round($timer.Elapsed.TotalSeconds, 3)
        FirstTokenMs = $reply.timings.ttft_ms
        PrefillTokSec = $reply.timings.prefill_tok_s
        DecodeTokSec = $reply.timings.decode_tok_s
    }
    if ($Action -eq 'review') {
        $result.TokensPerStep = $reply.timings.tok_per_step
        $result.Finish = $reply.choices[0].finish_reason
        # Keep short responses visible. Compare long outputs without running generated code.
        $result.Answer = if ($long) {
            $bytes = [Text.Encoding]::UTF8.GetBytes($reply.choices[0].message.content)
            $stream = [IO.MemoryStream]::new($bytes)
            try { (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash.ToLowerInvariant() }
            finally { $stream.Dispose() }
        } else { $answer }
    }
    [pscustomobject]$result
}

if ($Action -in 'test','review') {
    Invoke-Check sum 'What is two plus two? Reply with just the digit.' 12 '^4$'
    Invoke-Check capital 'Capital of France? Reply with just the city name.' 12 '^Paris\.?$'
    Invoke-Check addition 'What is 17+25? Reply with just the number.' 12 '^42$'
    Invoke-Check median 'The measurements were 38, 47 and 42 seconds. What is the median? Reply with just the integer.' 12 '^42$'
    if ($Action -eq 'test') { return }
}

# Use the STC ledger fixture as plain text so both HTTP servers receive the same bytes.
$ledger = [Text.StringBuilder]::new("The tracking number for the sapphire parcel is 72519. Remember this for the final question.`n")
for ($i = 0; $i -lt 550; $i++) {
    [void]$ledger.Append("The clerk recorded parcel $i in bin $($i % 19) and closed the ledger.`n")
}
$text = $ledger.ToString() + 'What is the tracking number for the sapphire parcel? Reply with just the number.'
Invoke-Check retrieval $text 10 '^72519$'
Invoke-Check resend $text 10 '^72519$'
Invoke-Check guide 'Write a 300-word procedure for reconciling a ledger against physical parcels. Include the sapphire number 72519 and explain how to handle missing bins.' 128 '\S'
if ($Action -ne 'review') { return }

Invoke-Check merge 'Implement a merge of two sorted sequences of integers in Python. Include type annotations, docstring, and tests for duplicate and missing values. Output only Python code.' 128 '\S'
Invoke-Check count 'Count from 1 to 100, separated by commas.' 128 '\S'
$buffers = 'A server starts with 130 GiB free, allocates 81 GiB for weights and three 4 GiB buffers, and then releases one buffer. How many GiB are free? Return only the integer.'
# Report both answer limits so truncation and format errors are visible.
Invoke-Check buffers12 $buffers 12 '\S'
Invoke-Check squares 'What does the Python expression sum(i*i for i in range(1,10) if i%2) evaluate to? Return only the integer.' 12 '^165$'
Invoke-Check product 'What is 17 times 23? Return only the integer.' 12 '^391$'
Invoke-Check newest 'Which file is newest? a.txt was saved at 09:15 UTC, b.txt at 08:00 UTC, c.txt at 10:30 UTC, all on the same date. Reply with only its filename.' 12 '^c\.txt$'
Invoke-Check buffers48 $buffers 48 '\S'
