# Exercise a running local 1214 profile. No process management or model loads.
param([ValidateSet('ds41f','ds41f-1214','ds41f-1214-2.19')][string]$Profile = 'ds41f-1214')
$ErrorActionPreference = 'Stop'
$base = 'http://127.0.0.1:8081/v1'
$name = if ($Profile -ne 'ds41f-1214') { 'DeepSeek-V4.1-Flash-1214-STC2-2.19' } else { 'DeepSeek-V4.1-Flash-1214-STC-1.5' }
if ((Invoke-RestMethod "$base/models").data[0].id -ne $name) { throw 'Expected the 1214 STC host.' }

function Invoke-StcChat([hashtable]$Request) {
    $body = $Request | ConvertTo-Json -Depth 6 -Compress
    Invoke-RestMethod "$base/chat/completions" -Method Post -Body $body -ContentType 'application/json'
}

$messages = @(@{role='user';content='Capital of France?'})
$body = @{model=$name;messages=$messages;temperature=0;max_tokens=16;reasoning_effort='none'}
$answer = Invoke-StcChat $body
$expected = if ($Profile -ne 'ds41f-1214') { 'The capital of France is **Paris**.' } else { 'Paris is the capital of France.' }
if ($answer.choices[0].message.content -cne $expected -or $answer.choices[0].finish_reason -ne 'stop') {
    throw 'Unexpected first completion.'
}
$body.model = $Profile
$repeat = Invoke-StcChat $body
if ($repeat.choices[0].message.content -cne $answer.choices[0].message.content -or
    $repeat.usage.prompt_tokens_details.cached_tokens -ne ($repeat.usage.prompt_tokens - 1)) {
    throw 'Identical prompt reuse failed.'
}

$body.messages = $messages + @($answer.choices[0].message, @{role='user';content='What is 17+25? Reply with just the number.'})
$next = Invoke-StcChat $body
if ($next.choices[0].message.content -cne '42' -or $next.usage.prompt_tokens_details.cached_tokens -lt $answer.usage.prompt_tokens) {
    throw "Continuation failed: $($next | ConvertTo-Json -Depth 6)"
}
$body.messages = @(@{role='user';content='2+2='})
$body.max_tokens = 1
$body.stream = $true
$response = Invoke-WebRequest "$base/chat/completions" -Method Post -Body ($body | ConvertTo-Json -Depth 6) -ContentType 'application/json'
$events = [string]$response.Content
if (!$events.Contains('"content":"4"') -or !$events.Contains('"finish_reason":"length"') -or !$events.Contains('data: [DONE]')) {
    throw "Unexpected SSE response: $events"
}
$chat = $body.Clone()
$chat.reasoning_effort = 'medium'
$chat.tools = @(@{type='function';function=@{name='lookup'}})
$chat.stream_options = @{include_usage=$true}
$response = Invoke-WebRequest "$base/chat/completions" -Method Post -Body ($chat | ConvertTo-Json -Depth 6) -ContentType 'application/json'
$chunks = @(([string]$response.Content -split "\r?\n") | Where-Object { $_.StartsWith('data: {') } | ForEach-Object { $_.Substring(6) | ConvertFrom-Json })
$summary = $chunks[-1]
if ($chunks[-2].choices[0].finish_reason -ne 'length' -or $summary.choices.Count -ne 0 -or
    $summary.usage.completion_tokens -ne 1 -or $summary.usage.total_tokens -ne ($summary.usage.prompt_tokens + 1)) {
    throw 'Missing final streaming usage.'
}
$body.stream = $false
if ($Profile -ne 'ds41f-1214') {
    # An accepted draft can carry the closing token and the first answer together.
    $thinking = @{
        model=$name;temperature=0;max_tokens=128;reasoning_effort=75
        messages=@(@{role='user';content='What is 17+25? Answer with only the number.'})
    }
    $json = Invoke-StcChat $thinking
    $message = $json.choices[0].message
    if (!$message.reasoning_content -or $message.content.Trim() -ne '42' -or
        $json.usage.completion_tokens_details.reasoning_tokens -lt 1) {
        throw 'Expected separate reasoning and answer.'
    }
    $thinking.reasoning_effort = 'high'
    $thinking.stream = $true
    $response = Invoke-WebRequest "$base/chat/completions" -Method Post -Body ($thinking | ConvertTo-Json -Depth 6) -ContentType 'application/json'
    $parts = @(([string]$response.Content -split "\r?\n") | Where-Object { $_.StartsWith('data: {') } | ForEach-Object { ($_.Substring(6) | ConvertFrom-Json).choices[0].delta })
    if (($parts.reasoning_content -join '') -cne $message.reasoning_content -or
        ($parts.content -join '') -cne $message.content) { throw 'Stream and JSON differ.' }
    $thinking.stream = $false
    $thinking.max_tokens = 1
    $limited = Invoke-StcChat $thinking
    if ($limited.choices[0].message.content -or !$limited.choices[0].message.reasoning_content -or
        $limited.choices[0].finish_reason -ne 'length') { throw 'Truncated reasoning leaked into the answer.' }
}
$body.temperature = 1.0
$body.top_p = 0.95
$body.seed = 42
$body.max_tokens = 4
$sampled = Invoke-StcChat $body
if (!$sampled.choices[0].message.content) { throw 'Empty sampled output.' }
$body.max_tokens = 999999
$rejected = Invoke-WebRequest "$base/chat/completions" -Method Post -Body ($body | ConvertTo-Json -Depth 6) -ContentType 'application/json' -SkipHttpErrorCheck
if ($rejected.StatusCode -ne 400) { throw 'Oversized request admitted.' }
[pscustomobject]@{
    Answer=$answer.choices[0].message.content
    Reused=$repeat.usage.prompt_tokens_details.cached_tokens
    Continuation=$next.choices[0].message.content
    ContinuedTokens=$next.usage.prompt_tokens_details.cached_tokens
    Sampled=$sampled.choices[0].message.content
    Streaming='passed'
    Admission=$rejected.StatusCode
}
