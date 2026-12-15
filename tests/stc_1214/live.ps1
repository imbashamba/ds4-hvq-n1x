# Exercise a running local 1214 profile. No process management or model loads.
$ErrorActionPreference = 'Stop'
$base = 'http://127.0.0.1:8081/v1'
$name = 'DeepSeek-V4.1-Flash-1214-STC-1.5'
if ((Invoke-RestMethod "$base/models").data[0].id -ne $name) { throw 'Expected the 1214 STC host.' }

function Invoke-StcChat([hashtable]$Request) {
    $body = $Request | ConvertTo-Json -Depth 6 -Compress
    Invoke-RestMethod "$base/chat/completions" -Method Post -Body $body -ContentType 'application/json'
}

$messages = @(@{role='user';content='Capital of France?'})
$body = @{model=$name;messages=$messages;temperature=0;max_tokens=16}
$answer = Invoke-StcChat $body
if ($answer.choices[0].message.content -cne 'Paris is the capital of France.' -or $answer.choices[0].finish_reason -ne 'stop') {
    throw 'Unexpected first completion.'
}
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
$body.stream = $false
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
