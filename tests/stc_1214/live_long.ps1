# Match the native 8,192-token fixture, including the splice at token 128.
param(
    [ValidateSet('ds41f','ds41f-1214','ds41f-1214-2.19')][string]$Profile = 'ds41f-1214',
    [switch]$Extended
)
$ErrorActionPreference='Stop'
$last = if ($Extended) {1120} else {649}
$expected = if ($Extended) {16977} else {8192}
$lines = @('The tracking number for the sapphire parcel is 72519. Remember this for the final question.')
foreach ($i in 0..$last) {
    if (!$Extended -and $i -eq 7) { $lines += 'The and closed the ledger.' }
    if (!$Extended -and $i -ge 7 -and $i -lt 114) { continue }
    $lines += "The clerk recorded parcel $i in bin $($i % 19) and closed the ledger."
}
$lines += 'What is the tracking number for the sapphire parcel? Reply with just the number.'
$q = $lines -join "`n"
$messages = @(@{role='user';content=$q})
function Invoke-RetrievalCase($turns) {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $json = @{model=$Profile;messages=$turns;temperature=0;max_tokens=10;reasoning_effort='none'} | ConvertTo-Json -Compress -Depth 6
    $r = Invoke-RestMethod http://127.0.0.1:8081/v1/chat/completions -ContentType application/json -Body $json -Method Post -TimeoutSec 1800
    $watch.Stop()
    [pscustomobject]@{elapsed=$watch.Elapsed.TotalSeconds;usage=$r.usage;answer=$r.choices[0].message.content} | ConvertTo-Json -Depth 6 -Compress | Out-Host
    return $r
}
$r=Invoke-RetrievalCase $messages
$repeat=Invoke-RetrievalCase $messages
$more=Invoke-RetrievalCase ($messages+@($r.choices[0].message,@{role='user';content='Repeat the sapphire tracking number. Just the number.'}))
if($r.usage.prompt_tokens -ne $expected -or $repeat.usage.prompt_tokens_details.cached_tokens -ne ($expected-1) -or $more.usage.prompt_tokens_details.cached_tokens -lt $expected){throw 'Prompt reuse failed'}
if(@($r,$repeat,$more) | Where-Object {$_.choices[0].message.content -ne '72519'}){throw 'Retrieval failed'}
