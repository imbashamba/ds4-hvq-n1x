# Match the native 8,192-token fixture, including the splice at token 128.
$ErrorActionPreference='Stop'
$lines = @('The tracking number for the sapphire parcel is 72519. Remember this for the final question.')
foreach ($i in 0..649) {
    if ($i -eq 7) { $lines += 'The and closed the ledger.' }
    if ($i -ge 7 -and $i -lt 114) { continue }
    $lines += "The clerk recorded parcel $i in bin $($i % 19) and closed the ledger."
}
$lines += 'What is the tracking number for the sapphire parcel? Reply with just the number.'
$q = $lines -join "`n"
$messages = @(@{role='user';content=$q})
function Invoke-RetrievalCase($turns) {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $json = @{model='ds41f-1214';messages=$turns;temperature=0;max_tokens=10} | ConvertTo-Json -Compress -Depth 6
    $r = Invoke-RestMethod http://127.0.0.1:8081/v1/chat/completions -ContentType application/json -Body $json -Method Post -TimeoutSec 1800
    $watch.Stop()
    [pscustomobject]@{elapsed=$watch.Elapsed.TotalSeconds;usage=$r.usage;answer=$r.choices[0].message.content} | ConvertTo-Json -Depth 6 -Compress | Out-Host
    return $r
}
$r=Invoke-RetrievalCase $messages
$repeat=Invoke-RetrievalCase $messages
$more=Invoke-RetrievalCase ($messages+@($r.choices[0].message,@{role='user';content='Repeat the sapphire tracking number. Just the number.'}))
if($r.usage.prompt_tokens -ne 8192 -or $repeat.usage.prompt_tokens_details.cached_tokens -ne 8191 -or $more.usage.prompt_tokens_details.cached_tokens -lt 8192){throw 'Prompt reuse failed'}
if(@($r,$repeat,$more) | Where-Object {$_.choices[0].message.content -ne '72519'}){throw 'Retrieval failed'}
