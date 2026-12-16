# Read-only client for one running 1214 server. Save the JSONL from each
# profile so strict formatting, unfinished replies and wrong values are visible.
[CmdletBinding()]
param(
    [ValidateSet('ds41f','ds41f-1214','ds41f-1214-2.19')]
    [Parameter(Mandatory)][string]$Profile,
    [ValidateRange(0,2)][double]$Temperature = 0,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
$base = 'http://127.0.0.1:8081/v1'
$model = (Invoke-RestMethod "$base/models").data[0]
$expected = if ($Profile -ne 'ds41f-1214') {
    'DeepSeek-V4.1-Flash-1214-STC2-2.19'
} else {
    'DeepSeek-V4.1-Flash-1214-STC-1.5'
}
if ($model.id -cne $expected) { throw "Expected $expected, got $($model.id)" }

# Freeze the three known cases separately from the new problems. The key
# never goes to the server. All requests start independent conversations.
$cases = @(
    @('tolls', '25', 'A route costs 18 plus 7 in tolls. A second costs 26 including tolls. What is the cheaper total? Reply with only the integer.'),
    @('schedule', '14', 'Jobs A and B start together and take 6 and 8 minutes. C takes 5 minutes after A. D takes 3 minutes after B and C. How many minutes until D finishes? Return only the number.'),
    @('ledger', '93', 'A ledger starts at 100. Debit 18, credit 7, reverse the debit, then debit 14. Return only the final balance.'),
    @('shipping', '37', 'One vendor charges 29 plus 9 delivery. Another charges 37 delivered. What is the lowest delivered cost? Return only the integer.'),
    @('pipeline', '21', 'Build takes 7 minutes. Tests take 9 minutes after build. Documentation takes 14 minutes starting at time zero. Release takes 5 minutes after both tests and documentation. Assuming earliest starts and no resource limits, at what minute is release complete? Return only the integer.'),
    @('percent', '96', 'A sensor starts at 100. Its reading rises by 20 percent, then falls by 20 percent of the new reading. What is the final reading? Return only the integer.'),
    @('weighted', '74', 'A group of 6 students has an average of 80. A second group of 4 has an average of 65. What is the combined average across students? Return only the integer.'),
    @('stack', '134', "What does this Python print? Reply only with the printed digits.`ns = [1,2,3,4]`ns[1:3] = s[2:]`ns.pop(-2)`nprint(''.join(map(str,s)))"),
    @('loop', '3', "What does this Python print? Return only the integer.`na = 0`nfor x in [3,1,4,1,5]:`n    if x == 1: continue`n    a = (2*a+x) % 11`nprint(a)"),
    @('join', '5', 'SQL table A has keys 1, 1, 2. Table B has keys 1, 1, 3. How many rows does SELECT * FROM A LEFT JOIN B ON A.k = B.k return? There is no DISTINCT. Return only the integer.'),
    @('cache', '6', 'An initially empty two-entry cache evicts the least recently used key. Count misses for the accesses A B A C B A A C in order. A hit updates recency. Return only the integer.'),
    @('clock', '38', 'A process starts at 23:47 and ends at 00:25 the next day, with no clock changes. How many minutes did it run? Return only the integer.'),
    @('overlap', '2', 'Each job needs one worker for its half-open interval. Jobs run during [0,4), [1,3), [3,5), [4,8). What is the minimum number of workers to cover them all? Return only the integer.'),
    @('mapping', 'green', 'Ada, Ben and Cy each have one of red, blue and green, all distinct. Ben has blue. Ada does not have red. Which color does Ada have? Reply with only the lowercase color.'),
    @('revision', '9417', 'A ticket was first assigned code 7719. A later note proposed 8204 but was rejected. A signed correction replaced the code with 9417. A stale export still shows 7719. What code is currently approved? Return only the digits.'),
    @('allocation', '7', 'A file of 1001 bytes is stored in 160-byte blocks. The final block may be partly empty. How many blocks are required? Reply with only the integer.')
)
if ($cases.Count -ne 16) { throw 'Unexpected case count' }
foreach ($case in $cases) {
    $id, $key, $prompt = $case
    $body = @{
        model = $Profile
        messages = @(@{role='user'; content=$prompt})
        max_tokens = 192
        reasoning_effort = 'none'
        temperature = $Temperature
        top_p = 0.95
        seed = $Seed
    } | ConvertTo-Json -Depth 5 -Compress
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $reply = Invoke-RestMethod "$base/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 300
    if ($reply.model -cne $expected) { throw 'Wrong response model' }
    $choice = $reply.choices[0]
    $text = $choice.message.content.Trim()
    [ordered]@{
        case = $id
        model = $reply.model
        depth = $model.draft_tokens
        temperature = $Temperature
        seed = $Seed
        expected = $key
        answer = $text
        exact = ($choice.finish_reason -eq 'stop' -and $text -ceq $key)
        finish = $choice.finish_reason
        tokens = $reply.usage.completion_tokens
        seconds = [math]::Round($watch.Elapsed.TotalSeconds, 3)
    } | ConvertTo-Json -Compress
}
