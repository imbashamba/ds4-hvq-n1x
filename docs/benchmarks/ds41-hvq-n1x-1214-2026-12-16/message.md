# Saving the system and tool prefix on N1X

Keep the existing defaults. A checkpoint immediately before the first
user message helped when the requested file changed near the start of
a long task. It made late edits slower and changed the first-token
logits. This experiment targets time to first token only.

On December 17, 2026, one Windows ARM64 server process per mode ran
the same [synthetic tool requests](message.csv) with 1214 hVQ and
greedy DSpark. Each process started fresh. Cold disabled KV reuse.
Chunk used the optional last full checkpoint with at least one chunk
left. Message used the same volatile slot before the first user
marker. Both retained the prompt and turn checkpoints. The largest
observed prefix allocations, including spare tensor capacity and host
keys, were 31,836,888 bytes for message and 33,128,448 for chunk.
The harness checks this budget on this workload. It is not a general
allocator limit.

| Request | Message TTFT s | Chunk TTFT s | Cold TTFT s |
|---|---:|---:|---:|
| Initial request | 6.594 | 5.912 | 5.821 |
| Different file | 4.068 | 5.726 | 5.512 |
| Third file | 3.968 | 5.578 | 5.560 |
| Late one-token edit | 4.046 | 2.904 | 5.564 |
| Exact repeat | 0.067 | 0.058 | 5.582 |
| System revision | 6.174 | 5.549 | 5.559 |
| Tool schema revision | 6.280 | 5.610 | 5.568 |
| New file after disconnect | 4.546 | 5.964 | 5.964 |

The first two file changes reused 3,139 of 7,073 tokens with message
and zero with chunk. The late edit reused 4,096 with chunk. Both
policies reused 7,073 on the exact repeat and missed after changing
one token in either system text or tool schema. A separate streaming
request disconnected after the first content delta. Each server
emitted two tokens before stopping and handled the next request
correctly. Total client time for the eight completed calls was 44.64 s
for message, 45.90 s for chunk and 53.74 s for cold. This is one pass
per mode with fixed order and synthetic file changes. The difference
does not estimate savings for a normal append-only chat.

All 24 completed requests generated the expected read call. Each
matched the cold output IDs. First-token FP32 logit hashes matched
cold on 8/8 chunk requests and 0/8 message requests, even on the first
request with no prior KV. Splitting at 3,139 changes the prefill
batch shapes. The comparison establishes a numerical difference,
without measuring its effect on broader task accuracy.

## Reproduce

Build the Windows server and run the [comparison](../../../native/windows/hvq_message.py)
from the repository root with a fresh output directory.

```powershell
python native/windows/hvq_message.py target/hvq-message
```

Use `--server` for a separate binary and `--report-only` for existing
traces. The measured binary SHA-256 was
`f872486eb3b23b0c719134f98e18a9f1b8ccdf691684038e8d5fdcf256d48345`.
The new placement now requires both `DS41_N1X_PREFIX=message` and
`--emit-trace`. It applies only to text. The original chunk option
remains `DS41_N1X_PREFIX=1`. Use synthetic prompts on a single-user
server. Client labels do not provide authenticated cache isolation.
