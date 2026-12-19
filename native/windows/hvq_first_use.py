"""Measure hVQ first-touch weights and pinned buffers on a fresh Windows server."""

import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

import hvq_benchmark as bench


def allocations(endpoint):
    with urlopen(endpoint + "/metrics", timeout=10) as response:
        metrics = response.read().decode()
    cells = re.findall(
        r'^ds4_memory_bytes\{domain="([^"]+)",class="([^"]+)",state="allocated"\} (\d+)$',
        metrics, re.MULTILINE)
    mib = {(domain, name): round(int(value) / (1 << 20), 3) for domain, name, value in cells}
    return dict(device_mib=mib["unified_device", "weight_arena"],
                mapped_mib=mib["pinned_host", "weight_host_pin"],
                staging_mib=mib["pinned_host", "stage_pin"])


def workload(endpoint, record):
    # Separate the post-request samples from transient workspace in host.csv.
    time.sleep(2)
    record(case="idle", **allocations(endpoint))
    for name, label, value, rows in (
            ("first", "blue", "743", 0), ("warm", "red", "489", 0),
            ("prefill", "gold", "623", 585), ("repeat", "gold", "623", 585),
            ("switch", "yellow", "785", 610)):
        data = f"The project is {label}.\n"
        data += "".join(f"Record {i} belongs to project {label}.\n" for i in range(rows))
        data += f"The code for this project is {value}."
        messages = [dict(role="system", content=data),
                    dict(role="user", content="What is this project's code? Reply with only the number.")]
        body = dict(model=bench.MODEL, messages=messages, max_tokens=10, reasoning_effort="none",
                    stream=False, temperature=0)
        req = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=300) as response:
            result = json.load(response)
        seconds = time.monotonic() - start
        usage = result["usage"]
        answer = result["choices"][0]["message"]["content"].strip()
        n = usage["prompt_tokens"]
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        time.sleep(2)
        record(case=name, seconds=round(seconds, 4), prompt=n, cached=hit,
               answer=answer, passed=answer == value, **allocations(endpoint))
        if answer != value or (name == "repeat" and hit != n):
            raise RuntimeError(f"{name}: incorrect answer or incomplete exact resend")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--copy-mib", type=int, choices=(16, 64, 128), default=64)
    args = parser.parse_args()
    bench.SERVER = args.server.resolve()
    report = bench.ROOT / "docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18"
    settings = json.loads((report / "windows-settings.json").read_text())
    settings.update(DS41_N1X_GRAPH_IDLE_SEC="60", DS41_N1X_Q4K_PIPE="1", DS41_N1X_FP8_PAIR="1",
                    DS41_N1X_ADAPTIVE="1", DS41_N1X_CHAT_CACHE="1", DS41_N1X_CHAT_SLOTS="4",
                    DS41_N1X_PREFIX="tail", DS4_CUDA_WEIGHT_CACHE_VERBOSE="1",
                    DS4_CUDA_MODEL_COPY_CHUNK_MB=str(args.copy_mib))
    params = argparse.Namespace(model_dir=args.model_dir, port=8081, action="serving",
                                chunk=2048, minutes=0, output=args.output)
    bench.run(params, workload=workload, overrides=settings)
