"""Run the ds41 Spark corpus sweep or a sustained 1214 hVQ session on Windows."""

import argparse
import contextlib
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import psutil

import hvq_session


ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "target/n1x/ds4-server.exe"
MODEL = "DeepSeek-V4.1-Flash-1214-hVQ"
DEFAULT_DIR = Path.home() / "models/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF"
CORPUS = (ROOT / "speed-bench/promessi_sposi.txt").read_bytes().replace(b"\r\n", b"\n")
GIB = 1 << 30


def with_first_logits(record, dump):
    """Hash the first full FP32 row. Speculative decode omits some later rows."""
    previous = dump.stat().st_mtime_ns if dump.exists() else None

    def checked(**row):
        nonlocal previous
        with dump.open("rb") as f:
            first = f.read(129280 * 4)
        stamp = dump.stat().st_mtime_ns
        if len(first) != 129280 * 4 or stamp == previous:
            raise ValueError("Missing or stale first-token logit row")
        previous = stamp
        record(**row, logits_sha256=hashlib.sha256(first).hexdigest())

    return checked


def sample(endpoint, text, limit, *, user=None, token_hash=False):
    payload = dict(model=MODEL, messages=[dict(role="user", content=text)],
                   max_tokens=limit, temperature=0, reasoning_effort="none")
    if user is not None:
        payload["user"] = user
    if token_hash:
        payload["return_token_ids"] = True
    req = Request(endpoint + "/v1/chat/completions", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    before = time.monotonic()
    with urlopen(req, timeout=1800) as response:
        reply = json.load(response)
    wall = time.monotonic() - before
    if reply["model"] != MODEL:
        raise ValueError("Wrong model")
    timing, choice = reply["timings"], reply["choices"][0]
    extra = {}
    if token_hash:
        ids = reply["token_ids"]
        count = reply["usage"]["completion_tokens"]
        if (not ids or len(ids) != count + int(choice["finish_reason"] == "stop" and ids[-1] == 1)
                or any(type(token) is not int or not 0 <= token < 129280 for token in ids)):
            raise ValueError("Incomplete output token IDs")
        extra["token_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return dict(seconds=round(wall, 4), prompt=timing["prefill_tokens"],
                cached=timing["prefill_cached_tokens"], output=reply["usage"]["completion_tokens"],
                finish=choice["finish_reason"], ttft_ms=timing["ttft_ms"],
                prefill_tok_s=timing["prefill_tok_s"], decode_tok_s=timing.get("decode_tok_s"),
                tok_per_step=timing.get("tok_per_step"),
                sha256=hashlib.sha256(choice["message"]["content"].encode()).hexdigest(), **extra)


def sweep(endpoint, record, sizes):
    # Match speed-bench/ds41_spark_sweep.sh, including its four-place ratio.
    cal = sample(endpoint, CORPUS[:8192].decode(errors="replace"), 1)
    record(case="calibration", **cal)
    ratio = round(8192 / cal["prompt"], 4)
    for target in sizes:
        size = int(target * ratio)
        block = CORPUS[262144:262144 + size]
        if len(block) != size:
            raise ValueError("Insufficient corpus")
        row = sample(endpoint, block.decode(errors="replace"), 128)
        record(case="sweep", target=target, **row)
        if row["cached"] or not row["decode_tok_s"] or not row["output"]:
            raise ValueError(f"Invalid full-prefill measurement at {target}")


def soak(endpoint, record, minutes, child):
    deadline = time.monotonic() + 60 * minutes
    cycle = 0
    errors = 0
    transport_failures = 0
    topics = ("sliding window maximum", "stable binary insertion sort")
    while time.monotonic() < deadline:
        cycle += 1
        topic = topics[(cycle - 1) % len(topics)]
        failed = False
        # ABBA order balances both types of code against each long prompt.
        size = (32768, 65536, 65536, 32768)[(cycle - 1) % 4]

        def session_record(**row):
            nonlocal failed
            record(cycle=cycle, topic=topic, **row)
            if row["case"] == "resend" and row["cached"] != row["prompt"]:
                record(case="error", cycle=cycle, stage="resend", message="Partial cache hit")
                failed = True

        # Use the same assertions, prompts and tools as the standalone checks.
        for stage in (partial(hvq_session.ledger, "readers", endpoint, MODEL, record=session_record),
                      partial(hvq_session.run, endpoint, MODEL, record=session_record),
                      partial(hvq_session.mixed, endpoint, MODEL, topic, record=session_record),
                      partial(sweep, endpoint, partial(record, cycle=cycle), [size])):
            if time.monotonic() >= deadline:
                break
            try:
                stage()
                transport_failures = 0
            except (ValueError, RuntimeError, HTTPError) as exc:
                # Keep isolated answer/HTTP failures in the report. Do not
                # hide crashes by restarting or resubmitting the same work.
                record(case="error", cycle=cycle, stage=stage.func.__name__, message=str(exc)[:500])
                failed = True
            except OSError as exc:
                record(case="error", cycle=cycle, stage=stage.func.__name__, message=repr(exc)[:500])
                failed = True
                transport_failures += 1
                if child.poll() is not None or transport_failures >= 3:
                    raise
        errors += int(failed)
        print(f"Finished cycle {cycle}, {max(0, deadline-time.monotonic()):.0f} s remaining", flush=True)
    return errors


def run(args, *, workload=None, overrides=None, trace=False, verify_width=None, track_power=False,
        gpu_interval_ms=1000, no_kv_reuse=False):
    endpoint = f"http://127.0.0.1:{args.port}"
    model = args.model_dir / "DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf"
    if not model.is_file() or not SERVER.is_file():
        raise FileNotFoundError("Missing server or hVQ model")
    for proc in psutil.process_iter(["name"]):
        name = (proc.info["name"] or "").lower()
        if name == SERVER.name.lower() or name.startswith(("ds4-", "ds4.exe", "ds4_stc-", "hv-stage", "hv-export",
                                                          "hv-replay", "hv-prefetch", "hv-guard", "hv-slot",
                                                          "hv-suffix", "hv-defaults", "hv-resize")):
            raise RuntimeError("Another model process is active")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    if psutil.virtual_memory().available < 8 * GIB:
        raise RuntimeError("Insufficient host headroom")
    battery = psutil.sensors_battery() if track_power else None
    if battery and not battery.power_plugged:
        raise RuntimeError("AC disconnected")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "DS41_"))}
    env["PATH"] = str(Path(env["CUDA_PATH"]) / "bin/arm64") + ";" + env["PATH"]
    settings = dict(DS41_N1X_CHUNK=str(args.chunk), DS4_CUDA_NO_VQ_ALIGN="1",
                    DS4_DS41_VQ_FP8="0", DS4_WEIGHT_RESIDENCY="eager",
                    DS4_N1X_DIRECT_WEIGHTS="1", DS41_N1X_ENGRAM="1")
    settings.update(overrides or {})
    if settings.get("DS41_N1X_STREAM_VQ") == "1":
        del settings["DS4_CUDA_NO_VQ_ALIGN"]
    cmd = [str(SERVER), "--cuda", "-m", str(model), "--engram-dir", str(args.model_dir / "deepseek-engram"),
           "--vision-gguf", str(args.model_dir / "DeepSeek-V4.1-Flash.vision.gguf"),
           "--model-id", MODEL, "--port", str(args.port), "--mtp-mode", "auto",
           "--mem-budget-mb", "110000", "--mem-floor-gb", "2"]
    if trace:
        cmd.append("--emit-trace")
    if no_kv_reuse:
        cmd.append("--no-kv-reuse")
    if verify_width is not None:
        cmd.extend(["--dspark-verify", str(verify_width)])
    meta = dict(command=cmd, settings=settings, action=args.action, minutes=args.minutes,
                gpu_interval_ms=gpu_interval_ms,
                server_sha256=hashlib.sha256(SERVER.read_bytes()).hexdigest(),
                corpus_sha256=hashlib.sha256(CORPUS).hexdigest(), started=time.time())
    if track_power:
        meta["power_available"] = battery is not None
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    start = time.monotonic()
    flags = subprocess.CREATE_NO_WINDOW
    power_log = (out / "power.csv").open("w") if track_power else contextlib.nullcontext()
    with power_log as power, (out / "server.log").open("wb") as log, (out / "gpu.csv").open("w") as gpu, \
            (out / "host.csv").open("w") as host, (out / "requests.jsonl").open("w") as results:
        def record(**row):
            row["elapsed"] = round(time.monotonic() - start, 4)
            print(json.dumps(row), file=results, flush=True)
            if not row.get("cycle"):
                print(row, flush=True)

        monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,clocks.sm,utilization.gpu,temperature.gpu",
                                    "--format=csv,noheader,nounits", "-lms", str(gpu_interval_ms)],
                                   stdout=gpu, creationflags=flags)
        child = watcher = None
        try:
            child = subprocess.Popen(cmd, env={**env, **settings}, stdout=log,
                                     stderr=subprocess.STDOUT, creationflags=flags)
            owner = psutil.Process(child.pid)

            def guard():
                print("elapsed,available,rss,private,read_bytes", file=host)
                if power:
                    print("timestamp,plugged,percent", file=power)
                while child.poll() is None:
                    try:
                        free = psutil.virtual_memory().available
                        if free < 2 * GIB:
                            print("2 GiB guard tripped", flush=True)
                            child.kill()
                            return
                        mem = owner.memory_info()
                        print(f"{time.monotonic()-start:.3f},{free},{mem.rss},{mem.private},{owner.io_counters().read_bytes}",
                              file=host, flush=True)
                        if power and (status := psutil.sensors_battery()):
                            print(f"{time.time()},{int(status.power_plugged)},{status.percent}", file=power, flush=True)
                        time.sleep(.25)
                    except psutil.NoSuchProcess:
                        return
                    except Exception:
                        child.kill()
                        raise

            watcher = threading.Thread(target=guard, daemon=True)
            watcher.start()
            while True:
                if child.poll() is not None or time.monotonic() - start > 300:
                    raise RuntimeError("Server failed to start")
                try:
                    with urlopen(endpoint + "/v1/models", timeout=2) as response:
                        models = json.load(response)["data"]
                    if not any(m["id"] == MODEL for m in models):
                        raise RuntimeError("Unexpected model")
                    break
                except OSError:
                    time.sleep(.25)
            record(case="ready", pid=child.pid)
            errors = 0
            if workload:
                workload(endpoint, record)
            elif args.action == "sweep":
                sweep(endpoint, record, range(2048, 65537, 2048))
            else:
                errors = soak(endpoint, record, args.minutes, child)
            if child.poll() is not None or monitor.poll() is not None:
                raise RuntimeError("Server or GPU monitor exited")
            record(case="complete", failed_cycles=errors)
            if errors:
                raise RuntimeError(f"{errors} cycles had failures")
        finally:
            for p in (child, monitor):
                if p and p.poll() is None:
                    p.terminate()
                    p.wait()
            if watcher:
                watcher.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sweep", "soak"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--chunk", type=int, choices=(512, 1024, 2048), default=1024)
    parser.add_argument("--minutes", type=int, default=120)
    options = parser.parse_args()
    if options.minutes <= 0:
        parser.error("--minutes must be positive")
    run(options)
