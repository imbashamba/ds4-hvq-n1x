"""Reproduce the N1X 1214 hVQ verification-width experiment in a new directory."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/windows-settings.json"
MODEL = Path.home() / "models/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF"
BOOK_SHA = "f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f"
GIB = 1 << 30
GPU_FIELDS = (
    "timestamp,utilization.gpu,power.draw,clocks.sm,temperature.gpu,"
    "clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,memory.used"
)
MODES = ("off", "3", "5", "auto")


def on_ac():
    battery = psutil.sensors_battery()
    return battery is None or battery.power_plugged


def measure(cmd, env, out):
    with (
        (out / "gpu.csv").open("w") as gpu,
        (out / "run.log").open("wb") as log,
        (out / "host.csv").open("w") as host,
    ):
        sampler = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=" + GPU_FIELDS, "--format=csv,nounits", "-lms", "250"],
            stdout=gpu,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        child = None
        try:
            started = time.monotonic()
            child = subprocess.Popen(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW
            )
            while child.poll() is None:
                ram, ac = psutil.virtual_memory().available, on_ac()
                print(time.time(), ram, ac, sep=",", file=host, flush=True)
                if ram < 2 * GIB or not ac or time.monotonic() - started > 300:
                    raise RuntimeError(f"Memory, AC or timeout guard tripped in {out}")
                if sampler.poll() is not None:
                    raise RuntimeError("GPU monitoring stopped")
                time.sleep(0.25)
            if child.returncode:
                raise RuntimeError(f"Exit {child.returncode}, see {out / 'run.log'}")
        finally:
            if child is not None and child.poll() is None:
                # With Nsight the benchmark is a child of the profiler.
                try:
                    for proc in psutil.Process(child.pid).children(recursive=True):
                        try:
                            proc.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                child.kill()
                child.wait()
            sampler.terminate()
            sampler.wait()


def run(args, name, width, trace=False, io=False):
    if psutil.virtual_memory().available < 12 * GIB or not on_ac():
        raise RuntimeError("Need 12 GiB available at start and AC power")
    if shutil.disk_usage(args.root).free < 8 * GIB:
        raise RuntimeError("Low free disk space")
    if any(
        (p.info["name"] or "").lower().startswith(("ds4-", "ds4.exe")) for p in psutil.process_iter(["name"])
    ):
        raise RuntimeError("Another model process is active")
    out = args.root / name
    out.mkdir()
    cmd = [
        str(args.bench),
        "--cuda",
        "-m",
        str(args.model_dir / "DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf"),
        "--engram-dir",
        str(args.model_dir / "deepseek-engram"),
        "--prompt-file",
        str(args.root / "prompt.txt"),
        "--ctx-start",
        "2048",
        "--ctx-max",
        "8192",
        "--step-mul",
        "4",
        "--token-log",
        str(out / "tokens.jsonl"),
        "--warmup-prefill",
        "2048",
        "--gen-tokens",
        "128",
        "--csv",
        str(out / "results.csv"),
    ]
    if width == "off":
        cmd.append("--no-dspark")
    elif width != "auto":
        cmd.extend(["--dspark-verify", width])
    if trace:
        cmd = [
            str(args.nsys),
            "profile",
            "--sample=none",
            "--cpuctxsw=none",
            "--trace=cuda",
            "--cuda-graph-trace=node",
            "--export=sqlite",
            "--output=" + str(out / "trace"),
        ] + cmd
    settings = json.loads(SETTINGS.read_text())
    if io:
        settings["DS41_N1X_IO_TRACE"] = "1"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "DS41_"))}
    env.update(settings)
    env["PATH"] = str(Path(env["CUDA_PATH"]) / "bin/arm64") + ";" + env["PATH"]
    meta = {
        "cmd": cmd,
        "settings": settings,
        "binary": hashlib.sha256(args.bench.read_bytes()).hexdigest(),
        "started": time.time(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    measure(cmd, env, out)
    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [(r["prefill_tokens"], r["gen_tokens"]) for r in rows] != [("2048", "128"), ("8192", "128")]:
        raise ValueError(f"Incomplete run in {out}")
    print(name, [r["gen_tps_ss"] for r in rows], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New directory for local logs and token IDs")
    parser.add_argument("--bench", type=Path, default=ROOT / "target/n1x/ds4-bench.exe")
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--nsys", type=Path, help="Enable the two extra CUDA traces with this nsys.exe")
    parser.add_argument("--io", action="store_true", help="Add Engram controls and repeat automatic mode")
    parser.add_argument("--blocks", type=int, default=3)
    args = parser.parse_args()
    if args.blocks < 1 or not args.bench.is_file() or (args.nsys and not args.nsys.is_file()):
        parser.error("Check the block count and executable paths")
    prompt = (ROOT / "speed-bench/promessi_sposi.txt").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(prompt).hexdigest() != BOOK_SHA:
        raise ValueError("Unexpected corpus")
    args.root.mkdir(parents=True)
    (args.root / "prompt.txt").write_bytes(prompt)
    for block in range(1, args.blocks + 1):
        for direction, order in (("f", MODES), ("r", MODES[::-1])):
            for mode in order:
                run(args, f"{block}{direction}-{mode}", mode)
        if block == 1 and args.nsys:
            for mode in ("5", "3"):
                run(args, f"trace-{mode}", mode, trace=True)
    if args.io:
        for mode in MODES:
            run(args, f"io-{mode}", mode, io=True)
        run(args, "io-repeat-auto", "auto", io=True)


if __name__ == "__main__":
    main()
