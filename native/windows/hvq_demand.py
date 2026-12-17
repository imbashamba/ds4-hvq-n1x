"""Measure Engram demand waits, lookahead and concurrent Windows volume reads."""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
import re
import struct
import threading
import time

import hvq_pricing as pricing
from hvq_benchmark_report import write_csv


# The second four-reader control is also the start of the 4/8/8/4 trial.
RUNS = (("baseline", 4, 0), ("cache", 4, 4), ("repeat", 4, 0),
        ("eight-a", 8, 0), ("eight-b", 8, 0), ("four-b", 4, 0))


def volume_reads(drive, path, stop):
    # IOCTL_DISK_PERFORMANCE. BytesRead is the first LARGE_INTEGER.
    # These are volume-wide counters. The server's ReadTransferCount also
    # counts Windows file-cache hits, so it cannot identify storage stalls.
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wt.HANDLE
    handle = wt.HANDLE(kernel.CreateFileW("\\\\.\\" + drive, 0, 3, None, 3, 0, None))
    if handle.value == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        buf = ct.create_string_buffer(128)
        size = wt.DWORD()
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["at_us", "bytes"])
            while not stop.is_set():
                if not kernel.DeviceIoControl(handle, 0x70020, None, 0, buf, len(buf), ct.byref(size), None):
                    raise ct.WinError(ct.get_last_error())
                if size.value < 8:
                    raise ValueError("Missing disk counters")
                writer.writerow([time.time_ns() // 1000, struct.unpack_from("<Q", buf)[0]])
                time.sleep(.002)
    finally:
        kernel.CloseHandle(handle)


def measure(args, path, readers, cache_mib):
    stop = threading.Event()

    def probe(endpoint, record, *, dump):
        with ThreadPoolExecutor(max_workers=1) as pool:
            monitor = pool.submit(volume_reads, args.model_dir.resolve().drive, path / "volume.csv", stop)
            try:
                pricing.workload(endpoint, record, dump=dump)
            finally:
                stop.set()
                monitor.result()

    pricing.measure(args, path, probe=probe, overrides=dict(
        DS41_N1X_IO_TRACE="1", DS41_N1X_CACHE_MIB=str(cache_mib), DS41_N1X_READERS=str(readers)))


def disk_windows(path):
    with (path / "volume.csv").open() as f:
        stamps, counts = zip(*((int(r["at_us"]), int(r["bytes"])) for r in csv.DictReader(f)))
    if any(b < a for xs in (counts, stamps) for a, b in zip(xs, xs[1:])):
        raise ValueError("Non-monotone volume samples")
    previous = None
    quiet = []
    for i, count in enumerate(counts):
        if i and count > counts[i-1]:
            if previous is not None and stamps[i-1] - stamps[previous] >= 100_000:
                quiet.append(i)
            previous = i

    def measure_window(start, end):
        lo, hi = bisect_left(stamps, start) - 1, bisect_left(stamps, end)
        if lo < 0 or hi >= len(stamps):
            raise ValueError("Missing volume samples")
        if counts[lo] == counts[hi]:
            return "none"
        i = bisect_left(quiet, lo + 1)
        return "after_gap" if i < len(quiet) and quiet[i] <= hi else "active"

    return measure_window


def collect(path, readers=4, cache_mib=0):
    (server, command, settings), requests, rounds = pricing.read_run(path, readers=str(readers))
    if settings.get("DS41_N1X_IO_TRACE") != "1" or settings.pop("DS41_N1X_CACHE_MIB") != str(cache_mib):
        raise ValueError("Missing Engram trace")
    del settings["DS41_N1X_READERS"]
    disk = disk_windows(path)
    log = (path / "server.log").read_text(errors="replace")
    sections = log.split("engram rows: open cached")[2:]
    blocks = []
    for q, section in zip(requests, sections, strict=True):
        jobs = re.findall(r"engram demand pos=(\d+) n=(\d+) first=(\d+) at_us=(\d+) queue_us=(\d+) work_us=(\d+)", section)
        waits = [re.findall(fr"engram slot={i} n=(\d+) wait_us=(\d+)", section) for i in range(2)]
        reads = re.findall(r"ds41: rows=(\d+) hits=(\d+) reads=(\d+)", section)
        lookahead = re.findall(r"engram lookahead pos=(\d+) n=(\d+) work_us=(\d+)", section)
        consumed = re.findall(r"engram prefetched pos=(\d+) n=(\d+)", section)
        check = [(pos, n) for pos, n, first, *_ in jobs if first == "1"]
        if ([(pos, n) for pos, n, _ in lookahead] != consumed or consumed != check
                or len(consumed) != (q["prompt"] - 1) // 2048):
            raise ValueError("Unmatched lookahead")
        q["prefetched"] = sum(int(n) for _, n in consumed)
        q["lookahead_us"] = sum(int(t) for _, _, t in lookahead)
        q["retire_us"] = sum(map(int, re.findall(r"engram retire_us=(\d+)", section)))
        q["declare_us"] = sum(map(int, re.findall(r"engram declare_us=(\d+)", section)))
        q["prepare_us"] = sum(map(int, re.findall(r"engram prepare_us=(\d+)", section)))
        verified = [r for r in rounds if r["request"] == q["request"]]
        cursor = j = 0
        for job, w0, w1 in zip(jobs, *waits, strict=True):
            pos, n, first, at, queue, work = map(int, job)
            if n != int(w0[0]) or n != int(w1[0]) or pos != cursor:
                raise ValueError(f"Unexpected block {job}")
            b = dict(request=q["request"], context=q["context"], pos=pos, n=n,
                     queue_us=queue, work_us=work, layer1_us=int(w0[1]), layer14_us=int(w1[1]),
                     disk=disk(at, at + work))
            if pos < q["prompt"]:
                cursor += n
                b.update(route="prefill", uncommitted=0, hits=0, reads=0)
            else:
                r = verified[j]
                if first or r["pos"] != pos or r["rows"] != n:
                    raise ValueError("Verification mismatch")
                cursor += 1 + r["accepted"]
                hits = calls = 0
                for k in (0, 1):
                    rows, h, c = map(int, reads[2 * j + k])
                    if rows != 24 * n or 2 * (rows - h) != c or (not cache_mib and h):
                        raise ValueError("Unexpected row accounting")
                    hits += h
                    calls += c
                b.update(route=r["route"], uncommitted=n - 1 - r["accepted"], hits=hits, reads=calls)
                j += 1
            blocks.append(b)
        if j != len(verified) or 2 * j != len(reads):
            raise ValueError("Missing verification rows")
    return (server, command, settings), requests, blocks


def summary(blocks, group):
    waits = [b["layer1_us"] + b["layer14_us"] for b in blocks]
    row = dict(group=group, blocks=len(blocks), positions=sum(b["n"] for b in blocks),
               uncommitted=sum(b["uncommitted"] for b in blocks), hits=sum(b["hits"] for b in blocks),
               reads=sum(b["reads"] for b in blocks), wait_us=sum(waits), over_10ms=sum(v > 10000 for v in waits))
    for key in ("queue", "work", "layer1", "layer14", "wait"):
        values = sorted(waits if key == "wait" else [b[key + "_us"] for b in blocks])
        for pct in (50, 95, 99, 100):
            row[f"{key}_p{pct}_us"] = values[(len(values) * pct - 1) // 100]
    return row


def report(path, readers, cache_mib):
    config, requests, blocks = collect(path, readers, cache_mib)
    decode = [b for b in blocks if b["route"] != "prefill"]
    rows = [summary(decode, "decode")]
    for name in ("prefill", "direct", "capture", "replay", "none", "active", "after_gap"):
        group = [b for b in (blocks if name == "prefill" else decode) if name in (b["route"], b["disk"])]
        if group:
            rows.append(summary(group, name))
    for name, data in (("blocks", blocks), ("requests", requests), ("summary", rows)):
        write_csv(path.parent / f"demand-{name}.csv", data)
    print(config[0], readers, "readers per shard,", cache_mib, "MiB per shard")
    print(rows[0])
    return config, requests, rows


def run(args):
    plan = RUNS if args.suite else [("", args.readers, args.cache_mib)]
    reference = None
    results = {"requests": [], "summary": []}
    for name, readers, cache in plan:
        path = args.root / name / "auto"
        if not args.report_only:
            measure(args, path, readers, cache)
        config, requests, rows = report(path, readers, cache)
        hashes = [(r["prompt_sha256"], r["token_sha256"], r["text_sha256"], r["logits_sha256"]) for r in requests]
        if reference is not None and (config, hashes) != reference:
            raise ValueError(f"Server, settings or output mismatch in {name}")
        reference = config, hashes
        for key, data in (("requests", requests), ("summary", rows)):
            results[key].extend(dict(run=name, readers=readers, cache_mib=cache, **row) for row in data)
    if args.suite:
        for key, data in results.items():
            write_csv(args.root / f"demand-{key}.csv", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=pricing.bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, default=pricing.bench.ROOT / "target/n1x/ds4-server.exe")
    parser.add_argument("--cache-mib", type=int, choices=(0, 4), default=0)
    parser.add_argument("--readers", type=int, choices=(4, 8), default=4)
    parser.add_argument("--suite", action="store_true", help="Run the cache and reader comparisons in fixed order")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    pricing.bench.SERVER = args.server.resolve()
    run(args)


if __name__ == "__main__":
    main()
