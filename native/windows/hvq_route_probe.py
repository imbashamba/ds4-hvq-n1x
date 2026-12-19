"""Capture 1214 hVQ main-model routes on a serial Windows diagnostic server."""

import argparse
import hashlib
import time
import json
from pathlib import Path
from urllib.request import Request, urlopen

import hvq_benchmark as bench
from hvq_chat_cache import check_agent


def workload(endpoint, record, *, varied=False):
    def ask(name, history, question, limit=192):
        messages = [*history, dict(role="user", content=question)]
        body = dict(model=bench.MODEL, messages=messages, temperature=0.7, seed=42,
                    max_tokens=limit, reasoning_effort="none", stream=False)
        request = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=600) as response:
            result = json.load(response)
        usage = result["usage"]
        answer = result["choices"][0]["message"]
        record(case=name, prompt=usage["prompt_tokens"],
               cached=usage["prompt_tokens_details"]["cached_tokens"],
               generated=usage["completion_tokens"],
               answer_sha256=hashlib.sha256(answer["content"].encode()).hexdigest())
        return [*messages, answer]

    def source(path, count):
        return (bench.ROOT / path).read_text(encoding="utf8")[:count]

    # Separate calibration sources from the held-out files. Interleave
    # follow-ups to include cache hits and switches between long histories.
    ask("train-guide", [], "Summarize the following configuration settings for a new user. "
        "Include commands and tradeoffs.\n" + source("native/windows/hvq-settings.md", 13500))
    ask("train-code", [], "Review this Python file. Give a detailed list of missing tests.\n"
        + source("native/windows/hvq_benchmark.py", 12800))
    if varied:
        # Interleave domains so a single aggregate cannot hide a weak workload.
        questions = [
            ("json-a", "Emit only a JSON array of 25 fictional devices with id, room, online, and watts fields."),
            ("math-a", "Explain two different proofs of the sum of the first n squares in detail. Use LaTeX."),
            ("language-a", "用中文写一个关于机器人修理旧钟表的故事，分成五段，加入对话和具体细节。"),
            ("json-b", "Output 30 JSON lines. Each is a unique event with an ISO date, event name, and tags."),
            ("math-b", "Derive the expected number of throws until two consecutive sixes. Show a recurrence and check it."),
            ("language-b", "En español, describe paso a paso cómo diseñar y mantener un jardín comunitario urbano."),
        ]
        for case, question in questions:
            ask(case, [], question, 256)
        rows = "".join(f"Ticket {i}: module {i % 57}, patch {i % 103}, build {i + 20}.\n" for i in range(1100))
        history = ask("ledger", [], "Review this build ledger.\n" + rows +
                      "List the module, patch and build for every 100th ticket and explain the pattern.", 256)
        ask("ledger-return", history, "Write a Python validator for this ledger with tests.", 256)
        # Multi-call loop. Return only synthetic results, never execute model output.
        tools = [dict(type="function", function=dict(
            name="lookup", description="Retrieve a build status by ID.",
            parameters=dict(type="object", properties={"id": {"type": "integer"}}, required=["id"])))]
        for run in range(2):
            history = [dict(role="user", content=f"Check each build ID from {100*run+1} to {100*run+8} "
                            "in order with lookup. One call per turn. After all eight, write a detailed build report.")]
            for turn in range(9):
                body = dict(model=bench.MODEL, messages=history, tools=tools, temperature=0, seed=42,
                            max_tokens=256, reasoning_effort="none", stream=False)
                req = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
                with urlopen(req, timeout=600) as response:
                    result = json.load(response)
                msg = result["choices"][0]["message"]
                calls = msg.get("tool_calls") or []
                usage = result["usage"]
                label = "lookup" if calls else "report"
                record(case=f"{label}-{run}-{turn}", prompt=usage["prompt_tokens"],
                       cached=usage["prompt_tokens_details"]["cached_tokens"],
                       generated=usage["completion_tokens"], calls=len(calls))
                if not calls:
                    break
                history.append(msg)
                for call in calls:
                    if call["function"]["name"] != "lookup":
                        raise ValueError("Unknown tool")
                    build = int(json.loads(call["function"]["arguments"])["id"])
                    history.append(dict(role="tool", tool_call_id=call["id"],
                                        content=json.dumps(dict(build=build, status="pass" if build % 3 else "fail",
                                                                tests=300+turn))))
        return
    guide = ask("guide", [], "Draft a tutorial for running inference from these notes. "
                "Include five troubleshooting scenarios.\n" + source("README.md", 32000), 320)
    code = ask("code", [], "Review this Rust code for error handling. "
               "Explain each issue and suggest unit tests.\n"
               + source("crates/ds4-server/src/bin/ds4-server-rs.rs", 34500), 320)
    ask("guide-return", guide, "Turn that tutorial into a concise PowerShell runbook.", 256)
    ask("code-return", code, "Write complete Rust tests for two of those edge cases.", 256)
    check_agent(endpoint, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--control", action="store_true", help="Run without the route probe")
    parser.add_argument("--fixed", action="store_true", help="Pin verification width 3 and prefill cap 2048 for output comparisons")
    parser.add_argument("--varied", action="store_true", help="Run JSON, math, language, long-context and tool loops")
    parser.add_argument("--reclaim-mib", type=int, help="Experimental -ExpertPager build only. Zero measures split cost.")
    parser.add_argument("--pager-layers", type=int, default=4)
    parser.add_argument("--vmm-layers", type=int,
                        help="Map this many layers with VMM. Extra layers remain fully backed.")
    parser.add_argument("--split-layers", type=int,
                        help="Split after these routers, including fully resident layers.")
    parser.add_argument("--reserve-mib", type=int, default=0,
                        help="Common default for the GPU and Windows reserves, in MiB")
    parser.add_argument("--gpu-reserve-mib", type=int, help="GPU headroom in MiB, zero disables")
    parser.add_argument("--ram-reserve-mib", type=int, help="Host headroom in MiB, zero disables")
    parser.add_argument("--reclaim-limit-mib", type=int, help="Emergency maximum, defaults to initial reclaim")
    parser.add_argument("--pressure-smoke", action="store_true",
                        help="Check two interleaved chats with an idle interval, then stop")
    parser.add_argument("--pager-overlap", action="store_true",
                        help="Overlap each GGUF read with its VMM mapping in the experimental pager")
    args = parser.parse_args()
    if args.reclaim_mib is not None and (not args.control or not args.fixed or
            not 2 <= args.pager_layers <= 15 or not 0 <= args.reclaim_mib <= (args.pager_layers-1)*1024):
        parser.error("Use --fixed --control, 2..15 layers and 0..1024 MiB per layer after the first")
    if args.reserve_mib and (not args.reclaim_mib or not 0 < args.reserve_mib <= 16384):
        parser.error("--reserve-mib needs a positive reclaim budget and a 1..16384 MiB reserve")
    overrides = {}
    for name, value, maximum in (("GPU_RESERVE", args.gpu_reserve_mib, 16384),
                                 ("RAM_RESERVE", args.ram_reserve_mib, 32768),
                                 ("RECLAIM_LIMIT", args.reclaim_limit_mib, (args.pager_layers-1)*1024)):
        if value is None:
            continue
        if not args.reclaim_mib or not 0 <= value <= maximum:
            parser.error(f"{name} requires positive initial reclaim and a value from 0 to {maximum} MiB")
        overrides[f"DS41_N1X_{name}_MIB"] = str(value)
    if args.reclaim_limit_mib is not None and args.reclaim_limit_mib < args.reclaim_mib:
        parser.error("Reclaim limit must cover the initial reclaim")
    gpu = args.gpu_reserve_mib if args.gpu_reserve_mib is not None else args.reserve_mib
    ram = args.ram_reserve_mib if args.ram_reserve_mib is not None else args.reserve_mib
    if args.pressure_smoke and (args.varied or not (gpu or ram)):
        parser.error("--pressure-smoke needs an active reserve and excludes --varied")
    layout = args.split_layers is not None or args.vmm_layers is not None
    if layout:
        paged = args.pager_layers if args.reclaim_mib else 0
        mapped = args.vmm_layers if args.vmm_layers is not None else paged
        splits = args.split_layers if args.split_layers is not None else args.pager_layers
        if (args.reclaim_mib is None or not args.pager_layers <= splits <= 15 or
                not paged <= mapped <= splits):
            parser.error("Use --reclaim-mib and paged <= VMM <= split layers (maximum 15)")
        overrides.update(DS41_N1X_VMM_LAYERS=str(mapped), DS41_N1X_SPLIT_LAYERS=str(splits))
    bench.SERVER = args.server.resolve()
    if layout and b"DS41_N1X_VMM_LAYERS" not in bench.SERVER.read_bytes():
        parser.error("Rebuild the isolated pager with independent VMM and split controls")
    if (overrides or args.pressure_smoke) and b"DS41_N1X_RECLAIM_LIMIT_MIB" not in bench.SERVER.read_bytes():
        parser.error("Rebuild the isolated pager with budget monitor support")
    if args.reclaim_mib is not None and b"DS41_N1X_RECLAIM_MIB" not in bench.SERVER.read_bytes():
        parser.error("Build the isolated server with -ExpertPager first")
    if args.pager_overlap and (not args.reclaim_mib or b"DS41_N1X_PAGER_OVERLAP" not in bench.SERVER.read_bytes()):
        parser.error("--pager-overlap requires a positive reclaim budget and an overlap-capable pager")
    settings = json.loads((bench.ROOT / "docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/windows-settings.json").read_text())
    settings.update(DS41_N1X_GRAPH_IDLE_SEC="60", DS41_N1X_Q4K_PIPE="1",
                    DS41_N1X_FP8_PAIR="1", DS41_N1X_ADAPTIVE="1",
                    DS41_N1X_CHAT_CACHE="1", DS41_N1X_CHAT_SLOTS="4",
                    DS41_N1X_PREFIX="tail", DS41_N1X_CHUNK="auto")
    if args.reclaim_mib is not None:
        settings.update(overrides)
        settings["DS41_N1X_RECLAIM_MIB"] = str(args.reclaim_mib)
        settings["DS41_N1X_PAGER_LAYERS"] = str(args.pager_layers)
        settings["DS41_N1X_RESERVE_MIB"] = str(args.reserve_mib)
        settings["DS41_N1X_PAGER_OVERLAP"] = str(int(args.pager_overlap))
    trace = args.output.resolve() / "routes.bin"
    if not args.control:
        settings["DS41_N1X_ROUTES"] = str(trace)
    args.port, args.action, args.chunk, args.minutes = 8081, "routes", 2048, 0
    if args.fixed:
        settings["DS41_N1X_CHUNK"] = "2048"
    def run_cases(endpoint, record):
        if args.pressure_smoke:
            def note(**row):
                record(**row)
                if row["case"] == "worker":
                    time.sleep(4)
            check_agent(endpoint, note)
        else:
            workload(endpoint, record, varied=args.varied)

    bench.run(args, workload=run_cases, overrides=settings, verify_width=3 if args.fixed else None)
    if layout:
        log = (args.output / "server.log").read_text(errors="replace")
        expected = f"[pager] paged={paged} mapped={mapped} splits={splits}"
        if expected not in log or log.count("[pager] layer=") != mapped:
            raise RuntimeError("Unexpected pager layout or missing VMM layers")
    if not args.control and (not trace.exists() or not trace.stat().st_size):
        raise RuntimeError("Missing trace. Build the server with DS4_N1X_ROUTE_PROBE.")


if __name__ == "__main__":
    main()
