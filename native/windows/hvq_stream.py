"""Client-visible OpenAI streaming gaps and tool-call integrity on the N1X."""

import argparse
from functools import partial
import hashlib
import json
from math import ceil
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

import hvq_benchmark as bench
from hvq_benchmark_report import power_samples, write_csv
from hvq_graph_disconnect import CHECK, COUNT, LIMIT
from hvq_serving import cases, ledger
from hvq_session import tool


PAYLOAD = " ".join(f"item{i:02d}" for i in range(40))
PROMPT = f"Call save_note exactly once with this exact text, preserving all spaces. No explanation.\n{PAYLOAD}"
TOOLS = [tool("save_note", "Save the supplied text unmodified.", "text")]
SETTINGS = dict(DS41_N1X_ASYNC="1", DS41_N1X_READERS="4", DS41_N1X_GRAPH_REUSE="1",
                DS41_N1X_PREFETCH="1", DS41_N1X_SUFFIX="1", DS41_N1X_VQ_STAGE="1",
                DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1", DS41_N1X_PACK_Q="1")


def cuts(total):
    # Probe both sides of the last text, parameter and invocation boundaries.
    return [("mid", total // 2), *((f"minus-{n}", total - n) for n in (13, 12, 8, 5, 4, 3))]


def capture(endpoint, record, *, path):
    def send(case, prompt, limit, *, stream=True, reasoning=False):
        body = dict(model=bench.MODEL, messages=[dict(role="user", content=prompt)],
                    temperature=0, max_tokens=limit, stream=stream,
                    reasoning_effort="high" if reasoning else "none")
        if prompt == PROMPT:
            body["tools"] = TOOLS
        if stream:
            body["stream_options"] = {"include_usage": True}
        req = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        events = []
        start = time.perf_counter_ns()

        def ms():
            return round((time.perf_counter_ns() - start) / 1e6, 3)

        with urlopen(req, timeout=180) as response:
            if stream:
                # Timestamp complete SSE events at the blank line. Keep the
                # raw frames in memory until the socket closes.
                lines = []
                fragments = 0
                for raw in response:
                    if raw.rstrip(b"\r\n"):
                        lines.append(raw)
                        continue
                    if not lines:
                        continue
                    at = ms()
                    frame = b"".join(lines).decode().rstrip("\r\n")
                    events.append((at, frame))
                    lines.clear()
                    if case == "disconnect" and frame.startswith("data:") and frame != "data: [DONE]":
                        for choice in json.loads(frame[5:]).get("choices", []):
                            for call in choice["delta"].get("tool_calls", []):
                                fragments += bool(call["function"].get("arguments"))
                        if fragments >= 8:
                            break
                if lines:
                    raise ValueError(f"Incomplete SSE frame in {case}")
            else:
                reply = response.read()
                events.append((ms(), reply.decode()))
        wall = ms()
        (path / f"{case}.json").write_text(json.dumps(events), encoding="utf8")
        record(case=case, stream=stream, limit=limit, wall_ms=wall, frames=len(events))
        if not stream:
            return json.loads(reply)["usage"]["completion_tokens"]

    send("warmup", CHECK, 24, stream=False)
    send("text", COUNT, LIMIT)
    total = send("whole", PROMPT, 256, stream=False)
    send("call", PROMPT, 256)
    for name, limit in cuts(total):
        send(name + "-whole", PROMPT, limit, stream=False)
        send(name, PROMPT, limit)
    send("disconnect", PROMPT, 256)
    send("after", COUNT, LIMIT)
    send("reason", next(cases())[1], 256, reasoning=True)
    send("recall", ledger(), 16)


def gaps(times):
    values = sorted(b - a for a, b in zip(times, times[1:]))
    return {
        "deltas": len(times),
        "first_ms": times[0] if times else None,
        "last_ms": times[-1] if times else None,
        **{f"p{q}_ms": round(values[ceil(q * len(values) / 100) - 1], 3) if values else None
           for q in (50, 95, 99, 100)},
        **{f"over_{ms}": sum(round(g, 3) > ms for g in values) for ms in (100, 200, 500)},
    }


def decode(frames, interrupted=False):
    """Read the single-choice, single-call protocol used by this probe."""
    times = {k: [] for k in ("text", "reasoning", "name", "arguments", "heartbeat")}
    message = {"content": "", "reasoning_content": ""}
    calls = []
    usage = finish = finish_ms = done = None
    for at, frame in frames:
        if done is not None:
            raise ValueError("Unexpected data after DONE")
        if frame.startswith(":"):
            times["heartbeat"].append(at)
            continue
        if frame.startswith("event: error"):
            raise ValueError(f"Server stream error: {frame}")
        if not frame.startswith("data:"):
            raise ValueError("Expected an SSE data event or heartbeat")
        data = frame[5:].strip()
        if data == "[DONE]":
            done = at
            continue
        event = json.loads(data)
        if "error" in event or event["model"] != bench.MODEL or usage is not None:
            raise ValueError("Invalid server event")
        if not event["choices"]:
            usage = event["usage"]
            continue
        choice, = event["choices"]
        if choice["index"] != 0 or finish is not None:
            raise ValueError("Unexpected choice after finish or wrong index")
        delta = choice["delta"]
        for key, label in (("content", "text"), ("reasoning_content", "reasoning")):
            if delta.get(key):
                message[key] += delta[key]
                times[label].append(at)
        for call in delta.get("tool_calls", []):
            if call["index"] != 0:
                raise ValueError("Unexpected call index")
            if "id" in call:
                if calls or not call["id"] or call["type"] != "function":
                    raise ValueError("Invalid tool header")
                calls.append(dict(id=call["id"], type="function", function=dict(name="", arguments="")))
            for key in ("name", "arguments"):
                if value := call["function"].get(key):
                    calls[0]["function"][key] += value
                    times[key].append(at)
        if finish := choice["finish_reason"]:
            finish_ms = at
    if interrupted:
        if done or finish or usage or len(times["arguments"]) != 8:
            raise ValueError("Expected an interrupted tool call")
    elif done is None or not usage or not finish:
        raise ValueError("Incomplete stream")
    message["tool_calls"] = calls
    return message, finish, usage, times, finish_ms


def check_call(message, finish):
    calls = message.get("tool_calls") or []
    if not calls:
        if finish == "tool_calls":
            raise ValueError("Missing tool call")
        return None
    call, = calls
    fn = call["function"]
    if call["type"] != "function" or not call["id"] or fn["name"] != "save_note":
        raise ValueError("Incorrect tool identity")
    try:
        args = json.loads(fn["arguments"])
    except json.JSONDecodeError:
        expected = json.dumps({"text": PAYLOAD}, separators=(",", ":"))
        if finish in (None, "length") and fn["arguments"] and expected.startswith(fn["arguments"]):
            return "partial"
        raise
    if args != {"text": PAYLOAD} or finish not in ("tool_calls", "length"):
        raise ValueError("Incorrect tool arguments or finish")
    return "complete" if finish == "tool_calls" else "withheld"


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def report(path):
    meta = json.loads((path / "meta.json").read_text())
    settings = meta["settings"]
    if (meta["action"] != "stream" or "--no-kv-reuse" not in meta["command"]
            or settings["DS4_DS41_VQ_FP8"] != "0" or settings["DS41_N1X_CHUNK"] != "2048"
            or any(settings.get(k) != v for k, v in SETTINGS.items())):
        raise ValueError("Incorrect stream configuration")
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    log = (path / "server.log").read_text(errors="replace")
    parts = log.split("engram rows: open cached")[1:]
    if (events[0]["case"] != "ready" or events[-1]["case"] != "complete" or events[-1]["failed_cycles"]
            or "capture failed" in log or "tool-error continuation appended" in log
            or not power_samples(path, meta, events[-1]["elapsed"])):
        raise ValueError("Incomplete run or unexpected recovery")
    rows, channels = {}, []
    tokens = {}
    for request, part in zip(events[1:-1], parts, strict=True):
        case = request["case"]
        frames = json.loads((path / f"{case}.json").read_text())
        if (len(frames) != request["frames"] or any(a[0] > b[0] for a, b in zip(frames, frames[1:]))
                or not 0 <= frames[0][0] <= frames[-1][0] <= request["wall_ms"] or case in rows):
            raise ValueError(f"Incorrect timestamps or duplicate case in {case}")
        stream = request["stream"]
        if stream:
            try:
                message, finish, usage, times, finish_ms = decode(frames, case == "disconnect")
            except ValueError as exc:
                raise ValueError(f"{case}: {exc}") from exc
            generated = sorted(t for k, seq in times.items() if k != "heartbeat" for t in seq)
            for channel, seq in {"all": generated, **times}.items():
                if seq:
                    channels.append(dict(case=case, channel=channel, **gaps(seq)))
            first = generated[0]
            text = times["text"][0] if times["text"] else None
            beats = len(times["heartbeat"])
        else:
            body = json.loads(frames[0][1])
            choice, = body["choices"]
            if body["model"] != bench.MODEL:
                raise ValueError("Wrong model")
            message, finish, usage = choice["message"], choice["finish_reason"], body["usage"]
            first = finish_ms = frames[0][0]
            text = first if message.get("content") else None
            beats = 0
        state = check_call(message, finish)
        ids = re.findall(r"\[emit\] \d+ (\d+)", part)
        prompt = re.findall(r"\[ptok\] \d+ (\d+)", part)
        # The hVQ trace includes EOS (id 1). Usage counts the preceding tokens.
        output = len(ids) - int(finish == "stop" and ids[-1:] == ["1"])
        if not ids or not prompt or (case != "disconnect" and (
                usage["completion_tokens"] != output or usage["prompt_tokens"] != len(prompt)
                or usage["prompt_tokens_details"]["cached_tokens"] or len(ids) > request["limit"])):
            raise ValueError(f"Usage or trace mismatch in {case}")
        tokens[case] = ids
        content = message.get("content") or ""
        if case in ("text", "after") and (finish != "length" or len(ids) != LIMIT
                or content != "".join(f"{i}\n" for i in range(1, LIMIT // 2 + 1))):
            raise ValueError(f"Incorrect counting sequence in {case}")
        if case == "reason" and (not message["reasoning_content"] or content.strip() != next(cases())[2]
                                 or finish != "stop"):
            raise ValueError("Incorrect reasoning response")
        if case == "recall" and (len(prompt) != 24027 or content.strip() != "72519" or finish != "stop" or not beats):
            raise ValueError("Long prefill or heartbeat check failed")
        rows[case] = dict(case=case, stream=int(stream), limit=request["limit"], prompt=len(prompt), emitted=len(ids),
                          output=output if usage else None,
                          finish=finish, tool=state, heartbeats=beats, first_ms=first, text_ms=text,
                          finish_ms=finish_ms, usable_call_ms=finish_ms if state == "complete" else None,
                          wall_ms=request["wall_ms"], prompt_sha256=digest(prompt), token_sha256=digest(ids))
    full = tokens["whole"]
    expected = ["warmup", "text", "whole", "call"]
    for name, limit in [("call", 256), *cuts(len(full))]:
        whole = "whole" if name == "call" else name + "-whole"
        if name != "call":
            expected.extend([whole, name])
        a, b = rows[whole], rows[name]
        if (a["stream"] or not b["stream"] or a["limit"] != limit or b["limit"] != limit
                or not a["prompt_sha256"] == b["prompt_sha256"] == rows["whole"]["prompt_sha256"]
                or tokens[name] != tokens[whole]
                or tokens[name] != full[:limit] or a["finish"] != b["finish"]):
            raise ValueError(f"Whole/stream mismatch in {name}")
        if b["finish"] == "length":
            if name == "call" or a["tool"] or b["tool"] not in ("partial", "withheld"):
                raise ValueError(f"Unexpected partial call in {name}")
        elif b["finish"] != "tool_calls" or name == "mid":
            raise ValueError(f"Unexpected tool completion in {name}")
    if (list(rows) != expected + ["disconnect", "after", "reason", "recall"]
            or rows["disconnect"]["prompt_sha256"] != rows["whole"]["prompt_sha256"]
            or rows["disconnect"]["tool"] != "partial" or not 0 < len(tokens["disconnect"]) < len(full)
            or tokens["disconnect"] != full[:len(tokens["disconnect"])] or tokens["after"] != tokens["text"]
            or rows["after"]["prompt_sha256"] != rows["text"]["prompt_sha256"]):
        raise ValueError("Interrupted generation or subsequent text changed")
    write_csv(path / "stream.csv", list(rows.values())[1:])
    write_csv(path / "stream-gaps.csv", channels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        bench.SERVER = args.server.resolve()
        args.minutes, args.action, args.chunk = 0, "stream", 2048
        bench.run(args, workload=partial(capture, path=args.output), trace=True,
                  overrides=SETTINGS, track_power=True, no_kv_reuse=True)
    report(args.output)


if __name__ == "__main__":
    main()
