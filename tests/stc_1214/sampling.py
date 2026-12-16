"""Paired effort-90 1214 sampling check. No tool or model output is executed."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8081/v1"
MODEL = "DeepSeek-V4.1-Flash-1214-STC2-2.19"
LIMIT = 384
RETRY_LIMIT = 1024
RUST_QUESTION = (
    'For each JSON value in ["max","xhigh",90,"90",0,"none"], call Effort::parse '
    "directly and then Effort::value on success. Use null for errors. "
    "Return only the resulting JSON array, in that order."
)
TOOL = {
    "type": "function",
    "function": {
        "name": "get_stock",
        "description": "Look up one warehouse and item.",
        "parameters": {
            "type": "object",
            "properties": {"warehouse": {"type": "string"}, "sku": {"type": "integer"}},
            "required": ["warehouse", "sku"],
            "additionalProperties": False,
        },
    },
}


def prompts():
    yield "schedule", (
        "A build starts at minute zero and takes 7 minutes. Two independent test "
        "suites start after the build and take 9 and 12 minutes. Packaging starts "
        "after the shorter suite and takes 5 minutes. Deployment takes 4 minutes "
        "after both suites and packaging finish. With no resource limits, at what "
        "minute is deployment complete? Reply with only the integer."
    )
    yield "parallel", (
        "Call get_stock twice in parallel in this turn. Look up SKU 407 at warehouse "
        "North and SKU 704 at warehouse South. Use one call per lookup and no prose."
    )
    root = Path(__file__).resolve().parents[2] / "native/windows/stc"
    source = "\n".join((root / f).read_text(encoding="utf8")
                       for f in ("inputs.rs", "engram.rs", "tools.rs", "server.rs"))
    yield "rust", f"Review this Rust source.\n{source}\n{RUST_QUESTION}"


def score(task, choice):
    msg = choice["message"]
    text = (msg.get("content") or "").strip()
    calls = msg.get("tool_calls") or []
    finish = choice["finish_reason"]
    complete = finish in ("stop", "tool_calls") and bool(text or calls)
    valid = None
    if task == "parallel":
        args = []
        ids = set()
        for call in calls:
            fn = call.get("function", {})
            try:
                obj = json.loads(fn["arguments"])
            except (KeyError, TypeError, ValueError):
                continue
            if (call.get("type") == "function" and fn.get("name") == "get_stock"
                    and isinstance(obj, dict) and set(obj) == {"warehouse", "sku"}
                    and isinstance(obj["warehouse"], str) and type(obj["sku"]) is int):
                args.append((obj["warehouse"], obj["sku"]))
            if isinstance(call.get("id"), str) and call["id"]:
                ids.add(call["id"])
        valid = bool(calls) and len(args) == len(calls)
        ok = (valid and not text and finish == "tool_calls" and len(ids) == 2
              and sorted(args) == [("North", 407), ("South", 704)])
    elif task == "schedule":
        ok = finish == "stop" and text == "25" and not calls
    else:
        try:
            result = json.loads(text)
        except ValueError:
            result = None
        ok = (finish == "stop" and not calls
              and result == [100, 75, 90, None, None, "none"])
    return dict(completed=complete, valid_args=valid, success=ok,
                truncated=finish == "length", finish=finish, answer=text, calls=calls)


def payload(task, prompt, seed, top_p, limit):
    body = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                reasoning_effort=90, temperature=1.0, top_p=top_p, seed=seed,
                max_completion_tokens=limit)
    if task == "parallel":
        body["tools"] = [TOOL]
    return body


def run(task, prompt, seed, top_p, limit):
    body = payload(task, prompt, seed, top_p, limit)
    request = Request(BASE + "/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    record = dict(task=task, seed=seed, top_p=top_p, limit=limit, model=MODEL,
                  temperature=1.0, effort=90, started=time.time(),
                  prompt_hash=hashlib.sha256(prompt.encode()).hexdigest())
    started = time.monotonic()
    try:
        with urlopen(request, timeout=1200) as response:
            data = json.load(response)
    except HTTPError as error:
        if error.code != 502:
            raise
        record.update(completed=False, valid_args=False, success=False,
                      truncated=False, finish="invalid_tool_call")
    else:
        if data["model"] != MODEL:
            raise RuntimeError("Unexpected response model")
        record.update(score(task, data["choices"][0]), usage=data["usage"])
    record["seconds"] = round(time.monotonic() - started, 3)
    return record


def summarize(rows):
    groups = {0.95: [], 1.0: []}
    seen = {}
    for row in rows:
        if row["limit"] == 1:
            continue
        key = row["task"], row["seed"]
        meta = tuple(row[k] for k in ("model", "temperature", "effort", "limit", "prompt_hash"))
        if seen.setdefault(key, meta) != meta:
            raise ValueError(f"unmatched configuration for {key}")
        groups[row["top_p"]].append(row)
    if not seen:
        raise ValueError("no scored requests")
    for top_p, group in groups.items():
        pairs = {(row["task"], row["seed"]) for row in group}
        if pairs != seen.keys() or len(group) != len(pairs):
            raise ValueError("incomplete or duplicate pairs")
        tools = [r for r in group if r["task"] == "parallel"]
        print(json.dumps(dict(
            top_p=top_p, requests=len(group),
            completed=sum(r["completed"] for r in group),
            success=sum(r["success"] for r in group),
            truncated=sum(r["truncated"] for r in group),
            tool_requests=len(tools),
            valid_arguments=sum(r["valid_args"] is True for r in tools),
            seconds=round(sum(r["seconds"] for r in group), 3),
        )))


def paired(limit):
    return [(0, 0.95, 1), (17, 0.95, limit), (17, 1.0, limit),
            (42, 1.0, limit), (42, 0.95, limit)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summary", action="store_true", help="score an existing file offline")
    action.add_argument("--retry-truncated", type=Path, metavar="ORIGINAL",
                        help="retry capped replies separately, excluding warmups")
    args = parser.parse_args()
    if args.summary:
        with args.output.open(encoding="utf8") as src:
            summarize(json.loads(line) for line in src)
        return
    with urlopen(BASE + "/models", timeout=10) as response:
        model = json.load(response)["data"][0]
    if model["id"] != MODEL or model["draft_tokens"] != 3:
        raise RuntimeError("Expected 1214 STC2 2.19 with three drafts")
    retries = None
    if args.retry_truncated:
        with args.retry_truncated.open(encoding="utf8") as src:
            retries = [row for row in map(json.loads, src)
                       if row["limit"] == LIMIT and row["truncated"]]
    with args.output.open("x", encoding="utf8") as out:
        for task, prompt in prompts():
            # Prime identical prompt rows before both arms. Count only full requests.
            schedule = paired(LIMIT)
            if retries is not None:
                schedule = []
                for old in retries:
                    if old["task"] != task:
                        continue
                    if old["prompt_hash"] != hashlib.sha256(prompt.encode()).hexdigest():
                        raise ValueError("fixture changed since the capped run")
                    schedule.append((old["seed"], old["top_p"], RETRY_LIMIT))
            for seed, top_p, limit in schedule:
                row = run(task, prompt, seed, top_p, limit)
                print(json.dumps(row), file=out, flush=True)
                print(task, seed, top_p, row["finish"], row["success"], row["seconds"],
                      row.get("usage", {}).get("completion_tokens"), flush=True)


if __name__ == "__main__":
    main()
