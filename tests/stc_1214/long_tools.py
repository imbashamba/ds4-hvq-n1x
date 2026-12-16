"""Sample code and parallel calls on a shared long prefix. No tools execute."""
import argparse
import json
import re
import time
from pathlib import Path

import sampling
from tools import send


def bundle():
    source = Path(__file__).resolve().parents[2] / "native/windows/stc/inputs.rs"
    code = source.read_text(encoding="utf-8").split("enum Effort {", 1)[1].split("struct Inputs", 1)[0]
    lines = [f"The clerk recorded parcel {i} in bin {i % 19} and closed the ledger."
             for i in range(1048)]
    return ("Review this test bundle. Stock lookup cases are SKU 407 at North and SKU 704 at South.\n"
            + "\n".join(lines) + "\nRust source:\nenum Effort {" + code)


def requests():
    prefix = bundle()
    rust = dict(sampling.prompts())["rust"].split("For each JSON value", 1)[1]
    for seed in (17, 42):
        for task, suffix in (
            ("rust", "For each JSON value" + rust),
            ("parallel", "Call get_stock for the two stock lookup cases at the start of the bundle. "
             "Make both calls in parallel in this turn, one per case, no prose."),
        ):
            body = sampling.payload(task, prefix + suffix, seed, 0.95, sampling.RETRY_LIMIT)
            body["tools"] = [sampling.TOOL]
            yield task, body


def check(body, stream):
    body = dict(body, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    start = time.monotonic()
    msg, reason, usage = send(body)
    return dict(seconds=round(time.monotonic() - start, 3), usage=usage, stream=stream,
                message=msg, finish_reason=reason)


def stock_matches(answer):
    # Reject reversed counts even when both numbers appear.
    fields = re.findall(r"\b(?:north|south|31|82)\b", answer.lower())
    pairs = set(zip(fields, fields[1:]))
    return {("north", "31"), ("south", "82")} <= pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    failed = []
    with args.output.open("x", encoding="utf-8") as out:
        def record(task, seed, row, ok):
            print(json.dumps(dict(task=task, seed=seed, ok=ok, **row)), file=out, flush=True)
            usage = row["usage"]
            print(task, seed, ok, row["seconds"], usage["prompt_tokens"],
                  usage["prompt_tokens_details"]["cached_tokens"], usage["completion_tokens"], flush=True)
            if not ok:
                failed.append((task, seed))

        for task, body in requests():
            seed = body["seed"]
            stream = seed == 42
            result = check(body, stream)
            ok = sampling.score(task, result)["success"]
            record(task, seed, result, ok)
            if task != "parallel" or not ok:
                continue

            msg = result["message"]
            turns = [*body["messages"], msg]
            for call in reversed(msg["tool_calls"]):
                sku = json.loads(call["function"]["arguments"])["sku"]
                value = {407: 31, 704: 82}[sku]
                turns.append(dict(role="tool", tool_call_id=call["id"], content=f"Stock: {value}"))
            follow = check(dict(body, messages=turns), not stream)
            cached = follow["usage"]["prompt_tokens_details"]["cached_tokens"]
            answer = follow["message"].get("content") or ""
            ok = (follow["finish_reason"] == "stop" and cached == result["usage"]["total_tokens"]
                  and stock_matches(answer))
            record("return", seed, follow, ok)
    if failed:
        raise SystemExit(f"Failed checks {failed}")


if __name__ == "__main__":
    main()
