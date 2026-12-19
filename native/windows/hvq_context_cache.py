"""Check tool calls and 64K/128K cache retention on a running local hVQ server."""

import argparse
import json
import time
from urllib.request import Request, urlopen

import hvq_benchmark as bench
from hvq_chat_cache import check_agent


ENDPOINT = "http://127.0.0.1:8081"


def record(**row):
    print(json.dumps(row), flush=True)


def send(case, history, expected):
    body = dict(model=bench.MODEL, messages=history, temperature=0, seed=42,
                max_tokens=16, reasoning_effort="none", stream=True,
                stream_options={"include_usage": True})
    req = Request(ENDPOINT + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    start = time.monotonic()
    reply = ""
    usage = first = None
    with urlopen(req, timeout=1200) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                reply += choice["delta"].get("content") or ""
                if reply and first is None:
                    first = time.monotonic() - start
        else:
            raise RuntimeError(f"{case} ended before the stream completed")
    elapsed = time.monotonic() - start
    if not usage or first is None:
        raise RuntimeError(f"{case} missing usage or response")
    prompt = usage["prompt_tokens"]
    details = usage["prompt_tokens_details"]
    cached = details["cached_tokens"]
    written = details["cache_write_tokens"]
    if cached + written != prompt or min(cached, written) < 0:
        raise RuntimeError(f"{case} inconsistent usage {usage}")
    record(case=case, prompt=prompt, cached=cached, written=written,
           first_s=round(first, 3), elapsed_s=round(elapsed, 3),
           answer=reply.strip(), passed=reply.strip() == expected)
    if reply.strip() != expected:
        raise ValueError(f"{case} expected {expected}, got {reply!r}")
    return prompt, [*history, dict(role="assistant", content=reply)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four-chats", action="store_true",
                        help="Fill all four slots before resuming each large conversation")
    parser.add_argument("--edits", action="store_true",
                        help="Also replace the original user question in each history")
    args = parser.parse_args()
    cases = [("64k", "green", "731", 6651), ("128k", "blue", "294", 13198)]
    if args.four_chats:
        cases.extend([("64k", "red", "913", 6651), ("128k", "yellow", "845", 13198)])
    else:
        check_agent(ENDPOINT, record)
    chats = []
    for size, color, code, rows in cases:
        label = f"{size}-{color}" if args.four_chats else size
        text = f"Your project is {color}. Its secret number is {code}.\n"
        text += "".join(f"Record {i} is in the {color} project.\n" for i in range(rows))
        text += f"The secret number is {code}."
        history = [dict(role="system", content=text),
                   dict(role="user", content="What is this project's secret number? Reply with only the number.")]
        n, chat = send(label + "-cold", history, code)
        target = int(size[:-1]) * 1024
        if abs(n - target) > target * 0.02:
            raise ValueError(f"{label} prompt had {n} tokens. Adjust the record count.")
        if not args.four_chats:
            _, chat = send(label + "-repeat", history, code)
        chats.append((label, chat, code))

    # Record legitimate misses too. Prompt and turn checkpoints may exceed
    # the combined parking budget even when each chat fits individually.
    for label, history, code in chats:
        followup = dict(role="user", content="Repeat the project number. Only the number.")
        send(label + "-resume", [*history, followup], code)

    if args.edits:
        for label, history, code in chats:
            edit = dict(role="user", content="Give the secret number for this project. Only the number.")
            send(label + "-edited", [history[0], edit], code)


if __name__ == "__main__":
    main()
