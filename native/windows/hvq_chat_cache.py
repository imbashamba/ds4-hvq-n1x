"""Check hVQ cache reporting on streamed, interleaved OpenCode-style turns."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import hvq_benchmark as bench


def check_agent(endpoint, record):
    """Round-trip a local tool call with a separate model request as its result."""
    tools = [dict(type="function", function=dict(
        name="lookup_code", description="Ask a worker to look up the current project code.",
        parameters=dict(type="object", properties={}, required=[])))]

    def project(name, instructions):
        rows = "".join(f"Record {i} is in the {name} project.\n" for i in range(310))
        return dict(role="system", content=rows + instructions)

    def call(case, messages, expected, *, parent=False):
        body = dict(model=bench.MODEL, messages=messages, max_tokens=128,
                    temperature=0, reasoning_effort="none", stream=False)
        if parent:
            body["tools"] = tools
        req = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=600) as response:
            result = json.load(response)
        message = result["choices"][0]["message"]
        usage = result["usage"]
        n = usage["prompt_tokens"]
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        calls = message.get("tool_calls") or []
        answer = calls[0]["function"]["name"] if calls else (message.get("content") or "").strip()
        record(case=case, prompt=n, cached=hit, generated=usage["completion_tokens"],
               answer=answer, passed=answer == expected)
        if answer != expected:
            raise ValueError(f"{case}: expected {expected}, received {message!r}")
        return message, hit, n

    parent = [project("parent", "Call lookup_code once. After the tool responds, reply with only its number."),
              dict(role="user", content="Use lookup_code to get my project code. Return only the number.")]
    assistant, _, _ = call("parent-call", parent, "lookup_code", parent=True)
    tool, = assistant["tool_calls"]
    assert json.loads(tool["function"]["arguments"]) == {}
    worker = [project("worker", "The current project code is 583."),
              dict(role="user", content="What is the project code? Reply with only the number.")]
    result, _, _ = call("worker", worker, "583")
    response = dict(role="tool", tool_call_id=tool["id"], content=result["content"])
    _, parent_hit, _ = call("parent-resume", [*parent, assistant, response], "583", parent=True)
    followup = dict(role="user", content="What is the code plus 1? Reply with only the number.")
    _, worker_hit, _ = call("worker-resume", [*worker, result, followup], "584")
    if not parent_hit or not worker_hit:
        raise RuntimeError("Expected reuse after both agent switches")



def check(endpoint, record, *, long_chat=False, slots=None, shared_prefix=False):
    def send(case, messages, answer, *, stream=True, temperature=1):
        body = dict(model=bench.MODEL, messages=messages, max_tokens=16, seed=42, top_p=0.95,
                    temperature=temperature, reasoning_effort="none", stream=stream)
        if stream:
            body["stream_options"] = {"include_usage": True}
        req = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=600) as response:
            if stream:
                frames = [line[6:].strip() for line in response if line.startswith(b"data: ")]
                assert frames.pop() == b"[DONE]"
                events = [json.loads(frame) for frame in frames]
                usage, = [event["usage"] for event in events if event.get("usage")]
                reply = "".join(c["delta"].get("content") or "" for event in events for c in event["choices"])
            else:
                result = json.load(response)
                usage = result["usage"]
                reply = result["choices"][0]["message"]["content"]
        n = usage["prompt_tokens"]
        details = usage["prompt_tokens_details"]
        hit = details["cached_tokens"]
        assert hit + details["cache_write_tokens"] == n
        record(case=case, prompt=n, cached=hit, answer=reply.strip(), passed=reply.strip() == answer)
        if reply.strip() != answer:
            raise ValueError(f"{case}: expected {answer}, received {reply!r}")
        return hit, n, [*messages, dict(role="assistant", content=reply)]

    def question(text):
        return dict(role="user", content=text + " Respond with only the number.")

    def context(label, value, rows):
        text = f"Your project is {label}. Its secret number is {value}.\n"
        text += "".join(f"Record {i} is in the {label} project.\n" for i in range(rows))
        return dict(role="system", content=text + f"The secret number is {value}.")

    ask = question("What is this project's secret number?")
    if shared_prefix:
        # Two agents share instructions, then diverge near the end of A.
        # B may read A's edit checkpoint, but must not take over A's history.
        common = "".join(f"Record {i} is in the shared project.\n" for i in range(520))
        extra = "".join(f"Task {i} belongs to the second worker.\n" for i in range(320))
        returns = []
        for label, suffix, answer in (("first", "", "731"), ("second", extra, "294")):
            system = dict(role="system", content=common + suffix + f"The secret number is {answer}.")
            hit, n, history = send(label, [system, ask], answer)
            if returns and not 0 < hit < returns[0][2]:
                raise RuntimeError("Expected the second worker to reuse a partial prefix")
            returns.append((label, answer, n, history))
        lost = []
        for label, answer, n, history in returns:
            hit, _, _ = send(label + "-resume", [*history, ask], answer)
            if hit < n:
                lost.append(label)
        if lost:
            raise RuntimeError(f"Lost shared-prefix histories: {lost}")
        return

    if slots:
        # A cyclic sweep thrashes a two-chat cache. A fifth long prompt
        # should displace A only, even if B is visited before A returns.
        histories = []
        sizes = (1800, 3720, 11400, 4700) if long_chat else (520, 310, 410, 610)
        for label, value, rows in zip(("green", "blue", "yellow", "red"),
                                      (731, 294, 845, 913), sizes):
            messages = [context(label, value, rows), ask]
            _, n, history = send(label, messages, str(value), temperature=0)
            histories.append((label, str(value), n, [*history, ask]))
        expected = slots == 4
        for label, answer, n, followup in histories:
            hit, _, _ = send(label + "-return", followup, answer, temperature=0)
            if not long_chat and (hit >= n) != expected:
                raise RuntimeError(f"{slots} slots, {label} reused {hit} tokens")
        # Large histories may legitimately exceed the adaptive allowance.
        # Measure their hit counts without requiring all four to fit.
        if long_chat:
            return
        send("fifth", [context("purple", 657, 370), ask], "657", temperature=0)
        for i in (1, 0):
            label, answer, _, followup = histories[i]
            hit, n, _ = send(label + "-after-fifth", followup, answer, temperature=0)
            if hit != (n if expected and i == 1 else 0):
                raise RuntimeError(f"Unexpected eviction order with {slots} slots")
        return

    a = context("green", 731, 520)
    b = context("blue", 294, 310)
    _, n_a, chat_a = send("a", [a, ask], "731")
    send("unrelated", [question("What is 2 + 2?")], "4")
    _, n_b, chat_b = send("b", [b, ask], "294")
    h_a, _, _ = send("a-return", [*chat_a, ask], "731")
    h_b, _, _ = send("b-return", [*chat_b, ask], "294", stream=False)
    edit_a, size_a, _ = send("a-edited", [a, question("What is 7 + 2?")], "9", temperature=0)
    edit_b, size_b, _ = send("b-edited", [b, question("What is 5 + 3?")], "8",
                             temperature=0, stream=False)
    c = context("yellow", 845, 520)
    send("c", [c, question("What is 3 + 3?")], "6", temperature=0)
    h_edit, n_edit, _ = send("c-edited", [c, ask], "845", temperature=0)
    h_exact, _, _ = send("c-exact", [c, ask], "845", temperature=0)
    h_sampled, _, _ = send("c-sampled", [c, ask], "845")
    h_miss, _, _ = send("c-changed", [context("yellow", 352, 520), ask], "352", temperature=0)
    assert h_exact == n_edit and h_miss == 0 and h_sampled == h_edit
    if long_chat:
        first = context("red", 913, 10500)
        _, length, history = send("large", [first, ask], "913")
        send("small", [question("What is 5 + 5?")], "10")
        send("other", [b, ask], "294")
        restored, _, _ = send("large-return", [*history, ask], "913")
        if restored < length:
            raise RuntimeError("Long conversation was evicted")
    return (h_a >= n_a, h_b >= n_b, 0 < h_edit < n_edit,
            0 < edit_a < size_a, 0 < edit_b < size_b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--long-chat", action="store_true", help="Also exercise a 100K-token chat with caching enabled")
    parser.add_argument("--agent", action="store_true", help="Exercise a tool call with a worker chat")
    parser.add_argument("--shared-prefix", action="store_true",
                        help="Check that agents with common instructions retain independent histories")
    parser.add_argument("--shared-server", type=Path,
                        help="Also test a prior build with one shared edit checkpoint")
    parser.add_argument("--compare-slots", action="store_true",
                        help="Compare two and four slots with a cyclic agent workload")
    parser.add_argument("--large-slots", action="store_true",
                        help="Measure four histories of about 17K, 36K, 113K and 46K tokens")
    args = parser.parse_args()
    if (args.compare_slots or args.large_slots) and (args.long_chat or args.shared_server):
        parser.error("Run slot checks separately from --long-chat and --shared-server")
    if args.large_slots and args.compare_slots:
        parser.error("Choose either --large-slots or --compare-slots")

    if args.shared_prefix and (args.compare_slots or args.large_slots or args.long_chat or args.shared_server):
        parser.error("Run --shared-prefix separately from other cache comparisons")

    report = bench.ROOT / "docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18"
    settings = json.loads((report / "windows-settings.json").read_text())
    settings.update(DS41_N1X_GRAPH_IDLE_SEC="60", DS41_N1X_Q4K_PIPE="1",
                    DS41_N1X_FP8_PAIR="1", DS41_N1X_ADAPTIVE="1")
    modes = [("control", args.server)]
    if args.shared_server:
        modes.append(("shared", args.shared_server))
    modes.append(("cache", args.server))
    if args.compare_slots:
        modes = [("two", args.server), ("four", args.server)]
    if args.large_slots:
        modes = [("large", args.server)]
    if args.shared_prefix:
        modes = [("cache", args.server)]
    for name, server in modes:
        bench.SERVER = server.resolve()
        enabled = name != "control"
        params = argparse.Namespace(model_dir=args.model_dir, port=8081, action="serving",
                                    chunk=2048, minutes=0, output=args.output / name)
        settings.update(DS41_N1X_CHAT_CACHE=str(int(enabled)), DS41_N1X_PREFIX="tail" if enabled else "0")

        slots = 4 if name in ("cache", "four", "large") else 2
        settings["DS41_N1X_CHAT_SLOTS"] = str(slots)
        settings["DS41_N1X_CHUNK"] = "auto"

        def workload(endpoint, record):
            if args.shared_prefix:
                check(endpoint, record, shared_prefix=True)
            elif args.compare_slots or args.large_slots:
                check(endpoint, record, slots=slots, long_chat=args.large_slots)
            else:
                hits = check(endpoint, record, long_chat=name == "cache" and args.long_chat)
                if hits != (enabled, enabled, enabled, name == "cache", name == "cache"):
                    raise RuntimeError(f"Expected cache mode {name}, got {hits}")
            if slots == 4 and args.agent:
                check_agent(endpoint, record)

        bench.run(params, workload=workload, overrides=settings)
