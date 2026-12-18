"""Replay an OpenCode coding session over HTTP using in-memory tools."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


FILE = "/workspace/pricing.py"
BEFORE = "return total > 50"
AFTER = "return total >= 50"
MIN_PROMPT = 16 * 1024


def tool(name, description, *fields):
    schema = dict(type="object", required=list(fields), additionalProperties=False,
                  properties={key: {"type": "string"} for key in fields})
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


TOOLS = [
    tool("read", "Read the full source file.", "filePath"),
    tool("edit", "Replace one exact substring. A failed edit changes nothing.",
         "filePath", "oldString", "newString"),
    tool("bash", "Run the pricing test suite.", "command"),
]


def source():
    history = "".join(
        f"# Invoice {i} was processed at store {i % 19} and archived for review.\n"
        for i in range(1100)
    )
    return history + "\ndef free_shipping(total):\n    return total > 50\n"


def print_row(**row):
    print(json.dumps(row), flush=True)


def token_digest(reply):
    ids = reply["token_ids"]
    count = reply["usage"]["completion_tokens"]
    if (not ids or len(ids) != count + int(reply["choices"][0]["finish_reason"] == "stop" and ids[-1] == 1)
            or any(type(token) is not int or not 0 <= token < 129280 for token in ids)):
        raise ValueError("Incomplete output token IDs")
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def exchange(endpoint, model, messages, case, limit=192, tools=None, *, record=print_row, token_hash=False):
    body = dict(model=model, messages=messages, temperature=0,
                reasoning_effort="none", max_tokens=limit)
    if tools:
        body["tools"] = tools
    if token_hash:
        body["return_token_ids"] = True
    request = Request(endpoint.rstrip("/") + "/v1/chat/completions",
                      json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=1800) as response:
            reply = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{case} HTTP {error.code}: {error.read().decode(errors='replace')}") from error
    wall = time.perf_counter() - start
    if reply["model"] != model:
        raise ValueError(f"Wrong server model {reply['model']}")
    choice, usage, timing = reply["choices"][0], reply["usage"], reply["timings"]
    row = dict(case=case, seconds=round(wall, 3), prompt=usage["prompt_tokens"],
               cached=usage["prompt_tokens_details"]["cached_tokens"],
               output=usage["completion_tokens"], finish=choice["finish_reason"],
               ttft_ms=timing["ttft_ms"], prefill_tok_s=timing.get("prefill_tok_s"),
               decode_tok_s=timing.get("decode_tok_s"), tok_per_step=timing.get("tok_per_step"))
    if token_hash:
        row["token_sha256"] = token_digest(reply)
    if not tools:
        answer = choice["message"]["content"]
        row["answer"] = answer if len(answer) < 64 else hashlib.sha256(answer.encode()).hexdigest()
    record(**row)
    if case == "boundary" and not row["prompt"] < MIN_PROMPT < row["prompt"] + row["output"]:
        raise ValueError("Expected decode to cross the 16K graph boundary")
    return choice


def run(endpoint, model, *, record=print_row, token_hash=False):
    def coding_record(**row):
        record(**row)
        if row["case"] != "read" and row["prompt"] < MIN_PROMPT:
            raise ValueError(f"Short coding context {row['prompt']}")

    send = partial(exchange, endpoint, model, tools=TOOLS, record=coding_record, token_hash=token_hash)
    messages = [dict(role="user", content=(
        f"Fix free_shipping in {FILE}. Orders of exactly 50 must qualify. "
        "Read the file, then edit only the return statement, then use bash to run "
        "'pytest -q'. Call one tool at a time. Retry a rejected edit. "
        "When the tests pass, reply with only the test run ID."))]
    original = source()
    current = original
    ids = set()
    for case, name in [("read", "read"), ("edit", "edit"), ("retry", "edit"), ("test", "bash")]:
        choice = send(messages, case)
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            raise ValueError(f"Expected one {name} call, got {choice}")
        call = calls[0]
        fn = call["function"]
        if fn["name"] != name or not call["id"] or call["id"] in ids:
            raise ValueError(f"Unexpected {case} call {call}")
        ids.add(call["id"])
        args = json.loads(fn["arguments"])
        # Never execute a generated command or access a client-supplied path.
        if name != "bash" and args["filePath"] != FILE:
            raise ValueError(f"Wrong file {args}")
        if case == "read":
            result = current
        elif name == "edit":
            old, new = args["oldString"], args["newString"]
            if not old or current.count(old) != 1 or current.replace(old, new) != original.replace(BEFORE, AFTER):
                raise ValueError(f"Incorrect patch {args}")
            if case == "edit":
                result = "Edit rejected. Temporary lock released. Retry the identical edit now."
            else:
                current = current.replace(old, new)
                result = "Edit applied successfully."
        else:
            if args != {"command": "pytest -q"} or current != original.replace(BEFORE, AFTER):
                raise ValueError(f"Unexpected test invocation {args}")
            result = "3 passed. Test run ID: 85371."
        messages.extend([msg, dict(role="tool", tool_call_id=call["id"], content=result)])
    choice = send(messages, "summary")
    if choice["finish_reason"] != "stop" or choice["message"]["content"].strip() != "85371":
        raise ValueError(f"Incorrect run ID {choice}")


def ask(endpoint, model, case, content, limit, expected=None, history=(), *, record=print_row):
    messages = [*history, dict(role="user", content=content)]
    choice = exchange(endpoint, model, messages, case, limit, record=record)
    answer = choice["message"]["content"].strip()
    if expected and (choice["finish_reason"] != "stop" or answer != expected):
        raise ValueError(f"Expected {expected} for {case}, got {answer!r}")
    return [*messages, choice["message"]]


def ledger(action, endpoint, model, *, record=print_row, appends=()):
    send = partial(ask, endpoint, model, record=record)
    send("warmup", "What is two plus two? Reply with just the digit.", 12, "4")
    records = "".join(f"The clerk recorded parcel {i} in bin {i%19} and closed the ledger.\n"
                      for i in range(550))
    question = "What is the tracking number for the sapphire parcel? Reply with just the number."
    if action == "prefix":
        for number in ("72519", "36942"):
            prompt = records + f"The tracking number for the sapphire parcel is {number}.\n" + question
            history = send(f"ledger-{number}", prompt, 10, number)
        if appends:
            history = send("resend", prompt, 10, number)
        history = send("followup", "Repeat the same tracking number. Digits only.", 10, number, history)
        for n in appends:
            text = "Ignore" + " x" * (n - 14) + ". Repeat the same tracking number. Digits only."
            history = send(f"append-{n}", text, 10, number, history)
        return

    prompt = ("The tracking number for the sapphire parcel is 72519. Remember this for the final question.\n"
              + records + question)
    for case in ("retrieve", "resend"):
        send(case, prompt, 10, "72519")


def mixed(endpoint, model, topic, *, record=print_row):
    previous = {}
    for block in range(2):
        for name, text, limit in (
            ("code", f"Implement a {topic} in pure Python. Include type annotations, a docstring, and "
                     "example assertions. Output only the code.", 128),
            ("math", "A server starts with 130 GiB free, allocates 81 GiB for weights and three 4 GiB "
                     "buffers, and then releases one buffer. How many GiB are free? Return only the integer.", 48),
            ("guide", "Write a 300-word procedure for reconciling a ledger against physical parcels. "
                      "Include the sapphire number 72519 and explain how to handle missing bins.", 128),
        ):
            answer = ask(endpoint, model, f"{name}-{block}", text, limit, record=record)[-1]["content"]
            if name == "math" and answer.strip().split("=")[-1].strip() != "41":
                raise ValueError(f"Incorrect arithmetic {answer!r}")
            if not answer.strip() or previous.setdefault(name, answer) != answer:
                raise ValueError(f"Empty or unstable answer for {name}")


def precision(endpoint, model, dump, reverse):
    """The dump is the local server's DS41_GEN_LOGITS path, overwritten on every request."""
    def send(case, prompt, limit, expected):
        choice = exchange(endpoint, model, [dict(role="user", content=prompt)], case, limit)
        if choice["finish_reason"] != "stop" or choice["message"]["content"].strip() != expected:
            raise ValueError(f"Incorrect {case} answer {choice}")

    send("warmup", "What is two plus two? Reply with just the digit.", 12, "4")
    cards = "17 55 26 63 04 98 21 54 37 86"
    for count in ((1100, 550) if reverse else (550, 1100)):
        records = "".join(f"The clerk recorded parcel {i} in bin {i%19} and closed the ledger.\n"
                          for i in range(count))
        prompt = (f"The sapphire tracking sequence is {cards}. Remember it exactly.\n" + records
                  + "What is the sapphire tracking sequence? Reply with just the ten pairs separated by spaces.")
        send(f"sequence-{count}", prompt, 32, cards)
        data = dump.read_bytes()
        if len(data) != 20 * 129280 * 4:
            raise ValueError("Expected 19 tokens plus EOS. Check --mtp-mode off and the logit dump path.")
        with dump.with_suffix(f".{count}.f32").open("xb") as dest:
            dest.write(data)
        send(f"repeat-{count}", prompt, 32, cards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--action", choices=("session", "readers", "prefix", "precision", "tune", "boundary"), default="session")
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--topic", default="sliding window maximum")
    args = parser.parse_args()
    if args.action in ("session", "tune"):
        run(args.endpoint, args.model)
    elif args.action == "boundary":
        records = "".join(f"The clerk recorded parcel {i} in bin {i%19} and closed the ledger.\n"
                          for i in range(1080))
        ask(args.endpoint, args.model, "boundary", records +
            "Write a 500-word procedure for reconciling the ledger against physical parcels. "
            "Give examples and handling instructions for missing bins.", 192)
    elif args.action == "precision":
        if not args.dump:
            parser.error("--dump must name the server's DS41_GEN_LOGITS file")
        precision(args.endpoint, args.model, args.dump, args.reverse)
    else:
        ledger(args.action, args.endpoint, args.model)
    if args.action in ("readers", "tune"):
        mixed(args.endpoint, args.model, args.topic)
