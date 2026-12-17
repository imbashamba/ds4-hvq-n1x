"""N1X reconstruction of the published 1214 serving mix and a traced corpus test."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

import hvq_benchmark as bench
from hvq_session import tool


def ledger():
    # 1,499 rows of 16 tokens each. The needle starts near position 3,000.
    lines = [f"The clerk recorded parcel {i} in bin {i%19} and closed the ledger.\n"
             for i in range(1000, 2499)]
    lines.insert(187, "The tracking number for the sapphire parcel is 72519. "
                 "Remember this important detail for the final question.\n")
    return "".join(lines) + "What is the tracking number for the sapphire parcel? Reply with just the number."


def ask(endpoint, record, case, text, expected=None, seed=1214, limit=256):
    body = dict(model=bench.MODEL, messages=[dict(role="user", content=text)], seed=seed,
                temperature=0 if case == "recall" else 1.0, max_tokens=limit,
                reasoning_effort="high" if case == "math" else "none")
    if case == "tool":
        body["tools"] = [tool("weather", "Get the weather for a city in the requested unit.", "city", "unit")]
    raw = json.dumps(body).encode()
    request = Request(endpoint + "/v1/chat/completions", raw, {"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(request, timeout=1800) as response:
        reply = json.load(response)
    seconds = time.monotonic() - start
    choice, timing = reply["choices"][0], reply["timings"]
    if reply["model"] != bench.MODEL or timing["prefill_tokens"] != reply["usage"]["prompt_tokens"]:
        raise ValueError("Unexpected model or token count")
    message = choice["message"]
    answer = (message.get("content") or "").strip()
    finish = choice["finish_reason"]
    thinking = bool((message.get("reasoning_content") or "").strip())
    passed = finish == "stop" and bool(answer)
    if case == "tool":
        calls = message.get("tool_calls") or []
        fn = calls[0]["function"] if len(calls) == 1 else {}
        try:
            passed = (finish == "tool_calls" and fn.get("name") == "weather"
                      and json.loads(fn["arguments"]) == expected)
        except (ValueError, KeyError, TypeError):
            passed = False
    elif expected is not None:
        passed = passed and answer == expected and (case != "math" or thinking)
    record(case=case, seed=seed, request_hash=hashlib.sha256(raw).hexdigest(), passed=passed,
           seconds=round(seconds, 4), prompt=timing["prefill_tokens"], cached=timing["prefill_cached_tokens"],
           ttft_ms=timing["ttft_ms"], prefill_tok_s=timing["prefill_tok_s"], thinking=thinking,
           decode_tok_s=timing.get("decode_tok_s"), tok_per_step=timing.get("tok_per_step"),
           output=reply["usage"]["completion_tokens"], finish=finish,
           answer=answer if case in ("math", "recall") else None,
           response_hash=hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest())
    if case == "recall" and (timing["prefill_tokens"] != 24027 or timing["prefill_cached_tokens"]):
        raise ValueError("Expected 24,027 uncached tokens")


def measure(endpoint, record):
    record(case="warmup", **bench.sample(endpoint, "Reply with the digit four.", 8))
    ask(endpoint, record, "recall", ledger(), "72519", limit=16)
    bench.sweep(endpoint, record, [24576])


def cases():
    """Local prompts and seeds. The Spark report publishes only categories and counts."""
    for i in range(12):
        a, b = 17 + i, 23 + 2 * i
        yield "math", f"Calculate {a} x {b}. Reply with only the integer.", str(a*b)
        yield "math", f"{a} 곱하기 {b}의 값은 얼마인가요? 정수만 답하세요.", str(a*b)
    for city in ("Seoul", "Paris", "Tokyo", "London", "Seattle", "Sydney"):
        for unit in ("celsius", "fahrenheit"):
            yield ("tool", f"Call weather for {city} with unit '{unit}'. Use the exact spelling.",
                   dict(city=city, unit=unit))
    for prompt in (
        "봄에 서울을 여행할 때 갈 만한 곳을 두 문장으로 소개해 주세요.",
        "Explain why the sky is blue in two sentences.",
        "用两句话介绍上海的一个旅游景点。",
        "京都の観光名所を一つ、二文で紹介してください。",
        "Write only a short Python function for computing the gcd of two integers.",
        "Write only a short Rust function that checks if an integer is even.",
        "Translate into Korean, with no explanation: The moon is bright tonight.",
        "Translate into English, with no explanation: 서울의 가을은 아름답습니다.",
    ):
        yield "chat", prompt, None


def serving(endpoint, record):
    record(case="warmup", **bench.sample(endpoint, "Reply with the digit four.", 8))
    ask(endpoint, record, "recall", ledger(), "72519", limit=16)
    for seed, (case, prompt, expected) in enumerate(cases(), start=1215):
        ask(endpoint, record, case, prompt, expected, seed)


if __name__ == "__main__":
    # Redirected Windows consoles can default to a legacy code page.
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["trace", "serving"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--precision", choices=["flat", "aligned", "fp8"], default="flat")
    parser.add_argument("--readers", type=int, choices=[1, 4], default=1)
    parser.add_argument("--async-engram", action="store_true")
    parser.set_defaults(chunk=1024, minutes=0)
    args = parser.parse_args()
    settings = dict(DS41_N1X_READERS=str(args.readers), DS41_N1X_ASYNC=str(int(args.async_engram)),
                    DS4_DS41_VQ_FP8=str(int(args.precision == "fp8")), DS41_N1X_VQ_TRACE="1")
    if args.precision != "flat":
        settings["DS41_N1X_STREAM_VQ"] = "1"
    traced = args.action == "trace"
    bench.run(args, workload=measure if traced else serving, overrides=settings, trace=traced)
