"""Compare omitted and explicit sampling settings on a local ds41f-1017 server."""

import argparse
import ast
import json
import math
import operator
from urllib.request import Request, urlopen


MODEL = "DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS"
UNFILTERED = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
CONTROL = dict(temperature=1.0, top_p=1.0, top_k=40, min_p=0.05)
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def integer(node, inputs):
    # Interpret only small integer expressions. Never run generated Python.
    if isinstance(node, ast.Name):
        return inputs[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = -integer(node.operand, inputs)
    elif isinstance(node, ast.BinOp):
        value = OPS[type(node.op)](integer(node.left, inputs), integer(node.right, inputs))
    else:
        raise ValueError("unsupported expression")
    if value.bit_length() > 64:
        raise ValueError("oversize integer")
    return value


def expression(task, text):
    tree = ast.parse(text, mode="eval").body
    for x in range(-32, 33):
        for y in range(1, 12):
            want = math.ceil(x / y) if task == "ceil" else (-x) % y
            if integer(tree, dict(x=x, y=y)) != want:
                return False
    return True


def math_cases(work):
    suffix = ("Show the calculation in at most five lines. End with a separate line "
              "containing only the final integer." if work else "Reply only with the integer.")
    yield "math", "remainders", (
        "Find the smallest positive integer that leaves remainders 3, 4 and 5 "
        "when divided by 7, 9 and 11 respectively. " + suffix), next(
            i for i in range(1, 694) if (i % 7, i % 9, i % 11) == (3, 4, 5))
    yield "math", "tickets", (
        "Adult tickets cost 17 and child tickets cost 9. Exactly 83 tickets sold "
        "for 1099 in total. How many child tickets sold? " + suffix), (83 * 17 - 1099) // (17 - 9)


def cases():
    yield "fact", "elements", (
        "Give the chemical symbols for atomic numbers 47, 79 and 82 in that order. "
        "Return only a JSON array of three strings."), ["Ag", "Au", "Pb"]
    yield from math_cases(False)
    for task, goal in [("ceil", "the ceiling of x divided by y"),
                       ("padding", "the smallest nonnegative amount to add to x to make it divisible by y")]:
        yield "code", task, (
            f"Return one Python integer expression for {goal}. Assume -32 <= x <= 32 and "
            "1 <= y <= 11. Use only x, y, integer constants, parentheses and the operators "
            "+ - * // %. No calls, assignment, markdown or explanation."), None
    yield "tool", "lookup", (
        "Call lookup once for ticket AX-07 with revision 12. Ignore the superseded ticket "
        "AX-70 revision 21."), {"ticket": "AX-07", "revision": 12}
    yield "tool", "missing", (
        "Look up ticket AX-07 only if its revision is provided. If the revision is missing, "
        "do not call any tools. Reply with exactly MISSING."), "MISSING"

    # Keep the same long document across trials, without appending model answers.
    codes = [f"{(i * 7919 + 371) % 100003:05d}" for i in range(1000)]
    ledger = "\n".join(f"Shipment S{i:03d} has code {code}." for i, code in enumerate(codes))
    yield "fact", "ledger", ledger + (
        "\nReturn the codes for S904, S051 and S473 in that order. Preserve leading zeros. "
        "Reply only with a JSON array of three strings."), [codes[i] for i in (904, 51, 473)]


LOOKUP = {"type": "function", "function": {
    "name": "lookup", "description": "Look up one ticket revision.",
    "parameters": {"type": "object", "properties": {
        "ticket": {"type": "string"}, "revision": {"type": "integer"}},
        "required": ["ticket", "revision"], "additionalProperties": False}}}


def correct(task, expected, choice, *, work=False):
    message = choice["message"]
    calls = message.get("tool_calls") or []
    text = (message.get("content") or "").strip()
    try:
        if task == "lookup":
            if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
                return False
            call = calls[0]
            fn = call["function"]
            args = json.loads(fn["arguments"])
            return (call["type"] == "function" and isinstance(call["id"], str) and bool(call["id"])
                    and fn["name"] == "lookup"
                    and args == expected and type(args["revision"]) is int)
        if calls or choice["finish_reason"] != "stop":
            return False
        if expected is None:
            return expression(task, text)
        if isinstance(expected, list):
            return json.loads(text) == expected
        if work:
            return text.split("\n")[-1].strip() == str(expected)
        return text == str(expected)
    except (KeyError, TypeError, ValueError, SyntaxError, ArithmeticError, RecursionError):
        return False


def run(port, seeds, *, work=False):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    questions = math_cases(True) if work else cases()
    for group, task, prompt, expected in questions:
        for index, seed in enumerate(seeds):
            modes = [("omitted", {}), ("explicit", UNFILTERED)]
            for mode, options in (reversed(modes) if index % 2 else modes):
                body = dict(model=MODEL, seed=seed, max_tokens=512 if work else 96, verbose=True,
                            cache_prompt=task == "ledger",
                            messages=[dict(role="user", content=prompt)], **options)
                if group == "tool":
                    body["tools"] = [LOOKUP]
                req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urlopen(req, timeout=1200) as response:
                    result = json.load(response)
                params = result["__verbose"]["generation_settings"]
                settings = {key: params[key] for key in UNFILTERED}
                if params["seed"] != seed or "draft-dspark" not in params["speculative.types"].split(","):
                    raise RuntimeError("unexpected seed or draft configuration")
                if not all(math.isclose(settings[k], v, abs_tol=1e-6)
                           for k, v in (options or CONTROL).items()):
                    raise RuntimeError(f"unexpected {mode} settings {settings}")
                timing = result["timings"]
                if task != "ledger" and timing["cache_n"] != 0:
                    raise RuntimeError("unexpected prompt reuse")
                if task == "ledger" and timing["prompt_n"] + timing["cache_n"] < 8192:
                    raise RuntimeError("long prompt fell below 8192 tokens")
                choice = result["choices"][0]
                yield dict(group=group, task=task, seed=seed, mode=mode, settings=settings,
                           work=work, passed=correct(task, expected, choice, work=work), expected=expected,
                           choice=choice, timings=timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    parser.add_argument("--math-work", action="store_true", help="Score the final line on longer math replies")
    args = parser.parse_args()
    for row in run(args.port, args.seeds, work=args.math_work):
        print(json.dumps(row), flush=True)
