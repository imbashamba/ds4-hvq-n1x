"""Check aligned prefill and two checkpoint restores on a fresh N1X ds41f-1017 server."""

import argparse
import json
import random
from urllib.request import Request, urlopen


def cases():
    # Fixed token IDs keep both boundaries independent of text tokenization.
    ids = random.Random(41).choices(range(500, 50000), k=12000)
    yield "aligned", ids[:4096], 0, "forth 她 的"
    yield "append", ids[:10240], 4092, "s 她 是"
    yield "branch", ids[:8500] + ids[9100:9217], 8192, "wiseresulting"


def wide_cases():
    # Extend from the four-token checkpoint through a full 8192-row sweep.
    ids = random.Random(41).choices(range(500, 50000), k=18000)
    yield "aligned", ids[:4096], 0, "forth 她 的"
    yield "append", ids[:14336], 4092, ")\n\n## 相关软件"
    yield "branch", ids[:12500] + ids[15100:15217], 12288, " 她 我 "


def checkpoint_cases():
    # Diverge on each side of the staged checkpoint at 8049.
    ids = random.Random(41).choices(range(500, 50000), k=15000)
    yield "seed", ids[:4096], 0, "forth 她 的"
    yield "extend", ids[:10097], 4092, " 她 她 "
    yield "after", ids[:8160] + ids[12000:12117], 8049, " 她 的 "
    yield "before", ids[:7977] + ids[12500:12617], 4092, "\ufffd.\n \n 使用"


def attention_cases():
    # Stop two tiles after layer 20 and a third after 24. Branch around
    # the checkpoint at 12233 to exercise both the saved state and replay.
    ids = random.Random(41).choices(range(500, 50000), k=19000)
    yield "seed", ids[:4096], 0, "forth 她 的"
    yield "extend", ids[:14281], 4092, "ześniej\n "
    yield "after", ids[:12360] + ids[16000:16117], 12233, " 我 们 "
    yield "before", ids[:12161] + ids[16500:16617], 4092, " 我 们 "


def check(workload):
    url = "http://127.0.0.1:8081/v1/completions"
    for name, tokens, cached, text in workload:
        body = dict(model="DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS", prompt=tokens,
                    max_tokens=5, temperature=0, seed=42, ignore_eos=True,
                    id_slot=0, cache_prompt=True)
        req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(req, timeout=600) as response:
            reply = json.load(response)
        t = reply["timings"]
        actual = t["cache_n"], t["prompt_n"], t["predicted_n"], reply["choices"][0]["text"]
        expected = cached, len(tokens) - cached, body["max_tokens"], text
        if actual != expected:
            raise AssertionError((name, expected, actual))
        print(f"{name} passed with {cached} cached tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--four-tiles", dest="cases", action="store_const", const=wide_cases)
    group.add_argument("--checkpoint", dest="cases", action="store_const", const=checkpoint_cases)
    group.add_argument("--attention", dest="cases", action="store_const", const=attention_cases)
    parser.set_defaults(cases=cases)
    check(parser.parse_args().cases())
