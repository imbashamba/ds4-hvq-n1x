"""Check aligned prefill and two checkpoint restores on a fresh N1X ds41f server."""

import json
import random
from urllib.request import Request, urlopen


def cases():
    # Fixed token IDs keep both boundaries independent of text tokenization.
    ids = random.Random(41).choices(range(500, 50000), k=12000)
    yield "aligned", ids[:4096], 0, "forth 她 的"
    yield "append", ids[:10240], 4092, "s 她 是"
    yield "branch", ids[:8500] + ids[9100:9217], 8192, "wiseresulting"


def check():
    url = "http://127.0.0.1:8081/v1/completions"
    for name, tokens, cached, text in cases():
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
    check()
