"""1214 text fixtures. Reproduce inference/engram.py on the official tokenizer."""

import hashlib
import json
import math

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Regex, Tokenizer, normalizers


def inputs(root, questions):
    base = root / "base"
    for k, digest in {
        "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        "chat_template.jinja": "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
        "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    }.items():
        if hashlib.sha256((base / k).read_bytes()).hexdigest() != digest:
            raise ValueError(f"expected 1214 base file {k}")
    cfg = json.loads((base / "config.json").read_bytes())["text_config"]
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string((base / "chat_template.jinja").read_text(encoding="utf-8"))
    prompts = []
    for q in questions:
        text = template.render(
            messages=[{"role": "user", "content": q}],
            bos_token=tok.id_to_token(0),
            eos_token=tok.id_to_token(1),
            thinking=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) > 128 or ids[-2:] != [128804, 128822]:
            raise ValueError("expected a short non-thinking text prompt")
        prompts.append(ids)
    # Preserve whitespace-only and incomplete UTF-8 tokens as in the reference.
    norm = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), "\ue000"),
            normalizers.Strip(),
            normalizers.Replace("\ue000", " "),
        ]
    )
    keys = {}
    lookup = np.empty(tok.get_vocab_size(), np.int64)
    for i in range(len(lookup)):
        text = tok.decode([i], skip_special_tokens=False)
        key = (
            tok.id_to_token(i) if "\ufffd" in text else norm.normalize_str(text) or text
        )
        lookup[i] = keys.setdefault(key, len(keys))
    if (
        hashlib.sha256(lookup.astype("<i4").tobytes()).hexdigest()
        != "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
    ):
        raise ValueError("unexpected Engram token map")
    limit = np.iinfo(np.int64).max // len(keys) // 2
    mult = np.array(
        [
            2
            * np.random.default_rng(10007 * i).integers(
                0, limit, size=4, dtype=np.int64
            )
            + 1
            for i in cfg["engram_layer_ids"]
        ]
    )
    n = cfg["engram_vocab_size"]
    primes = []
    while len(primes) < 48:
        n += 1
        if all(n % j for j in range(2, math.isqrt(n) + 1)):
            primes.append(n)
    primes = np.array(primes).reshape(2, 3, 8)
    np.testing.assert_array_equal(primes.sum((1, 2)), cfg["engram_num_embeddings"])
    return tok, prompts, lookup, mult, primes, cfg
