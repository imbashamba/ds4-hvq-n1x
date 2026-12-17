"""Compare DS41_GEN_LOGITS from identical greedy continuations with drafting off."""

import argparse
import json
from pathlib import Path

import numpy as np


def log_probs(path, vocab):
    rows = np.fromfile(path, dtype="<f4").reshape(-1, vocab).astype(np.float64)
    if len(rows) == 0 or not np.isfinite(rows).all():
        raise ValueError(f"Invalid logits in {path}")
    rows -= rows.max(axis=1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=1, keepdims=True))


def compare(reference, candidate, vocab):
    ref = log_probs(reference, vocab)
    test = log_probs(candidate, vocab)
    if ref.shape != test.shape:
        raise ValueError(f"Row counts differ {len(ref)} vs {len(test)}")
    ids = ref.argmax(axis=1)
    matches = test.argmax(axis=1) == ids
    # After the first differing decision the two prefixes can no longer be paired.
    paired = len(ids) if matches.all() else int(np.flatnonzero(~matches)[0]) + 1
    delta = ref[:paired] - test[:paired]
    kl = (np.exp(ref[:paired]) * delta).sum(axis=1)
    nll_delta = delta[np.arange(paired), ids[:paired]]
    return dict(rows=len(ref), paired=paired, top1=int(matches[:paired].sum()),
                mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                mean_nll_delta=float(nll_delta.mean()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--vocab", type=int, default=129280)
    args = parser.parse_args()
    result = compare(**vars(args))
    print(json.dumps(result))
    if result["top1"] != result["rows"]:
        raise SystemExit("Greedy outputs diverged")
