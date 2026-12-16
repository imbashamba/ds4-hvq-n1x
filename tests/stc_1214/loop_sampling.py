"""Generate and score the ignored Rust LoopCD fixture without a second server."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from sampling import MODEL, RETRY_LIMIT, paired, payload, prompts, score, summarize


def cases():
    for task, prompt in prompts():
        for seed, top_p, limit in paired(RETRY_LIMIT):
            body = payload(task, prompt, seed, top_p, limit)
            yield dict(body, task=task, prompt_hash=hashlib.sha256(prompt.encode()).hexdigest())


def read_results(path):
    fixtures = list(cases())
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        if "loop-result " not in line:
            continue
        result = json.loads(line.split("loop-result ", 1)[1])
        case = fixtures[len(rows)]
        if (result["index"] != len(rows) or result["replays"] < 1
                or result["seed"] != case["seed"] or result["top_p"] != case["top_p"]
                or result["layers"] != [15, 18] or not math.isclose(result["strength"], 0.15, rel_tol=1e-7)):
            raise ValueError("unexpected loop settings or order")
        rows.append(dict(
            task=case["task"], limit=case["max_completion_tokens"],
            model=MODEL, effort=case["reasoning_effort"], temperature=case["temperature"],
            prompt_hash=case["prompt_hash"], seed=result["seed"], top_p=result["top_p"],
            usage=result["usage"], replays=result["replays"], seconds=round(result["seconds"], 3),
            started=result["started"], **score(case["task"], result["choice"])))
    if len(rows) != len(fixtures):
        raise ValueError(f"got {len(rows)} of {len(fixtures)} loop results")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", type=Path, metavar="RUST_LOG")
    args = parser.parse_args()
    if not args.score:
        with args.output.open("x", encoding="utf8") as out:
            json.dump(list(cases()), out)
        return
    rows = read_results(args.score)
    summarize(rows)
    with args.output.open("x", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
