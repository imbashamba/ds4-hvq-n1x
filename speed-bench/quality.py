"""Reproducible quality screens for a running ds4-server. See docs/benchmarks/quality.md."""
import argparse
import ast
import csv
import hashlib
import http.client
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

LIVE = "https://raw.githubusercontent.com/LiveBench/LiveBench/97747e5519c36b880ef415a474561e38f47b2131/v1/livebench/process_results/"
RULER = "https://raw.githubusercontent.com/NVIDIA/RULER/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/data/"
# No mutable evaluator imports. Check every artifact before use, including on resume.
FILES = {
    "math500": {
        "math500.jsonl": ("https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
                          "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    },
    "gpqa": {
        "gpqa_diamond.csv": ("https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv",
                             "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"),
        "common.py": ("https://raw.githubusercontent.com/openai/simple-evals/652c89d0ca9df547706735883097e9537d40dc47/common.py",
                      "84616c52821a30ae3f55f153a763153fd833cb41b547b09f547b46e6337f8f35"),
    },
    "livebench": {
        "livebench.parquet": ("https://huggingface.co/datasets/livebench/reasoning/resolve/6fc6498a5dfba553f69f4413feabade1f1a2d384/data/test-00000-of-00001.parquet",
                              "4204bb94c812690ef8ba5f4c1f10b5b1082ca0b7bc532166834f798aa56e2a3c"),
        "util.py": (LIVE + "util.py", "fa45fcc988077218d6da08f00f3b6a61b0aea6ae08f417658c2fb5c373827cb7"),
        "web.py": (LIVE + "reasoning/web_of_lies_v2/utils.py", "6c4b783610296525b3119149bb515bd5d92e80121b53645fd658cfa14409dfb4"),
        "zebra.py": (LIVE + "reasoning/zebra_puzzle/utils.py", "7cdf1e0ad0a8a24392c4835dd5c27f0b511958226bc20992b4050b875b99ae3c"),
        "spatial.py": (LIVE + "reasoning/spatial/utils.py", "43dc8873300d1713d5543d542a19c023c4b8d800cc22d77abe14fef638f59ebf"),
    },
    "ruler": {
        "synthetic/variable_tracking.py": (RULER + "synthetic/variable_tracking.py", "9aac483420e158d116ab63fc43b9606bdb284ac0c053288c30776d5c365530e5"),
        "synthetic/constants.py": (RULER + "synthetic/constants.py", "6296e901d495ec6200dc3f68993ea13d8282e3c0dbe1a8c47967f111105d1fde"),
        "tokenizer.py": (RULER + "tokenizer.py", "c2e4bfab607eef87a86334558303c1811bc8e93f22a5c4b129f302726d2357a4"),
        "manifest_utils.py": (RULER + "manifest_utils.py", "ecac79322f28ce9a12388b12e35d560ecb7cdad6b9888467a5a13b0eff2db91e"),
    },
}
SUITES = tuple(FILES)
MODEL = "DeepSeek-V4.1-Flash-1214-hVQ"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(obj) + b"\n")
    tmp.replace(path)


def fetch(data, name, url, sha, prepare):
    path = data / name
    if not path.exists():
        if not prepare:
            raise ValueError(f"missing {path}, run --prepare first")
        print(f"Fetching {name}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as reply:
            contents = reply.read()
        if digest(contents) != sha:
            raise ValueError(f"unexpected download hash for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(contents)
    contents = path.read_bytes()
    if digest(contents) != sha:
        raise ValueError(f"hash mismatch for {path}")
    return contents


def select(rows, limit, rng):
    if limit is None:
        return rows
    if limit > len(rows):
        raise ValueError(f"--limit {limit} exceeds available count {len(rows)}")
    return rng.sample(rows, limit)


def gpqa(files, args):
    import io
    # Read only the literal template from simple-evals. No pandas or API dependencies.
    # Ignore unrelated regex literals from the rest of the upstream module.
    tree = ast.parse(files["common.py"].split(b"ANSWER_PATTERN_MULTICHOICE =")[0])
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and getattr(node.targets[0], "id", "") == "QUERY_TEMPLATE_MULTICHOICE")
    template = ast.literal_eval(assignment.value.func.value).strip()
    rows = list(csv.DictReader(io.StringIO(files["gpqa_diamond.csv"].decode("utf-8-sig"))))
    rng = random.Random(args.seed)
    for row in select(rows, args.limit, rng):
        answers = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
        order = rng.sample(range(4), 4)
        choices = dict(zip("ABCD", (answers[i] for i in order)))
        prompt = template.format(Question=row["Question"], **choices)
        yield "gpqa/diamond", row["Record ID"], prompt, "ABCD"[order.index(0)]


def livebench(files, args, tmp, graders):
    import pyarrow.parquet as parquet
    import io
    # Import only the verified scorer bytes in a fresh package directory.
    root = tmp / "livebench" / "process_results"
    root.mkdir(parents=True)
    (root.parent / "__init__.py").touch()
    (root / "__init__.py").touch()
    for name in ("util.py", "web.py", "zebra.py", "spatial.py"):
        (root / name).write_bytes(files[name])
    sys.path.insert(0, str(tmp))
    try:
        from livebench.process_results import web, spatial, zebra
    finally:
        sys.path.pop(0)
    tasks = {"web_of_lies_v2": web.web_of_lies_process_results}
    if args.suite != "loop":
        tasks.update(spatial=spatial.spatial_process_results,
                     zebra_puzzle=zebra.get_zebra_puzzle_evaluator("2024-11-25"))
    rows = parquet.read_table(io.BytesIO(files["livebench.parquet"])).to_pylist()
    for task, grade in tasks.items():
        key = "livebench/" + task
        graders[key] = grade
        active = [r for r in rows if r["task"] == task
                  and str(r["livebench_release_date"])[:10] <= "2024-11-25"
                  and (not r["livebench_removal_date"] or str(r["livebench_removal_date"])[:10] > "2024-11-25")]
        active.sort(key=lambda r: r["question_id"])
        for row in select(active, args.limit, random.Random(args.seed)):
            prompt, = row["turns"]
            yield key, row["question_id"], prompt, row["ground_truth"]


def math500(files, args):
    rows = [json.loads(line) for line in files["math500.jsonl"].splitlines()]
    for row in select(rows, args.limit, random.Random(args.seed)):
        prompt = row["problem"] + "\nShow your work and put the final answer in \\boxed{}."
        yield "math500", row["unique_id"], prompt, row["answer"]


def ruler(files, args, tmp):
    # Generate with NVIDIA's four-hop VT implementation, retaining the user
    # prompt only (no assistant answer prefix), as in the loop review.
    count = args.limit or 2
    if args.prepare:
        for name, contents in files.items():
            path = tmp / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(contents)
        tree = ast.parse(files["synthetic/constants.py"])
        tasks = next(node for node in tree.body if isinstance(node, ast.Assign)
                     and getattr(node.targets[0], "id", "") == "TASKS")
        vt = ast.literal_eval(tasks.value)["variable_tracking"]
    for length in args.lengths:
        path = args.data / f"vt-{length}-{args.seed}-{count}.jsonl"
        if args.prepare:
            cmd = [sys.executable, "-E", "-s", str(tmp / "synthetic/variable_tracking.py"),
                   "--save_dir", str(tmp), "--save_name", "vt",
                   "--tokenizer_path", "cl100k_base", "--tokenizer_type", "openai",
                   "--max_seq_length", str(length), "--tokens_to_generate", "30",
                   "--num_samples", str(count), "--random_seed", str(args.seed),
                   "--num_chains", "1", "--num_hops", "4", "--type_haystack", "noise",
                   "--template", vt["template"] + vt["answer_prefix"]]
            result = subprocess.run(cmd, cwd=tmp, capture_output=True, timeout=600)
            if result.returncode:
                raise ValueError(result.stderr.decode(errors="replace")[-1000:])
            data = (tmp / "vt/validation.jsonl").read_bytes()
            if path.exists() and data != path.read_bytes():
                raise ValueError(f"regenerated RULER differs from {path}")
            if not path.exists():
                path.write_bytes(data)
        if not path.is_file():
            raise ValueError(f"missing {path}, run --prepare with matching lengths, seed and limit")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if len(rows) != count:
            raise ValueError(f"wrong sample count in {path}")
        for r in rows:
            if len(r["outputs"]) != 5 or not length * .8 <= r["length"] <= length:
                raise ValueError(f"invalid four-hop RULER row in {path}")
            yield f"ruler/vt/{length}", str(r["index"]), r["input"], r["outputs"]


# Math-Verify's signal timeouts are not portable. Isolate each answer so an
# expensive expression cannot hang a long run or poison subsequent grading.
MATH = r"""
import json, logging, sys
from math_verify import parse, verify
logging.disable(logging.WARNING)
gold, answer = json.load(sys.stdin)
expected = parse(r"\boxed{" + gold + "}", parsing_timeout=None)
if not expected:
    raise ValueError("unparseable MATH-500 reference")
actual = parse(answer, parsing_timeout=None)
print(int(bool(actual) and verify(expected, actual, timeout_seconds=None)))
"""


def grade(group, gold, text, graders):
    if group == "math500":
        run = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", MATH],
                             input=encode([gold, text]), capture_output=True, timeout=30)
        if run.returncode:
            raise ValueError("Math-Verify failed: " + run.stderr.decode(errors="replace")[-500:])
        return int(run.stdout)
    if group == "gpqa/diamond":
        match = re.search(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?", text)
        return int(bool(match) and match[1] == gold)
    if group.startswith("ruler/"):
        return sum(name.lower() in text.lower() for name in gold) / len(gold)
    return float(graders[group](gold, text))


def request(args, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    try:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", encode(body),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {raw[:256]!r}")
        return json.loads(raw)
    finally:
        conn.close()


def options(args, group):
    vt = group.startswith("ruler/")
    return dict(model=args.model_id, temperature=0, seed=args.seed, stream=False,
                reasoning_effort="none" if vt else args.effort,
                max_tokens=args.max_tokens or (256 if vt else 1536))


def evaluate(args, item, meta, graders):
    group, _, prompt, gold = item
    start = time.monotonic()
    result = request(args, dict(**options(args, group), messages=[dict(role="user", content=prompt)]))
    elapsed = time.monotonic() - start
    if result["model"] != args.model_id:
        raise ValueError("unexpected response model")
    choice, = result["choices"]
    finish = choice["finish_reason"]
    if finish not in ("stop", "length"):
        raise ValueError(f"unexpected finish_reason: {finish}")
    text = choice["message"]["content"]
    if text is None and finish == "length":
        text = ""
    if not isinstance(text, str):
        raise ValueError("expected assistant text")
    usage = result["usage"]
    prompt_tokens = usage["prompt_tokens"]
    if usage.get("truncated") or result.get("truncated"):
        raise ValueError("server truncated the input")
    if prompt_tokens <= 0 or usage["completion_tokens"] < 0:
        raise ValueError("invalid token counts")
    if group.startswith("ruler/") and prompt_tokens < .75 * int(group.split("/")[-1]):
        raise ValueError(f"short RULER prompt ({prompt_tokens} tokens), check tokenizer or truncation")
    score = grade(group, gold, text, graders) if text.strip() else 0
    if not 0 <= score <= 1:
        raise ValueError(f"invalid score {score}")
    return dict(**meta, response=text, score=score, finish_reason=finish,
                seconds=round(elapsed, 4), prompt_tokens=prompt_tokens,
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                completion_tokens=usage["completion_tokens"])


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    return {key: dict(count=len(group),
                      score_pct=round(100 * math.fsum(r["score"] for r in group) / len(group), 4),
                      full_credit=sum(r["score"] == 1 for r in group),
                      cap_hits=sum(r["finish_reason"] == "length" for r in group),
                      cached_requests=sum(bool(r["cached_tokens"]) for r in group),
                      cache_unknown=sum(r["cached_tokens"] is None for r in group),
                      min_prompt_tokens=min(r["prompt_tokens"] for r in group),
                      max_prompt_tokens=max(r["prompt_tokens"] for r in group),
                      completion_tokens=sum(r["completion_tokens"] for r in group),
                      seconds=round(math.fsum(r["seconds"] for r in group), 3))
            for key, group in groups.items()}


def capped_cases(folder, plan):
    """Validate the original run before filtering by its recorded finish reasons."""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    original = manifest["requests"]
    expected = {g: dict(opts, max_tokens=original[g]["max_tokens"])
                for g, opts in plan["requests"].items()}
    parent = digest(encode(dict(plan, requests=expected)))
    if (parent != manifest["plan_sha256"] or parent != summary["plan_sha256"]
            or original != expected or manifest["cases"] != plan["cases"]):
        raise ValueError("retry requires the same source plan except for --max-tokens")
    selected = {}
    for i, case in enumerate(plan["cases"]):
        path = folder / f"row-{i + 1:06}.json"
        row = json.loads(path.read_bytes())
        if (row["plan"] != parent or any(row[k] != v for k, v in case.items())
                or row["finish_reason"] not in ("stop", "length")):
            raise ValueError(f"retry case mismatch in {path}")
        if row["finish_reason"] == "length":
            group = case["group"]
            if plan["requests"][group]["max_tokens"] <= original[group]["max_tokens"]:
                raise ValueError("retry requires a higher --max-tokens")
            selected[i] = row["score"]
    if len(selected) != sum(g["cap_hits"] for g in summary["groups"].values()):
        raise ValueError("cap count disagrees with source summary")
    return parent, selected


def run(args, items, graders, sources):
    cases = [dict(group=g, id=i, sha256=digest(encode([g, i, prompt, gold])))
             for g, i, prompt, gold in items]
    if not cases or len({(r["group"], r["id"]) for r in cases}) != len(cases):
        raise ValueError("empty suite or duplicate case IDs")
    groups = sorted({r["group"] for r in cases})
    settings = {g: options(args, g) for g in groups}
    plan = dict(protocol=1, suite=args.suite, sources=sources, requests=settings, cases=cases)
    if args.retry_capped:
        parent, selected = capped_cases(args.retry_capped, plan)
        if not selected:
            print("No capped cases to retry.")
            return
        cases = [cases[i] for i in selected]
        items = [items[i] for i in selected]
        groups = sorted({r["group"] for r in cases})
        plan.update(cases=cases, requests={g: settings[g] for g in groups},
                    retry_of=parent)
    fingerprint = digest(encode(plan))
    print(f"{len(items)} cases, plan SHA-256 {fingerprint}", flush=True)
    if args.prepare or args.dry_run:
        for group in groups:
            print(group, sum(r["group"] == group for r in cases))
        return
    manifest = dict(**plan, plan_sha256=fingerprint, label=args.label, port=args.port,
                    python=sys.version.split()[0])
    out = args.out
    if args.resume:
        if json.loads((out / "manifest.json").read_bytes()) != manifest:
            raise ValueError("resume rejected, manifest changed")
        if (out / "summary.json").exists():
            raise ValueError("run already complete")
    elif out.exists():
        raise ValueError("output already exists, choose a fresh directory or use --resume")
    if args.model_id not in [m["id"] for m in request(args)["data"]]:
        raise ValueError(f"{args.model_id} is not served on port {args.port}")
    if not args.resume:
        out.mkdir(parents=True)
        write(out / "manifest.json", manifest)
    rows = []
    for index, (item, meta) in enumerate(zip(items, cases), 1):
        path = out / f"row-{index:06}.json"
        if args.resume and path.exists():
            row = json.loads(path.read_bytes())
            if any(row.get(key) != value for key, value in meta.items()) or row["plan"] != fingerprint:
                raise ValueError(f"case mismatch in {path}")
        else:
            print(f"[{index}/{len(items)}] {meta['group']} {meta['id']}", flush=True)
            row = evaluate(args, item, meta, graders)
            row["plan"] = fingerprint
            write(path, row)
        rows.append(row)
    report = dict(plan_sha256=fingerprint, label=args.label, groups=summarize(rows))
    if args.retry_capped:
        report["retry"] = dict(source_plan=parent, original_full_credit=sum(s == 1 for s in selected.values()),
                               gained=sum(s < 1 and r["score"] == 1 for s, r in zip(selected.values(), rows)),
                               lost=sum(s == 1 and r["score"] < 1 for s, r in zip(selected.values(), rows)))
    write(out / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(prog="ds4-bench", description=__doc__, allow_abbrev=False)
    p.add_argument("--suite", choices=["all", "loop", *SUITES], required=True,
                   help="loop samples two per task and length, using Web of Lies v2 for LiveBench. All includes all three reasoning tasks")
    p.add_argument("--data", type=Path, default=Path("target/quality-data"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="fetch pinned public data and scorers, generate VT, then exit")
    mode.add_argument("--dry-run", action="store_true", help="validate local inputs and print plan hash without inference")
    mode.add_argument("--resume", action="store_true", help="continue an interrupted matching run")
    p.add_argument("--out", type=Path, help="new per-run directory, required for inference")
    p.add_argument("--label", default="default", help="name of this arm, e.g. stock or loop2")
    p.add_argument("--model-id", default=MODEL)
    p.add_argument("--port", type=int, default=8081, help="local ds4-server port")
    p.add_argument("--limit", type=int, help="items per task or length (default all reasoning, 2 per VT length)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lengths", default="4096,8192,16384", help="RULER nominal token lengths, comma-separated")
    p.add_argument("--effort", default="medium", choices=["none", "low", "medium", "high", "max"],
                   help="reasoning effort for non-RULER cases")
    p.add_argument("--max-tokens", type=int, help="override output caps (1536 reasoning, 256 RULER)")
    p.add_argument("--retry-capped", type=Path, metavar="DIR",
                   help="retry only length-limited cases from a completed run with higher --max-tokens")
    p.add_argument("--timeout", type=int, default=1800, help="HTTP timeout in seconds")
    args = p.parse_args()
    if args.retry_capped and (args.prepare or not args.max_tokens):
        p.error("--retry-capped requires --max-tokens and cannot be used with --prepare")
    if args.suite == "loop" and args.limit is None:
        args.limit = 2
    if not args.out and not (args.prepare or args.dry_run):
        p.error("--out is required for inference")
    if any(x is not None and x < 1 for x in (args.limit, args.max_tokens, args.timeout)):
        p.error("limits and timeout must be positive")
    if not 0 <= args.seed < 2**32 or not 0 < args.port <= 65535:
        p.error("invalid seed or port")
    args.lengths = [int(n) for n in args.lengths.split(",")]
    if len(set(args.lengths)) != len(args.lengths) or not all(2048 <= n <= 1048576 for n in args.lengths):
        p.error("lengths must be unique and between 2048 and 1048576")
    names = SUITES if args.suite in ("all", "loop") else [args.suite]
    items, graders, sources = [], {}, {}
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for name in names:
            sources[name] = {key: sha for key, (_, sha) in FILES[name].items()}
            files = {key: fetch(args.data, key, url, sha, args.prepare)
                     for key, (url, sha) in FILES[name].items()}
            if name == "livebench":
                items.extend(livebench(files, args, tmp, graders))
            elif name == "math500":
                if importlib.metadata.version("math-verify") != "0.9.0":
                    raise ValueError("use math-verify 0.9.0")
                sources[name]["math-verify"] = "0.9.0"
                items.extend(math500(files, args))
            elif name == "gpqa":
                items.extend(gpqa(files, args))
            else:
                items.extend(ruler(files, args, tmp))
        run(args, items, graders, sources)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError, subprocess.TimeoutExpired,
            http.client.HTTPException) as error:
        print(f"ds4-bench: {error}", file=sys.stderr)
        sys.exit(1)
