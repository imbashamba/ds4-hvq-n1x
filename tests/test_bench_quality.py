"""Quality suite tests. Set DS4_TEST_BENCH for a prepared-data CLI test."""
import argparse
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("quality", ROOT / "speed-bench/quality.py")
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


class Quality(unittest.TestCase):
    def test_scores(self):
        self.assertEqual(q.grade("gpqa/diamond", "C", "Answer: $C$", {}), 1)
        self.assertEqual(q.grade("gpqa/diamond", "C", "C", {}), 0)
        self.assertEqual(q.grade("gpqa/diamond", "C", "Answer: A\nAnswer: C", {}), 0)
        self.assertEqual(q.grade("ruler/vt/4096", ["ABCD", "EFGH"], "abcd", {}), .5)

    def test_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "data").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                q.fetch(p, "data", "unused", q.digest(b"correct"), False)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / "test"
            args = argparse.Namespace(suite="gpqa", seed=2, port=8081, model_id="test",
                                      max_tokens=16, effort="none", label="stock",
                                      prepare=False, dry_run=False, out=out, resume=False, retry_capped=None)
            cases = [("gpqa/diamond", str(i), "Q" + str(i), "B") for i in range(2)]
            models = {"data": [{"id": "test"}]}
            response = dict(model="test", choices=[dict(message=dict(content="Answer: B"),
                                                        finish_reason="length")],
                            usage=dict(prompt_tokens=14, completion_tokens=16))
            with patch.object(q, "request", side_effect=[models, response, TimeoutError()]):
                with self.assertRaises(TimeoutError):
                    q.run(args, cases, {}, {})
            self.assertFalse((out / "summary.json").exists())
            args.resume = True
            args.seed += 1
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                q.run(args, cases, {}, {})
            args.seed -= 1
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                q.run(args, cases[::-1], {}, {})
            with patch.object(q, "request", side_effect=[models, response]) as req:
                q.run(args, cases, {}, {})
                self.assertEqual(req.call_count, 2)
                self.assertEqual(req.call_args.args[1]["messages"][0]["content"], "Q1")
            results = json.loads((out / "summary.json").read_bytes())["groups"]["gpqa/diamond"]
            self.assertEqual((results["full_credit"], results["cap_hits"]), (2, 2))
            with self.assertRaisesRegex(ValueError, "already complete"):
                q.run(args, cases, {}, {})

    def test_retry_capped(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            source = Path(d) / "original"
            args = argparse.Namespace(suite="gpqa", seed=2, port=8081, model_id="test",
                                      max_tokens=16, effort="none", label="stock", prepare=False,
                                      dry_run=False, out=source, resume=False, retry_capped=None)
            cases = [("gpqa/diamond", str(i), "Q" + str(i), "B") for i in range(3)]
            models = {"data": [{"id": "test"}]}

            def reply(finish, answer):
                return dict(model="test", choices=[dict(message=dict(content=answer), finish_reason=finish)],
                            usage=dict(prompt_tokens=14, completion_tokens=16))

            with patch.object(q, "request", side_effect=[models, reply("length", ""),
                                                         reply("stop", "Answer: A"),
                                                         reply("length", "Answer: B")]):
                q.run(args, cases, {}, {})
            args.out = Path(d) / "retry"
            args.retry_capped = source
            with self.assertRaisesRegex(ValueError, "higher"):
                q.run(args, cases, {}, {})
            args.max_tokens = 32
            with self.assertRaisesRegex(ValueError, "same source plan"):
                q.run(args, cases[::-1], {}, {})
            with patch.object(q, "request", side_effect=[models, reply("stop", "Answer: B"),
                                                         reply("length", "")]) as req:
                q.run(args, cases, {}, {})
                bodies = [call.args[1] for call in req.call_args_list[1:]]
                self.assertEqual([b["messages"][0]["content"] for b in bodies], ["Q0", "Q2"])
                self.assertTrue(all(b["max_tokens"] == 32 for b in bodies))
            retry = json.loads((args.out / "summary.json").read_bytes())["retry"]
            self.assertEqual((retry["original_full_credit"], retry["gained"], retry["lost"]), (1, 1, 1))
            self.assertFalse((source / "row-000001.json").samefile(args.out / "row-000001.json"))

    def test_bad_server_responses(self):
        args = argparse.Namespace(seed=0, model_id="m", max_tokens=None, effort="medium")
        item = ("ruler/vt/4096", "id", "Q", ["A"])
        for field, value in [("model", "wrong"), ("truncated", True),
                             ("usage", dict(prompt_tokens=100, completion_tokens=5))]:
            result = dict(model="m", choices=[dict(message=dict(content="A"), finish_reason="stop")],
                          usage=dict(prompt_tokens=4050, completion_tokens=5))
            result[field] = value
            with patch.object(q, "request", return_value=result), self.assertRaises(ValueError):
                q.evaluate(args, item, {}, {})

    @unittest.skipUnless(os.getenv("DS4_TEST_BENCH"), "requires prepared data and ds4-bench")
    def test_binary_with_reference_replies(self):
        # Check transport and every actual scorer. These are fixtures, never model scores.
        data = ROOT / "target/quality-data"
        args = argparse.Namespace(data=data, suite="all", limit=2, seed=0,
                                  lengths=[4096, 8192, 16384], prepare=False)
        replies = {}
        with tempfile.TemporaryDirectory() as directory:
            for name, files in q.FILES.items():
                raw = {k: q.fetch(data, k, *v, False) for k, v in files.items()}
                extra = {"ruler": [Path(directory)], "livebench": [Path(directory), {}]}
                for group, _, prompt, gold in getattr(q, name)(raw, args, *extra.get(name, [])):
                    tokens = 400
                    if name == "math500":
                        answer = r"\boxed{" + gold + "}"
                    elif name == "gpqa":
                        answer = "Answer: " + gold
                    elif name == "ruler":
                        answer = " ".join(gold)
                        tokens = int(group.split("/")[-1]) - 60
                    elif group.endswith("/spatial"):
                        answer = gold
                    else:
                        answer = "<solution>" + gold + "</solution>"
                    replies[prompt] = (answer, tokens)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, obj):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(q.encode(obj))

            def do_GET(self):
                self.send(dict(data=[dict(id=q.MODEL)]))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reply, tokens = replies.pop(body["messages"][0]["content"])
                self.send(dict(model=q.MODEL, usage=dict(prompt_tokens=tokens, completion_tokens=10),
                               choices=[dict(message=dict(content=reply), finish_reason="stop")]))

        with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as d:
            out = Path(d) / "fixture"
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                proc = subprocess.run([os.environ["DS4_TEST_BENCH"], "--suite", "all",
                                       "--port", str(server.server_port), "--limit", "2",
                                       "--out", str(out), "--data", str(data)],
                                      capture_output=True, timeout=120,
                                      env=dict(os.environ, DS4_BENCH_PYTHON=sys.executable))
            finally:
                server.shutdown()
                worker.join()
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(replies)
            groups = json.loads((out / "summary.json").read_bytes())["groups"]
            self.assertEqual(len(groups), 8)
            for group, row in groups.items():
                self.assertEqual(row["full_credit"], 2, group)


if __name__ == "__main__":
    unittest.main()
