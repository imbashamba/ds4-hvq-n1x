"""Offline checks for the paired sampling scorer."""
import json
import unittest

from sampling import score, summarize
from long_tools import stock_matches
from tools import chat_request, read_stream


def call(identifier, warehouse, sku):
    return {"id": identifier, "type": "function", "function": {
        "name": "get_stock",
        "arguments": json.dumps({"warehouse": warehouse, "sku": sku}),
    }}


def parallel(*calls):
    return score("parallel", {"finish_reason": "tool_calls",
                              "message": {"tool_calls": calls}})


class StreamTest(unittest.TestCase):
    def test_request_options(self):
        body = {"stream": True}
        self.assertTrue(json.loads(chat_request(body).data)["stream_options"]["include_usage"])
        self.assertEqual(body, {"stream": True})
        self.assertNotIn("stream_options", json.loads(chat_request({}).data))

    def test_parallel_stream(self):
        north, south = call("n", "North", 407), call("s", "South", 704)
        events = [
            {"choices": [{"delta": {"reasoning_content": "look up"}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [dict(north, index=0), dict(south, index=1)]},
                          "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"total_tokens": 25}},
        ]
        lines = [b"data: " + json.dumps(event).encode() for event in events] + [b"data: [DONE]"]
        message, reason, usage = read_stream(lines)
        self.assertEqual(message["tool_calls"], [north, south])
        self.assertEqual(message["reasoning_content"], "look up")
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(usage, {"total_tokens": 25})
        for i in (2, 3, 4):
            with self.subTest(missing=i), self.assertRaises(AssertionError):
                read_stream(lines[:i] + lines[i + 1:])


class SamplingTest(unittest.TestCase):
    def test_stock_assignment(self):
        self.assertTrue(stock_matches("South/SKU 704: 82. North/SKU 407: 31."))
        self.assertFalse(stock_matches("North 82, South 31"))
        self.assertFalse(stock_matches("North 312, South 82"))

    def test_tool_order_and_identity(self):
        north = call("n", "North", 407)
        south = call("s", "South", 704)
        self.assertTrue(parallel(south, north)["success"])
        self.assertFalse(parallel(north, dict(south, id="n"))["success"])
        self.assertFalse(parallel(north)["success"])

    def test_schema_and_task_are_separate(self):
        south = call("s", "South", 704)
        wrong = parallel(south, call("n", "North", 408))
        self.assertTrue(wrong["valid_args"])
        self.assertFalse(wrong["success"])
        self.assertFalse(parallel(south, call("n", "North", "407"))["valid_args"])
        south["function"]["arguments"] = "{"
        self.assertFalse(parallel(south)["valid_args"])

    def test_truncation_and_wrong_answers(self):
        partial = score("schedule", {"finish_reason": "length", "message": {"content": "25"}})
        self.assertTrue(partial["truncated"])
        self.assertFalse(partial["completed"])
        self.assertFalse(partial["success"])
        wrong = score("rust", {"finish_reason": "stop", "message": {"content": "[]"}})
        self.assertTrue(wrong["completed"])
        self.assertFalse(wrong["success"])

    def test_reject_unpaired_records(self):
        row = dict(model="test", temperature=1, effort=90, limit=100, task="rust",
                   seed=42, top_p=1.0, prompt_hash="a")
        with self.assertRaises(ValueError):
            summarize([row])
        with self.assertRaises(ValueError):
            summarize([row, dict(row, top_p=0.95, prompt_hash="b")])


if __name__ == "__main__":
    unittest.main()
