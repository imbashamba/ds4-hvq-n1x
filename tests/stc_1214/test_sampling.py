"""Offline checks for the paired sampling scorer."""
import json
import unittest

from sampling import score, summarize
from long_tools import stock_matches


def call(identifier, warehouse, sku):
    return {"id": identifier, "type": "function", "function": {
        "name": "get_stock",
        "arguments": json.dumps({"warehouse": warehouse, "sku": sku}),
    }}


def parallel(*calls):
    return score("parallel", {"finish_reason": "tool_calls",
                              "message": {"tool_calls": calls}})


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
