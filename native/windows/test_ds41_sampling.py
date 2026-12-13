"""Model-free checks for the N1X sampling scorecard."""

import json
from pathlib import Path
import runpy
import unittest


suite = runpy.run_path(str(Path(__file__).with_name("eval-ds41-sampling.py")))
correct = suite["correct"]


def reply(text, finish="stop", calls=None):
    return dict(message=dict(content=text, tool_calls=calls), finish_reason=finish)


class SamplingScores(unittest.TestCase):
    def test_integer_expressions(self):
        for task, expression in (("ceil", "-(-x // y)"), ("padding", "(-x) % y")):
            self.assertTrue(correct(task, None, reply(expression)))
        for expression in ("x // y", "x / y", "abs(x)", "x // 0", "x ** y", "True", "z"):
            self.assertFalse(correct("ceil", None, reply(expression)))

    def test_tool_contract(self):
        args = dict(ticket="AX-07", revision=12)
        call = dict(id="a", type="function", function=dict(name="lookup", arguments=json.dumps(args)))
        self.assertTrue(correct("lookup", args, reply("", "tool_calls", [call])))
        self.assertFalse(correct("lookup", args, reply("", "tool_calls", [call, call])))
        self.assertFalse(correct("missing", "MISSING", reply("MISSING", calls=[call])))
        self.assertFalse(correct("missing", "MISSING", reply("No revision\nMISSING")))
        for value in ("{", '{"ticket":"AX-07","revision":"12"}', '{"ticket":"AX-07","revision":12.0}'):
            call["function"]["arguments"] = value
            self.assertFalse(correct("lookup", args, reply("", "tool_calls", [call])))

    def test_final_line(self):
        result = reply("Divide by eight\n39")
        self.assertFalse(correct("tickets", 39, result))
        self.assertTrue(correct("tickets", 39, result, work=True))
        self.assertFalse(correct("tickets", 39, reply("39\n40"), work=True))
        self.assertFalse(correct("tickets", 39, reply("39", "length"), work=True))

    def test_ledger(self):
        codes = ["58934", "04228", "45947"]
        self.assertTrue(correct("ledger", codes, reply(json.dumps(codes))))
        self.assertFalse(correct("ledger", codes, reply(json.dumps(codes[::-1]))))
        self.assertFalse(correct("ledger", codes, reply(json.dumps(list(map(int, codes))))))


if __name__ == "__main__":
    unittest.main()
