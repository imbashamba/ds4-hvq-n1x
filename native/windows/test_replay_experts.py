"""Model-free checks for the N1X expert trace replay."""

import runpy
import tempfile
import unittest
from pathlib import Path


replay = runpy.run_path(str(Path(__file__).with_name("replay-experts.py")))


class ReplayTest(unittest.TestCase):
    def test_trace_completeness(self):
        wide = [f"n1x-routes {i} 0 124 10 128 6 0:128 1:128 2:128 3:128 4:128 5:128"
                for i in range(39)]
        narrow = [f"n1x-routes {i} 0 124 10 4 6 0 1 2 3 4 5" for i in range(40)]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "server.log"
            log.write_text("\n".join(wide + narrow))
            _, events = replay["read_trace"](log)
            self.assertTrue(events[0][2])
            self.assertFalse(events[-1][2])
            log.write_text("\n".join(wide + narrow[1:]))
            with self.assertRaisesRegex(ValueError, "incomplete batch"):
                replay["read_trace"](log)

    def test_replacement(self):
        bank = replay["Bank"](2)
        bank.plan(0, [1, 2], 1)
        bank.plan(0, [1], 1)
        bank.plan(0, [2], 1)
        # A selected expert is protected even when older than the victim.
        self.assertEqual(bank.plan(0, [3, 1], 1), 1)
        self.assertEqual(set(bank.resident), {(0, 1), (0, 3)})

    def test_shared_bank(self):
        bank = replay["Bank"](2)
        bank.plan(0, [1], 1)
        bank.plan(1, [1], 1)
        bank.plan(0, [1], 1)
        bank.plan(1, [2], 1)
        self.assertEqual(set(bank.resident), {(0, 1), (1, 2)})

    def test_preload_cost(self):
        # Two vacant slots. Replacing a prompt seed by the same expert
        # used next saves one lookup. Reading an unused expert costs extra.
        layout = {0: (0, 2, 10)}
        events = [(0, 128, True, {1: 4, 2: 3, 3: 2}, 3), (0, 1, False, {3: 1}, 1)]

        def cost(policy, hot):
            counts = replay["replay"](layout, events, {0: [hot]}, policy, 1)
            return sum(counts.values())

        self.assertEqual(cost("equal", 3), 40)
        self.assertEqual(cost("startup", 3), 30)
        self.assertEqual(cost("startup", 4), 50)
        self.assertEqual(cost("prompt", 3), 30)
        self.assertEqual(cost("prompt", 4), 40)

    def test_reject_divergence(self):
        with self.assertRaisesRegex(ValueError, "replay 1, server 0"):
            replay["replay"]({0: (0, 2, 10)}, [(0, 1, False, {1: 1}, 0)], {0: []}, "equal", 0)


if __name__ == "__main__":
    unittest.main()
