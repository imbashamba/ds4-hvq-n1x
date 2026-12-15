"""Check the lossless block rearrangement independently with the scalar decoder."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location("prepare_qwen", Path(__file__).with_name("prepare-qwen38fn.py"))
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


class Tensor:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    def mmap_bytes(self):
        return self.data.view("u1")


class Packing(unittest.TestCase):
    def test_batch_order(self):
        loaders = [lambda i=i: np.full((2, 3), i, dtype="u1") for i in range(17)]
        with prepare.ThreadPoolExecutor(max_workers=4) as pool:
            batch = prepare.pack_batch(pool, loaders)
        self.assertEqual(batch.tobytes(), b"".join(f().tobytes() for f in loaders))

    def test_group128(self):
        rng = np.random.default_rng(821)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                factor = 32 // bits
                words = rng.integers(0, 2**32, (256 // factor, 8), dtype="<u4")
                scales = rng.normal(size=(2, 8)).astype("<f2")
                out = prepare.pack_rows(Tensor(words), Tensor(scales), bits, 2, 5)
                for row in range(3):
                    for k in range(256):
                        code = (int(words[k // factor, row + 2]) >> (bits * (k % factor))) & ((1 << bits)-1)
                        block = out[row, k // 32]
                        if bits == 4:
                            nibble = (int(block[2 + k % 16]) >> (4 * ((k % 32) // 16))) & 15
                            self.assertEqual(nibble, code)
                        else:
                            self.assertEqual(int(block[2 + k % 32]) ^ 128, code)
                        self.assertEqual(block[:2].tobytes(), scales[k // 128, row + 2].tobytes())


if __name__ == "__main__":
    unittest.main()
