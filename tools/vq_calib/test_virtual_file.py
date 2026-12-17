"""Exercise multipart hVQ reads, including Windows' seek/read fallback."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import ds41_vq_format as fmt


class TestVirtualFile(unittest.TestCase):
    def test_concurrent_parts(self):
        payload = bytes(range(256)) * 17
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(3)]
            for path, chunk in zip(paths, (payload[:777], b"", payload[777:])):
                path.write_bytes(chunk)
            vf = fmt.VirtualFile(paths)
            try:
                # On Unix also exercise the fallback without changing os globally.
                modes = [vf._locks]
                if vf._locks is None:
                    modes.append([threading.Lock() for _ in paths])
                for locks in modes:
                    with patch.object(vf, "_locks", locks), patch.object(fmt, "_MAXIO", 113):
                        with ThreadPoolExecutor(max_workers=4) as pool:
                            reads = list(pool.map(lambda pos: vf.pread(pos, 950).tobytes(), range(0, 3350, 17)))
                        for pos, actual in zip(range(0, 3350, 17), reads):
                            self.assertEqual(actual, payload[pos:pos + 950])
                        self.assertEqual(vf.pread(len(payload), 0).size, 0)
                        with self.assertRaises(ValueError):
                            vf.pread(len(payload) - 1, 2)
            finally:
                vf.close()


if __name__ == "__main__":
    unittest.main()
