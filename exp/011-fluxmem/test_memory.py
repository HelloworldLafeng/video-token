"""Synthetic comparisons with unmodified upstream process_memory_streaming, no model or video."""
import os
from pathlib import Path
import unittest

import upstream

try:
    import torch
except ImportError:
    torch = None


SOURCE = Path(os.getenv("FLUXMEM_TEST_SOURCE", upstream.CACHE))


def batch(cls, x):
    from memory011 import CELLS, SIDE, policy
    n = len(x) * CELLS
    rows = torch.arange(n)
    pos = torch.stack((rows // CELLS, rows // SIDE % SIDE, rows % SIDE))
    pos = torch.nn.functional.pad(pos, (1, 1))[:, None]
    emb = torch.zeros(3, 1, n + 2, 1)
    ids = torch.zeros(1, n+2, dtype=torch.long)
    ids[0, 0], ids[0, -1] = 1, 2
    data = torch.nn.functional.pad(x.flatten(0, 1), (0, 0, 1, 1))[None]
    result = policy(cls).process_memory_streaming(data, pos, (emb, emb), ids, torch.tensor([[len(x), SIDE, SIDE]]))
    return result[0][0, 1:-1], result[4][0][1:-1] - 1


@unittest.skipUnless(torch is not None and (SOURCE / "fluxmem.py").exists(), "prepare FluxMem source and torch")
class Equivalence(unittest.TestCase):
    def test_incremental(self):
        from memory011 import StreamMemory, CELLS, SHORT, MID
        cls = upstream.load_class(SOURCE)
        prev = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev)
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(42)
        for dtype in (torch.float32, torch.float16):
            x = torch.randn(SHORT+MID+7, CELLS, 32, generator=g).to(dtype)
            x[4:7] = x[3].clone()  # complete drops as well as partially kept frames
            mem = StreamMemory(cls)
            for end in (1, SHORT, SHORT+1, 16, 32, 47, 63, SHORT+MID, SHORT+MID+1, len(x)):
                mem.append(x[mem.seen:end])
                if end not in (1, SHORT+1, SHORT+MID, len(x)):
                    continue
                got, sizes = mem.read()
                expected, positions = batch(cls, x[:end])
                actual = torch.cat([c + i * CELLS for i, _, c in [*mem.long, *mem.mid]] +
                                   [mem.ids[0] + i * CELLS for i, *_ in mem.short])
                self.assertTrue(torch.equal(positions, actual), (dtype, end))
                self.assertTrue(torch.equal(expected, got), (dtype, end))
                self.assertEqual(sizes["visual_tokens"], len(positions))
                self.assertEqual(sizes["short_tokens"], min(SHORT, end)*CELLS)
                self.assertTrue(torch.equal(mem.read()[0], got))
            self.assertTrue(any(len(c) == 0 for _, _, c in mem.long))
            self.assertTrue(any(len(c) > 0 and not torch.equal(z, x[i, c]) for i, z, c in mem.long))


if __name__ == "__main__":
    unittest.main()
