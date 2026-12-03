"""Regression coverage for physical page runs and staged tail writes."""

import unittest

import torch

from paged_kv import PagedKVCache, RunPagedKVCache


class PageRunsTest(unittest.TestCase):
    def setUp(self):
        self.old = PagedKVCache(2, 2, 8, block_tokens=4, num_blocks=16, device="cpu", reuse_page_views=True)
        self.new = RunPagedKVCache(2, 2, 8, block_tokens=4, num_blocks=16, device="cpu", reuse_page_views=True)

    def append(self, sequence, count, offset):
        values = torch.arange(count * 16, dtype=torch.float32).reshape(1, 2, count, 8) + offset
        old_steps = [self.old.concat_layer(sequence, layer, values + layer, -values - layer) for layer in range(2)]
        self.old.append_all(sequence, old_steps, count)
        if count == 1 and self.new.sequence_length(sequence):
            with self.new.reserve_token(sequence) as (_, position, spans):
                new_steps = [self.new.write_layer(layer, position, spans, values + layer, -values - layer)
                             for layer in range(2)]
                for old_pair, new_pair in zip(old_steps, new_steps):
                    for old, new in zip(old_pair, new_pair):
                        torch.testing.assert_close(old, new, atol=0, rtol=0)
        else:
            new_steps = [self.new.concat_layer(sequence, layer, values + layer, -values - layer) for layer in range(2)]
            self.new.append_all(sequence, new_steps, count)
        self.assert_cache_equal(sequence)

    def assert_cache_equal(self, sequence):
        self.assertEqual(self.old.sequence_length(sequence), self.new.sequence_length(sequence))
        for old_pair, new_pair in zip(self.old.gather_all(sequence), self.new.gather_all(sequence)):
            for old, new in zip(old_pair, new_pair):
                torch.testing.assert_close(old, new, atol=0, rtol=0)

    def test_contiguous_page_run_returns_pool_view(self):
        self.append("main", 4, 100)
        with self.new.reserve_token("main") as (_, position, spans):
            self.assertEqual(spans, [(0, 5)])
            new = torch.zeros((1, 2, 1, 8))
            for layer in range(2):
                keys, values = self.new.write_layer(layer, position, spans, new, new)
                self.assertEqual(keys.untyped_storage().data_ptr(), self.new.k_pool.untyped_storage().data_ptr())
                self.assertEqual(values.untyped_storage().data_ptr(), self.new.v_pool.untyped_storage().data_ptr())

    def test_fragmentation_prefix_sharing_and_sequence_reuse(self):
        self.append("main", 4, 10)
        self.append("unrelated", 4, 100)
        self.append("main", 1, 200)
        for pool in (self.old, self.new):
            self.assertEqual(pool.fork("main", "child"), (1, 1))
        self.append("child", 1, 300)
        self.append("main", 1, 400)
        self.assert_cache_equal("child")
        for pool in (self.old, self.new):
            pool.free("child")
            pool.free("unrelated")
        self.append("child", 5, 500)
        self.append("child", 1, 600)
        self.append("main", 6, 700)
        self.append("main", 1, 800)

    def test_partial_and_new_page_rollback_leave_cache_unchanged(self):
        for offset, length in ((10, 4), (20, 3)):
            sequence = f"seq-{length}"
            self.append(sequence, length, offset)
            table = self.new.tables[sequence].copy()
            refs, free_blocks = self.new.ref.copy(), self.new.free_blocks.copy()
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with self.new.reserve_token(sequence) as (_, position, spans):
                    new = torch.ones((1, 2, 1, 8))
                    self.new.write_layer(0, position, spans, new, new)
                    raise RuntimeError("interrupted")
            self.assertEqual(self.new.tables[sequence], table)
            self.assertEqual(self.new.ref, refs)
            self.assertEqual(self.new.free_blocks, free_blocks)
            self.assert_cache_equal(sequence)
            self.append(sequence, 1, offset + 1000)

    def test_failed_prefill_copies_do_not_claim_free_pages(self):
        free = self.new.free_blocks.copy()
        valid = torch.zeros((1, 2, 5, 8))
        bad = torch.zeros((1, 2, 3, 8))
        with self.assertRaises(RuntimeError):
            self.new.append_all("main", [(valid, valid), (valid, bad)], 5)
        self.assertNotIn("main", self.new.tables)
        self.assertEqual(self.new.free_blocks, free)
        self.assertFalse(any(self.new.ref))
        self.append("main", 5, 99)


if __name__ == "__main__":
    unittest.main()
