import json
import unittest
from replay import ReplaySampler


class ReplayTests(unittest.TestCase):
    def test_causal_and_capacity(self):
        s = ReplaySampler(3, 5)
        for step in range(10):
            draws, _ = s.sample(13, step)
            self.assertTrue(all(t.step < step for t in draws))
            s.ingest(str(step), 4, step)
            self.assertLessEqual(len(s.recent), 3)
            self.assertLessEqual(len(s.reservoir), 5)
        self.assertEqual([t.offset for t in s.recent], [1, 2, 3])
        # Even accidentally ingested current/future records cannot be sampled.
        self.assertTrue(all(t.step < 5 for t in s.sample(20, 5)[0]))
        with self.assertRaises(ValueError): s.ingest('old', 1, 1)

    def test_resume(self):
        a = ReplaySampler(9, 11, age_scale=3, seed=47)
        for i in range(10): a.ingest(str(i), i, i)
        a.sample(31, 11)
        b = ReplaySampler.from_state_dict(json.loads(json.dumps(a.state_dict())))
        for i in range(10, 20):
            self.assertEqual(a.sample(31, i), b.sample(31, i))
            a.ingest(str(i), 7, i)
            b.ingest(str(i), 7, i)
        self.assertEqual(a.state_dict(), b.state_dict())

    def test_budgets_duplicates_and_empty(self):
        for scale in (None, 0.001, 10, 100):
            s = ReplaySampler(3, 3, age_scale=scale)
            self.assertEqual(s.sample(8, 0)[1]['shortfall'], 8)
            s.ingest('one', 1, 0)
            tokens, stats = s.sample(8, 1)
            self.assertEqual(len(tokens), 8)
            self.assertEqual(stats['duplicate_tokens'], 7)
            self.assertEqual(stats['effective_sample_count'], 1)
            self.assertEqual(stats['recent_draws'], 4)
            self.assertEqual(stats['reservoir_draws'], 4)
            self.assertEqual(s.sample(0, 1)[0], [])
        s = ReplaySampler(0, 0)
        s.ingest('x', 12, 0)
        self.assertEqual(s.sample(5, 1)[1]['shortfall'], 5)
        self.assertEqual(s.seen, 12)

    def test_version_proxy_and_fallback(self):
        s = ReplaySampler(0, 10, max_version_lag=1)
        s.ingest('x', 2, 0, model_version=4)
        self.assertEqual(s.sample(4, 1, model_version=3)[0], [])
        self.assertEqual(len(s.sample(4, 1, model_version=5)[0]), 4)
        self.assertEqual(s.sample(4, 1, model_version=6)[0], [])
        self.assertEqual(s.sample(4, 1, model_version=5)[1]['recent_draws'], 0)

    def test_validation(self):
        for kw in ({'recent_capacity': -1}, {'age_scale': 0}, {'recent_fraction': 2}):
            with self.assertRaises(ValueError): ReplaySampler(**kw)
        with self.assertRaises(ValueError): ReplaySampler().sample(-1, 0)
        with self.assertRaises(ValueError): ReplaySampler().ingest('x', -1, 0)


if __name__ == '__main__': unittest.main()
