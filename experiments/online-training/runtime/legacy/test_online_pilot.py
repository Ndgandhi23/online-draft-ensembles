import unittest
from replay import TokenRef
from run_online_pilot import group_draws


class IntegrationMaskTests(unittest.TestCase):
    def test_preserves_duplicate_response_positions(self):
        t = TokenRef('r', 1, 0, 0)
        self.assertEqual(group_draws([t, t], {'r': (('split', 3), [7, 9])}, 1), {('split', 3): [9, 9]})

    def test_rejects_future_and_outside_mask(self):
        registry = {'r': (('split', 3), [7, 9])}
        with self.assertRaises(ValueError): group_draws([TokenRef('r', 0, 1, 0)], registry, 1)
        with self.assertRaises(ValueError): group_draws([TokenRef('r', 2, 0, 0)], registry, 1)


if __name__ == '__main__': unittest.main()
