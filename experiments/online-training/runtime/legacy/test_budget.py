import unittest
from budget import BudgetController, Observation


class BudgetTests(unittest.TestCase):
    def test_causal_prefix_and_payback(self):
        c = BudgetController(30, 10, window=2, drop=.2)
        with self.assertRaises(ValueError):
            c.reserve(after_request_id=0, expected_saving_us=100)
        for i, a in enumerate([10, 10, 5, 5]):
            c.observe(Observation(i, a, 10))
            if i < 3:
                self.assertFalse(c.reserve(after_request_id=i, expected_saving_us=100))
        with self.assertRaises(ValueError):
            c.reserve(after_request_id=4, expected_saving_us=100)
        self.assertFalse(c.reserve(after_request_id=3, expected_saving_us=9))
        self.assertTrue(c.reserve(after_request_id=3, expected_saving_us=10))
        self.assertFalse(c.reserve(after_request_id=3, expected_saving_us=100))
        with self.assertRaises(ValueError):
            c.observe(Observation(3, 5, 10))

    def test_fixed_budget_never_overspends(self):
        c = BudgetController(25, 10, mode="periodic", period=1)
        decisions = []
        for i in range(100):
            c.observe(Observation(i, 5, 10))
            decisions.append(c.reserve(after_request_id=i, expected_saving_us=0))
            self.assertGreaterEqual(c.remaining_us, 0)
        self.assertEqual(sum(decisions), 2)
        self.assertEqual(c.spent_us, 20)

    def test_identical_prefix_same_decision(self):
        controllers = [BudgetController(10, 10, window=1, drop=.1) for _ in range(2)]
        for c in controllers:
            c.observe(Observation(0, 9, 10))
            c.observe(Observation(1, 4, 10))
        self.assertEqual(*[c.reserve(after_request_id=1, expected_saving_us=10)
                           for c in controllers])

    def test_units_and_invalid_counts(self):
        for kwargs in ({"budget_us": -1}, {"update_cost_us": 0},
                       {"budget_us": 1.5}, {"drop": float("nan")}):
            args = dict(budget_us=10, update_cost_us=1)
            args.update(kwargs)
            with self.assertRaises(ValueError):
                BudgetController(**args)
        c = BudgetController(10, 1)
        with self.assertRaises(ValueError):
            c.observe(Observation(0, 11, 10))


if __name__ == "__main__":
    unittest.main()
