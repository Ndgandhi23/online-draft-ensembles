"""Causal update admission; all costs and benefit estimates are integer microseconds.

Call observe only AFTER scoring a completed request. reserve() authorizes one
bounded update and immediately debits its worst-case cost. The executor MUST
stop at that bound; a Python admission controller cannot interrupt a GPU kernel.
No refunds: equal-budget comparisons use admitted worst-case cost.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Observation:
    request_id: int
    accepted: int
    proposed: int


class BudgetController:
    def __init__(self, budget_us: int, update_cost_us: int, *, mode="degradation",
                 window=8, drop=0.05, period=8, min_payback=1.0):
        for name, value in (("budget_us", budget_us), ("update_cost_us", update_cost_us),
                            ("window", window), ("period", period)):
            if type(value) is not int or value < (0 if name == "budget_us" else 1):
                raise ValueError(name)
        if mode not in {"degradation", "periodic"}:
            raise ValueError("mode")
        if not math.isfinite(drop) or not 0 <= drop <= 1:
            raise ValueError("drop")
        if not math.isfinite(min_payback) or min_payback < 0:
            raise ValueError("min_payback")
        self.budget_us, self.update_cost_us = budget_us, update_cost_us
        self.mode, self.window, self.drop, self.period = mode, window, drop, period
        self.min_payback = min_payback
        self.spent_us = 0
        self._history = []
        self._last_reserved = None

    def observe(self, observation: Observation):
        o = observation
        if (type(o.request_id) is not int or o.request_id < 0 or
                (self._history and o.request_id <= self._history[-1].request_id)):
            raise ValueError("observations must have increasing completed request ids")
        if (type(o.accepted) is not int or type(o.proposed) is not int or
                o.proposed <= 0 or not 0 <= o.accepted <= o.proposed):
            raise ValueError("invalid acceptance counts")
        self._history.append(o)

    @property
    def remaining_us(self):
        return self.budget_us - self.spent_us

    def reserve(self, *, after_request_id: int, expected_saving_us: int) -> bool:
        """Saving forecast must be fitted on dev or completed history, never future labels.

        Periodic control ignores payback to provide the fixed schedule baseline.
        Degradation compares disjoint adjacent windows of completed observations.
        """
        if type(expected_saving_us) is not int or expected_saving_us < 0:
            raise ValueError("expected_saving_us")
        if not self._history or after_request_id != self._history[-1].request_id:
            raise ValueError("decision must follow latest completed request")
        if self._last_reserved == after_request_id or self.remaining_us < self.update_cost_us:
            return False
        n = len(self._history)
        if self.mode == "periodic":
            trigger = n % self.period == 0
        else:
            if n < 2 * self.window:
                return False
            old = self._history[-2*self.window:-self.window]
            new = self._history[-self.window:]
            rate = lambda xs: sum(x.accepted for x in xs) / sum(x.proposed for x in xs)
            trigger = (rate(old) - rate(new) >= self.drop and
                       expected_saving_us >= self.min_payback * self.update_cost_us)
        if not trigger:
            return False
        self.spent_us += self.update_cost_us
        self._last_reserved = after_request_id
        return True
