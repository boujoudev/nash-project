from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass
class Operator:
    name: str
    kind: str                       # "crossover" | "mutation" | "de"
    fn: Callable                    # fn(problem, pop, fit, targets, mates, rng) -> children


class Problem:
    """Minimisation problem + its operator set (the strategies of the game)."""
    name = "problem"
    family = "generic"
    pop_size = 100
    budget = 100_000
    operators: list = []
    classic_mix: dict = {}          # {operator index: probability} for the 'Classic GA' reference
    target = 0.0                    # success threshold on error()

    def init_population(self, n, rng): raise NotImplementedError
    def evaluate(self, pop): raise NotImplementedError
    def repair(self, children): return children
    def error(self, best_fitness): raise NotImplementedError
    @property
    def error_unit(self): return ""
