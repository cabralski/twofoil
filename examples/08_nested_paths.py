"""Checked end-to-end benchmarks. Run with --memory for a separate allocation pass."""

from __future__ import annotations

import argparse
import gc
import tracemalloc
from collections import Counter
from fractions import Fraction
from functools import partial
from statistics import median
from time import perf_counter

import twofoil as tw


def routes(depth):
    """An active junction selects left, right or both. Inactive subtrees are all zero."""
    def visit(level, active):
        mask = tw.choose(range(4))
        tw.require((mask != 0) == active)
        if level:
            visit(level - 1, (mask & 1) != 0)
            visit(level - 1, (mask & 2) != 0)

    visit(depth, True)


def route_count(depth):
    ways = 3
    for _ in range(depth):
        ways = 2 * ways + ways * ways
    return ways


def walk(rounds):
    """Return to base. Only uphill steps allow a boost, subject to a height check."""
    height = 0
    for _ in range(rounds):
        step = tw.choose(range(-2, 3))
        boost = tw.choose(range(3))
        with tw.when(step <= 0):
            tw.require(boost == 0)
        with tw.when(step > 0), tw.when(boost > 0):
            tw.require(boost <= height)
        height = height + step + boost
        tw.require(height >= 0)
        tw.require(height <= 32)
    tw.require(height == 0)


def walk_count(rounds):
    ways = {0: 1}
    for _ in range(rounds):
        nxt = Counter()
        for height, count in ways.items():
            for step in range(-2, 3):
                for boost in range(1 + min(2, height) if step > 0 else 1):
                    end = height + step + boost
                    if 0 <= end <= 32:
                        nxt[end] += count
        ways = nxt
    return ways[0]


def expedition(rounds):
    """Observe a price, buy supplies, then discover their random payoff."""
    coins = 8
    for i in range(rounds):
        price = tw.choose((1, 3, 5))
        units = tw.decide(range(3), name=f"buy_{i}")
        remaining = coins - price * units
        tw.require(remaining >= 0)
        payoff = tw.choose((0, 3, 6), weights=(1, 2, 1))
        total = remaining + units * payoff
        coins = tw.where(total > 30, 30, total)
    return coins


def expedition_result(rounds):
    # Scale by 12 per round (three prices and four payoff tickets).
    values = list(range(31))
    policy = []
    for _ in range(rounds):
        nxt = [0] * 31
        first_price = []
        for coins in range(31):
            for price in (1, 3, 5):
                scores = [
                    sum(values[min(30, coins + n * (p - price))] for p in (0, 3, 3, 6))
                    for n in range(3) if price * n <= coins
                ]
                nxt[coins] += max(scores)
                if price == 1:
                    first_price.append(scores.index(max(scores)))
        policy.append(first_price)
        values = nxt
    coins = 8
    decisions = {}
    for i, actions in enumerate(reversed(policy)):
        decisions[f"buy_{i}"] = actions[coins]
        coins -= actions[coins]  # First valid price and payoff are 1 and 0.
    return tw.BestResult(Fraction(values[8], 12**rounds), decisions, coins)


def benchmark(name, run, expected, repeat, memory):
    times = []
    for _ in range(1 if memory else repeat):
        gc.collect()
        if memory:
            tracemalloc.start()
        start = perf_counter()
        result = run()
        times.append(perf_counter() - start)
        if memory:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        if result != expected:
            raise AssertionError((name, result, expected))
    metric = f"{peak / 1024**2:.3f} MiB" if memory else f"{median(times) * 1000:.3f} ms"
    print(f"{name:20} {metric:>14}  checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--large", action="store_true", help="Run deeper trees and longer horizons")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for name, query, model, size, reference in [
        ("routes", tw.count, routes, 10 if args.large else 6, route_count),
        ("walk", tw.count, walk, 1000 if args.large else 80, walk_count),
        ("expedition", tw.best, expedition, 256 if args.large else 16, expedition_result),
    ]:
        run = partial(query, partial(model, size))
        benchmark(f"{name}({size})", run, reference(size), args.repeat, args.memory)
