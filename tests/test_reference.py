"""Exhaustive checks on small models. Reproduce a case with pytest 'tests/test_reference.py::test_model[42]'."""

from __future__ import annotations

import math
import operator
import random
from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

import twofoil as tw

# Interpret the original trace directly, without the compiler, engine or semirings.
# Unsupported instructions fail loudly if the model generator is extended.
_OPS = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "MOD": operator.mod,
    "XOR": operator.xor,
    "BOR": operator.or_,
    "BAND": operator.and_,
    "LSHIFT": operator.lshift,
    "RSHIFT": operator.rshift,
    "EQ": operator.eq,
    "NE": operator.ne,
    "LE": operator.le,
    "LT": operator.lt,
    "LNOT": operator.not_,
    "LAND": lambda a, b: bool(a) and bool(b),
    "LOR": lambda a, b: bool(a) or bool(b),
    "WHERE": lambda cond, a, b: a if cond else b,
    "TUPLE": lambda *items: items,
}


def _enumerate(prog):
    choices = [node for node in prog.nodes if node.op == "CHOOSE"]
    branches = []
    prior = 1
    for node in choices:
        domain, weights = node.data
        if weights is None:
            weights = (1,) * len(domain)
        prior *= sum(weights)
        branches.append(tuple(zip(domain, weights)))
    joint = Counter()
    outputs = Counter()
    scores = {}
    for path in product(*branches):
        values = tuple(value for value, _ in path)
        mass = math.prod(weight for _, weight in path)
        env = {node.nid: v for node, v in zip(choices, values)}
        for node in prog.nodes:
            if node.op == "CONST":
                env[node.nid] = node.data
            elif node.op != "CHOOSE":
                env[node.nid] = _OPS[node.op](*(env[a] for a in node.args))
        if not all(env[r] for r in prog.requires):
            continue
        mass *= math.prod(env[w] for w in prog.weights)
        if mass:
            joint[values] += mass
            scores[values] = env.get(prog.output_nid)
            outputs[scores[values]] += mass
    return [node.name for node in choices], prior, joint, outputs, scores


def _model(seed):
    rng = random.Random(seed)
    p = rng.choice((2, 3))
    size = rng.randint(2, 4)
    xs = []
    for i in range(size):
        weights = None
        if rng.randrange(5) == 0:
            weights = [rng.randint(1, 4)] + [rng.randint(0, 4) for _ in range(p - 1)]
        xs.append(tw.choose(range(p), weights=weights, name=f"x{i}"))

    # Include multiple simultaneous equations, unused choices, guarded
    # constraints and terms that cancel in a linear expression.
    for _ in range(rng.randrange(4)):
        a, b = rng.sample(xs, 2)
        c = rng.choice(xs)
        target = rng.randrange(p)
        kind = rng.randrange(4)
        if kind == 0 and p == 2:
            tw.require((a ^ b ^ c) == target)
        elif kind <= 1:
            tw.require((a + b - rng.randint(0, 2) * c) % p == target)
        elif kind == 2:
            with tw.when(a == target):
                tw.require(b <= c)
        else:
            tw.require(a * b < target + 1)

    if rng.randrange(4) == 0:
        with tw.when(xs[-1] == 0):
            tw.weight(xs[0] + rng.choice((1, 2, 10**20)))

    output = rng.randrange(5)
    if output == 0:
        return None
    if output == 1:
        return 17
    if output == 2:
        return xs[-1]
    if output == 3:
        return xs[0], (xs[-1], sum(xs))
    return tw.where(xs[0] == 0, sum(xs), xs[-1] - xs[0])


def _normalize(counts):
    total = sum(counts.values())
    return {value: Fraction(mass, total) for value, mass in counts.items()}


def test_forest_contraction():
    def model():
        root = tw.choose(range(3))
        a = tw.choose([0, 1, 1, 2], weights=[0, 2, 3, 10**80])
        b = tw.choose(range(3))
        c = tw.choose(range(2))
        tw.choose(range(5))  # Isolated component
        tw.require(root <= a)
        tw.require(root + a < 4)  # Parallel constraint on the same edge
        tw.require(b <= root)
        with tw.when(a == 1):
            tw.require(c == 1)
        tw.require(b < 2)

    prog = tw.trace(model)
    total = sum(_enumerate(prog)[2].values())
    assert "treewidth 1" in tw.explain(prog)
    assert tw.count(prog) == tw.count(prog, use_crt=False) == total
    for mod in (1, 6, 17):
        assert tw.count(prog, mod=mod) == total % mod


def test_nested_walk_transitions():
    def model():
        height = 0
        for cap in (2, 2, 2, 3, 2):
            move = tw.choose([-1, 0, 0, 1], weights=[2, 0, 1, 3])
            with tw.when(move == -1), tw.when(height == 0):
                tw.require(False)
            height = height + move
            tw.require(height <= cap)
        tw.require(height == 1)

    prog = tw.trace(model)
    total = sum(_enumerate(prog)[2].values())
    assert "reusable integer transitions" in tw.explain(prog)
    assert tw.count(prog) == tw.count(prog, use_crt=False) == total
    for mod in (1, 6, 17):
        assert tw.count(prog, mod=mod) == total % mod


@pytest.mark.parametrize("seed", range(1000))
def test_model(seed):
    _check_queries(tw.trace(lambda: _model(seed)))


@pytest.mark.parametrize("seed", range(60))
def test_coset_model(seed):
    def model():
        rng = random.Random(seed)
        if seed % 2:
            q = rng.choice((4, 6, 8, 9, 12))
            a = tw.choose(range(q), name="a")
            b = tw.choose(reversed(range(q)), name="b", weights=[0, *range(1, q)])
            for _ in range(rng.randrange(1, 4)):
                tw.require((a * rng.randrange(q) - b * rng.randrange(q)) % q == rng.randrange(q))
            with tw.when(a == 1):
                tw.weight(b + 2)
            return a + b

        xs = tw.bits.bits(3, prefix="x")
        ys = tw.bits.bits(3, prefix="y")
        x = tw.bits.to_int(xs, msb_first=False)
        y = tw.bits.to_int(ys)
        gate = tw.choose((0, 1), weights=(2, 1), name="gate")
        if rng.randrange(2):
            tw.require(gate != rng.randrange(2))
        with tw.when(gate == 1):
            tw.require((x ^ y) == rng.randrange(8))
            tw.weight(1 + xs[1])
        with tw.when(~gate):
            tw.require(((x + rng.randrange(1, 5) * y) & 7) == rng.randrange(8))
        tw.require(((x >> 1) & 1) != ys[0])
        return x - y

    _check_queries(tw.trace(model))


def _check_queries(prog):
    names, prior, joint, outputs, scores = _enumerate(prog)
    total = sum(joint.values())
    assert tw.count(prog) == total
    assert tw.count(prog, use_crt=False) == total
    assert tw.count(prog, mod=7) == total % 7
    assert tw.gf(prog).terms == ({(): total} if total else {})
    assert tw.prob(prog, exact=True) == Fraction(total, prior)
    if prog.output_nid is not None:
        assert tw.dist(prog, exact=True) == _normalize(outputs)
    if outputs and isinstance(next(iter(outputs)), int):
        for optimize, extreme in ((tw.minimize, min), (tw.maximize, max)):
            result = optimize(prog)
            assert result.value == extreme(outputs)
            assert set(result.assignment) == set(names)
            witness = tuple(result.assignment[name] for name in names)
            assert scores[witness] == result.value

    assert tw.joint(prog, exact=True) == _normalize(joint)
    solutions = [tuple(s[name] for name in names) for s in tw.solutions(prog)]
    assert Counter(solutions) == Counter(joint.keys())
    marginals = {name: Counter() for name in names} if joint else {}
    for values, mass in joint.items():
        for name, value in zip(names, values):
            marginals[name][value] += mass
    assert tw.marginals(prog, exact=True) == {
        name: _normalize(counts) for name, counts in marginals.items()
    }


@pytest.mark.parametrize("seed", range(30))
def test_generating_function(seed):
    def model(mark=False):
        rng = random.Random(seed)
        xs = [tw.choose(range(3), name=f"x{i}") for i in range(4)]
        tw.require(sum(rng.choice((1, 2)) * x for x in xs) % 3 == rng.randrange(3))
        tw.weight(rng.choice(xs) + rng.randint(1, 5))
        if mark:
            for x in xs:
                with tw.when(x == 0):
                    tw.weight(tw.symbol("u"))
                with tw.when(x == 1):
                    tw.weight(tw.symbol("v"))

    # Recover the coefficient of each monomial directly from digit counts.
    _, _, joint, _, _ = _enumerate(tw.trace(model))
    expected = Counter()
    for values, mass in joint.items():
        powers = (("u", values.count(0)), ("v", values.count(1)))
        expected[tuple((var, n) for var, n in powers if n)] += mass
    assert tw.gf(lambda: model(mark=True)).terms == dict(expected)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("op", ["ADD", "XOR"])
def test_independent_folds(seed, op):
    def model():
        rng = random.Random(seed)
        acc = 0
        for i in range(8):
            domain = rng.sample(range(8), 2)
            weights = (1, rng.randint(1, 100))
            x = tw.choose(domain, weights=weights, name=f"x{i}")
            acc = _OPS[op](acc, x)
        return acc

    prog = tw.trace(model)
    assert tw.plan(prog).ntt_fastpath[0] == op
    _, _, _, outputs, _ = _enumerate(prog)
    assert tw.dist(prog, exact=True) == _normalize(outputs)
