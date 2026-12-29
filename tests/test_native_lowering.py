"""Check that integer bytecode lowering preserves Python distribution keys."""

from fractions import Fraction

import pytest

import twofoil as tw
from twofoil import native


@pytest.mark.parametrize(
    ("model", "key_type"),
    [
        (lambda: tw.where(tw.choose((0, 1)), True, False), bool),
        (lambda: (tw.choose((0, 1)) == 0) & (tw.choose((0, 1)) == 1), bool),
        (lambda: (tw.choose((False, True)) | False) ^ True, bool),
        (lambda: tw.bits.sbox(tw.choose((0, 1)), (True, False)), bool),
        (lambda: tw.choose((False, True)) ^ 1, int),
    ],
)
def test_output_type(model, key_type):
    spec = native.compile_native_spec(tw.plan(model, backend="frontier"))
    assert spec is not None and spec.out_is_bool is (key_type is bool)
    if tw.native_available():
        with tw.use_native(False):
            expected = tw.dist(model, backend="frontier", exact=True)
        with tw.use_native(True):
            actual = tw.dist(model, backend="native", exact=True)
        assert actual == expected
        # Equality alone does not distinguish {False, True} and {0, 1}.
        assert all(type(value) is key_type for value in actual)


def test_mixed_type_output_stays_on_python():
    def model():
        return tw.where(tw.choose((0, 1)), True, 3)

    assert native.compile_native_spec(tw.plan(model, backend="frontier")) is None
    with tw.use_native(True):
        assert {type(v) for v in tw.dist(model, backend="frontier")} == {bool, int}


def test_unrepresentable_fused_register_falls_back(monkeypatch):
    plan = tw.plan(lambda: (tw.choose((1, 2)) + 1) * 3, backend="frontier")
    assert native.compile_native_spec(plan) is not None
    # Shrink the register limit instead of constructing a 65,537-node expression.
    monkeypatch.setattr(native, "_MAX_REGISTERS", 2)
    assert native.compile_native_spec(plan) is None


def test_sliced_batch_declines_invalid_inputs_and_older_extension(monkeypatch):
    class Legacy:
        @staticmethod
        def run_sliced_scalar(specs, weights, upper_bound, mod_p, require_nonneg, max_frontier_states):
            pytest.fail("legacy extension cannot honor a worker limit")

    monkeypatch.setattr(native, "get_native_module", lambda: Legacy)
    plan = tw.plan(lambda: tw.choose(range(3)), keep_output=False, backend="frontier")
    assert native.run_native_sliced_scalar_batch([], []) is None
    assert native.run_native_sliced_scalar_batch([plan], []) is None
    assert native.run_native_sliced_scalar_batch([plan], [-1]) is None
    assert native.run_native_sliced_scalar_batch([plan], [1], workers=2) is None


@pytest.mark.skipif(not tw.native_available(), reason="requires optional Rust extension")
def test_scaled_prior_after_elimination():
    def model():
        x = tw.choose((0, 1), weights=(Fraction(1, 5), Fraction(4, 5)))
        y = tw.choose((0, 1), weights=(Fraction(1, 3), Fraction(2, 3)))
        tw.require((x ^ y) == 1)
        return y

    assert any(step.node.op == "PRIOR" for step in tw.plan(model, backend="frontier").steps)
    with tw.use_native(True):
        assert tw.prob(model, backend="native", exact=True) == Fraction(2, 5)
        assert tw.dist(model, backend="native", exact=True) == {0: Fraction(2, 3), 1: Fraction(1, 3)}
