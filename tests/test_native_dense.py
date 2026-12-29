"""Dense tensor contraction with and without the optional Rust extension."""

from fractions import Fraction

import pytest

import twofoil as tw
from test_reference import _enumerate, _model, _normalize


@pytest.fixture(params=[False, True], ids=["python", "rust"])
def native(request):
    if request.param and not tw.native_available():
        pytest.skip("optional Rust extension unavailable")
    with tw.use_native(request.param):
        yield request.param


@pytest.mark.parametrize("seed", [0, 1, 3, 6, 8, 14, 17, 34, 42, 50, 65, 112])
def test_dense_reference(native, seed):
    prog = tw.trace(lambda: _model(seed))
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())
    assert tw.count(prog, backend="dense") == total
    assert tw.count(prog, backend="dense", mod=6) == total % 6
    assert tw.prob(prog, backend="dense", exact=True) == Fraction(total, prior)
    assert tw.prob(prog, backend="dense") == pytest.approx(total / prior)
    if prog.output_nid is not None:
        expected = _normalize(outputs)
        assert tw.dist(prog, backend="dense", exact=True) == expected
        assert tw.dist(prog, backend="dense") == pytest.approx(expected)


def test_dense_engines(native):
    def model():
        a = tw.choose((0, 0, 1, 2), weights=(1, 2, 3, 0))
        b = tw.choose(range(3))
        c = tw.choose(range(4))
        tw.weight(a + b + 1)
        tw.weight(b + c + 1)
        return c, (a, c)

    prog = tw.trace(model)
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())
    cases = [
        (tw.count, {}, total, "rust_dense_u128"),
        (tw.count, {"mod": 17}, total % 17, "rust_dense_modp"),
        (tw.prob, {"exact": True}, Fraction(total, prior), "rust_dense_u128"),
        (tw.prob, {}, pytest.approx(total / prior), "rust_dense_faer"),
        (tw.dist, {"exact": True}, _normalize(outputs), "rust_dense_u128"),
        (tw.dist, {}, pytest.approx(_normalize(outputs)), "rust_dense_faer"),
    ]
    for query, kwargs, expected, engine in cases:
        result, stats = query(prog, backend="dense", return_stats=True, **kwargs)
        assert result == expected
        assert stats.execution_engine == (engine if native else "python")


def test_dense_crt_and_rational_scale(native):
    mass = (1 << 55) + 13

    def model():
        for _ in range(5):
            tw.choose((1, 2), weights=(mass, mass - 1))
        return tw.choose((0, 1), weights=(Fraction(1, 3), Fraction(1, 6)))

    result, stats = tw.count(model, backend="dense", return_stats=True)
    assert result == Fraction((2 * mass - 1) ** 5, 2)
    assert stats.execution_engine == ("rust_dense_crt" if native else "python")
    assert tw.prob(model, backend="dense", exact=True) == 1
    assert tw.dist(model, backend="dense", exact=True) == {
        0: Fraction(2, 3), 1: Fraction(1, 3)
    }


def test_dense_rational_choice_as_weight(native):
    def model():
        x = tw.choose((Fraction(1, 4), Fraction(1, 2)))
        tw.weight(x)
        return x

    assert tw.count(model, backend="dense") == Fraction(3, 4)


@pytest.mark.parametrize("scale", [10**400, Fraction(1, 10**400)])
def test_dense_normalizes_before_rounding(native, scale):
    def model():
        return tw.choose((0, 1), weights=(scale, 3 * scale))

    assert tw.prob(model, backend="dense") == 1.0
    assert tw.dist(model, backend="dense") == {0: 0.25, 1: 0.75}


def test_dense_underflow_falls_back_to_exact(native):
    def model():
        x = tw.choose((0, 1), weights=(1, 10**400))
        y = tw.choose((0, 1), weights=(10**400, 1))
        tw.require(x == y)
        return x

    assert tw.dist(model, backend="dense") == {0: 0.5, 1: 0.5}


def test_dense_single_axis_guard_and_missing_output(native):
    def model():
        return tw.choose(range(3))

    for query in (tw.count, tw.prob, tw.dist):
        with pytest.raises(tw.FrontierTooWideError) as err:
            query(model, backend="dense", max_frontier_states=2)
        assert err.value.actual_frontier_states == 3
    with pytest.raises(ValueError, match="keep_output"):
        tw.run_dense_dist(tw.compile_dense_plan(model))
    with pytest.raises(ValueError, match="return a value"):
        tw.run_dense_dist(tw.compile_dense_plan(lambda: None, keep_output=True))
    with pytest.raises(ValueError, match="positive"):
        tw.run_dense_count(tw.compile_dense_plan(model), mod=0)


def test_dense_native_validates_shapes():
    rust = pytest.importorskip("_twofoil_native")
    tensors = [([0], [1, 2])]
    assert rust.contract_dense_f64([], [], [], []) == ([], [1.0], 1)
    with pytest.raises(RuntimeError, match="TENSOR_TOO_LARGE"):
        rust.contract_dense_f64(tensors, [2], [], [], max_entries=1)
    with pytest.raises(ValueError, match="plan"):
        rust.contract_dense_f64(tensors * 2, [2], [], [])
    with pytest.raises(ValueError, match="shape"):
        rust.contract_dense_exact(tensors, [3], [], [], 10)
    with pytest.raises(ValueError, match="shape"):
        rust.contract_dense_exact(tensors, [2], [], [0, 0], 10)
    with pytest.raises(ValueError, match="positive"):
        rust.contract_dense_exact(tensors, [2], [], [], 10, mod_p=0)
