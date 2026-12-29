"""The optional execution engine must agree with the original trace."""

from fractions import Fraction

import pytest

import twofoil as tw
from tests.test_reference import _enumerate, _model, _normalize
from twofoil.ntt import ntt_convolve_many


requires_rust = pytest.mark.skipif(not tw.native_available(), reason="optional Rust extension")


def test_native_selection_and_context():
    def model():
        return tw.choose(range(4)) * 2

    initial = tw.is_native_enabled()
    with tw.use_native(False):
        assert not tw.native_info()["enabled"]
        assert tw.count(model, backend="frontier", return_stats=True)[1].execution_engine == "python"
        for query in (tw.count, tw.prob, tw.dist):
            with pytest.raises(RuntimeError, match="disabled|not installed"):
                query(model, backend="native")
        with tw.use_native(True):
            assert tw.is_native_enabled() == tw.NATIVE_AVAILABLE
        assert not tw.is_native_enabled()
    assert tw.is_native_enabled() == initial
    for backend in ("dense", "native"):
        plan = tw.plan(model, backend=backend)
        assert [c.name for c in plan.backend_candidates if c.selected] == [backend]
        assert f"* {backend}:" in tw.explain(model, backend=backend)
        for query in (tw.gf, tw.sample, tw.marginals):
            with pytest.raises(ValueError, match="does not support"):
                query(model, backend=backend)
    with pytest.raises(ValueError, match="slicing"):
        tw.count(model, backend="dense", slicing="auto")


def test_fallback_on_large_values_and_nested_output():
    def model():
        x = tw.choose([1 << 40, 1 << 41])
        return x * x

    expected = {1 << 80: Fraction(1, 2), 1 << 82: Fraction(1, 2)}
    assert tw.dist(model, backend="frontier", exact=True) == expected
    assert tw.dist(lambda: (model(), 3), exact=True) == {(x, 3): p for x, p in expected.items()}
    if tw.native_available():
        with pytest.raises(RuntimeError, match="not eligible"):
            tw.dist(model, backend="native")


def test_dynamic_fraction_uses_exact_fallback():
    def model():
        x = tw.choose(range(2))
        tw.weight(x + Fraction(1, 3))
        return x

    assert tw.prob(model, backend="frontier", exact=True) == Fraction(5, 6)
    assert tw.dist(model, backend="frontier", exact=True) == {0: Fraction(1, 5), 1: Fraction(4, 5)}


@pytest.mark.parametrize("enabled", [False, True])
def test_ntt_validates_length_before_dispatch(enabled):
    with tw.use_native(enabled):
        with pytest.raises(ValueError, match="NTT length 32"):
            ntt_convolve_many([[1] * 9] * 2, mod=17)
        assert ntt_convolve_many([[1] * 9] * 2) == [*range(1, 10), *range(8, 0, -1)]


@requires_rust
@pytest.mark.parametrize("seed", [4, 6, 9, 10, 11, 12, 13, 14, 16, 17, 19, 23, 27, 30, 31])
def test_native_reference(seed):
    prog = tw.trace(lambda: _model(seed))
    _, prior, joint, outputs, _ = _enumerate(prog)
    total = sum(joint.values())
    assert tw.count(prog, backend="native") == total
    assert tw.count(prog, backend="native", mod=6) == total % 6
    assert tw.prob(prog, backend="native", exact=True) == Fraction(total, prior)
    if prog.output_nid is not None:
        assert tw.dist(prog, backend="native", exact=True) == _normalize(outputs)


@requires_rust
def test_multi_chunk_crt_and_bigint():
    mass = (1 << 55) + 3

    def model():
        for _ in range(5):
            tw.choose([0, 1], weights=[mass, 1])
        return tw.choose([0, 0, 1, 2], weights=[1, 1, 1, 0])

    total = 3 * (mass + 1) ** 5
    for flag, engine in [(True, "rust_crt_4x62"), ("auto", "rust_crt_4x62"), (False, "rust_bigint")]:
        value, stats = tw.count(model, backend="native", use_crt=flag, return_stats=True)
        assert value == total
        assert stats.execution_engine == engine
    for mod in [1, 6, 17, (1 << 63) - 1]:
        value, stats = tw.count(model, backend="native", mod=mod, return_stats=True)
        assert value == total % mod
        assert stats.execution_engine == "rust_modp"
    dist, stats = tw.dist(model, backend="native", exact=True, return_stats=True)
    assert dist == {0: Fraction(2, 3), 1: Fraction(1, 3)}
    assert stats.execution_engine == "rust_crt_4x62"
    with pytest.raises(ValueError, match="use_crt"):
        tw.count(model, backend="native", use_crt="invalid")


@requires_rust
def test_signed_weights_and_parallel_slices():
    def model():
        x = tw.choose(range(3), name="x")
        tw.weight(x - 3)

    assert tw.count(model, backend="native") == -6
    with pytest.raises(ValueError, match="nonnegative"):
        tw.prob(model, backend="native", exact=True)
    for mod, expected in [(None, -6), (5, 4)]:
        value, stats = tw.count(
            model, backend="native", mod=mod, slice_vars=["x"], workers=2, return_stats=True
        )
        assert value == expected
        assert stats.execution_engine == "rust_sliced_rayon"
        assert stats.num_slices == 3
        assert stats.estimated_memory_mb > 0
    with tw.use_native(False):
        value, stats = tw.count(model, slice_vars=["x"], workers=2, return_stats=True)
        assert value == -6
        assert stats.execution_engine == "python"


@requires_rust
def test_native_guarded_weight():
    def model():
        x = tw.choose((0, 1))
        with tw.when(x == 1):
            tw.weight(x + 1)
        return x

    assert tw.prob(model, backend="native", exact=True) == Fraction(3, 2)
    assert tw.dist(model, backend="native", exact=True) == {0: Fraction(1, 3), 1: Fraction(2, 3)}


@requires_rust
@pytest.mark.parametrize("workers", [1, 2])
def test_native_rational_slices(workers):
    def model():
        x = tw.choose((0, 1), name="x")
        y = tw.choose((0, 1), weights=[Fraction(1, 3), Fraction(1, 5)])
        tw.weight(Fraction(1, 7))
        tw.require(y <= x)
        return x

    for query, expected in [(tw.prob, Fraction(13, 112)), (tw.dist, {0: Fraction(5, 13), 1: Fraction(8, 13)})]:
        value, stats = query(
            model, backend="native", slice_vars=["x"], workers=workers, exact=True, return_stats=True
        )
        assert value == expected
        assert stats.execution_engine == "rust_u128"
        assert stats.num_slices == 2


@requires_rust
def test_native_input_errors():
    import _twofoil_native as rust

    with pytest.raises(ValueError, match="Missing"):
        rust.run_frontier({})
    spec = dict(steps=[], final_ranges=[], prior_tables=[], lut_tables=[])
    for options in (dict(mode="modp"), dict(mod_p=0), dict(mode="crt"), dict(mode="unknown")):
        with pytest.raises(ValueError):
            rust.run_frontier(spec, **options)
    with pytest.raises(ValueError):
        rust.run_sliced_scalar([spec], [])
    with pytest.raises(ValueError):
        rust.garner_reconstruct([1], [3, 5])
