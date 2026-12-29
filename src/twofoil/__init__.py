"""twofoil: Exact tensor-network & frontier-DP compiler for Python, inspired by Arithmetic Tensor Geometry.

The dual-vector foil from Death's End irreversibly flattens 3D space into a 2D plane—
echoing tensor flattening across cuts and the planar geometry of Arithmetic Tensor Geometry.
"""

from twofoil import bits, graph, grid, regex
from twofoil.abelian import SuccessiveDigitSpec, abelian_cut_rank, successive_digits
from twofoil.compiler import BypassWire, CompiledPlan
from twofoil.engine import BestResult
from twofoil.geometry import (
    SweepLayout,
    gaussian_cut_integral,
    geometric_sweep_order,
    half_perimeter,
    matroid_capacity,
    rank_lower_bound,
    shared_index_cost,
)
from twofoil.ir import (
    Expr,
    TracedProgram,
    choose,
    decide,
    flip,
    observe,
    pack,
    require,
    symbol,
    table,
    trace,
    weight,
    when,
    where,
)
from twofoil.ntt import (
    NTT_PRIMES,
    crt_reconstruct,
    ntt,
    ntt_convolve,
    ntt_convolve_many,
    wht,
    xor_convolve_many,
)
from twofoil.queries import (
    LeakageReport,
    MomentsResult,
    best,
    count,
    dist,
    gf,
    leakage,
    moments,
    plan,
    prob,
    sample,
)
from twofoil.semirings import (
    Dual,
    DualSemiring,
    ExactIntSemiring,
    FloatSemiring,
    FractionSemiring,
    ModDual,
    ModDualSemiring,
    ModPSemiring,
    Poly,
    PolySemiring,
)

__version__ = "0.1.0"

__all__ = [
    # Core modeling primitives
    "choose",
    "flip",
    "decide",
    "require",
    "weight",
    "symbol",
    "observe",
    "where",
    "when",
    "table",
    "pack",
    "trace",
    "Expr",
    "TracedProgram",
    # High-level query verbs
    "count",
    "prob",
    "dist",
    "sample",
    "gf",
    "moments",
    "best",
    "leakage",
    "plan",
    "BestResult",
    "MomentsResult",
    "LeakageReport",
    "CompiledPlan",
    "BypassWire",
    # ATG geometry, abelian, NTT & semiring utilities
    "half_perimeter",
    "shared_index_cost",
    "gaussian_cut_integral",
    "geometric_sweep_order",
    "SweepLayout",
    "rank_lower_bound",
    "matroid_capacity",
    "abelian_cut_rank",
    "successive_digits",
    "SuccessiveDigitSpec",
    "ntt",
    "ntt_convolve",
    "ntt_convolve_many",
    "wht",
    "xor_convolve_many",
    "crt_reconstruct",
    "NTT_PRIMES",
    "Poly",
    "PolySemiring",
    "Dual",
    "DualSemiring",
    "ModDual",
    "ModDualSemiring",
    "ModPSemiring",
    "ExactIntSemiring",
    "FractionSemiring",
    "FloatSemiring",
    # Domain submodules
    "grid",
    "bits",
    "regex",
    "graph",
]
