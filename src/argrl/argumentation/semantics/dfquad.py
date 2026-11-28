"""
DF-QuAD gradual semantics (Rago, Toni, Aurisicchio & Baroni 2016), on acyclic bipolar frameworks.
With every base score 0.5 this equals the bipolar adaptation of Rago, Čyras & Toni (2016), Prop. 3 and 4.
"""

from __future__ import annotations
from collections.abc import Sequence
from argrl.argumentation.framework import ArgumentationFramework

# Strength aggregation F (Def. 1), in the closed form 1 − ∏(1 − vᵢ) of Lemma 1; F(()) = 0 
def aggregate(strengths: Sequence[float]) -> float:
    prod = 1.0
    for v in strengths:
        prod = prod * (1.0 - v)
    return 1.0 - prod

# Combination function c (Def. 2, Eqs. 19–20) 
def combine(v0: float, va: float, vs: float) -> float:
    if va >= vs:
        return v0 - v0 * abs(vs - va)
    return v0 + (1.0 - v0) * abs(vs - va)

# Score function SF (Def. 3), computed leaves first. If framework is cyclic, it raises a value error. 
def dfquad_strengths(af: ArgumentationFramework) -> dict[str, float]:
    if not af.is_acyclic():
        raise ValueError("DF-QuAD is defined only for acyclic frameworks (over attacks and supports)")
    sigma: dict[str, float] = {}
    for a in af.topological_order():
        va = aggregate([sigma[b] for b in sorted(af.attackers(a))])
        vs = aggregate([sigma[b] for b in sorted(af.supporters(a))])
        sigma[a] = combine(af.arguments[a].base_score, va, vs)
    return sigma
