"""
Argumentative potential Φ(s) (D29), for PotentialShaper and value_iteration(phi=…).
Φ(s) = (c / K) · [collected + max over uncollected f of σ(GO(f)) · prox(f)], prox(f) = 1 − d(f) / (D + 1).
σ: grounded labelling in/undec/out → 1/½/0 (Dung 1995; Caminada 2006), or DF-QuAD strengths (Rago et al. 2016).
"""

from __future__ import annotations
from typing import Literal
from argrl.argumentation.lbf_arguments import State, build_framework, decode_state, go_name, max_steps, steps_to
from argrl.argumentation.semantics.dfquad import dfquad_strengths
from argrl.argumentation.semantics.grounded import grounded_labelling

LABEL_VALUE = {"in": 1.0, "undec": 0.5, "out": 0.0}
SEMANTICS = ("grounded", "dfquad")


class ArgumentativePotential:
    def __init__(
        self,
        semantics: Literal["grounded", "dfquad"],
        *,
        scale: float = 1.0,
        field_size: int = 5,
        max_player_level: int = 2,
        detour: int = 1,
    ) -> None:
        if semantics not in SEMANTICS:
            raise ValueError(f"unknown semantics {semantics!r}; known: {list(SEMANTICS)}")
        self.semantics = semantics
        self.scale = scale
        self.field_size = field_size
        self.max_player_level = max_player_level
        self.detour = detour
        self._cache: dict[State, float] = {}

    def strengths(self, state: State) -> dict[str, float]:
        af = build_framework(
            state, field_size=self.field_size, max_player_level=self.max_player_level, detour=self.detour
        )
        if self.semantics == "dfquad":
            return dfquad_strengths(af)
        return {a: LABEL_VALUE[lab] for a, lab in grounded_labelling(af).items()}

    def __call__(self, state: State) -> float:
        if state not in self._cache:
            self._cache[state] = self._phi(state)
        return self._cache[state]

    def _phi(self, state: State) -> float:
        view = decode_state(state)
        if not view.foods:
            raise ValueError("Φ is not evaluated on a terminal state; Φ(terminal) = 0 is handled by the shaper (D23)")
        sigma = self.strengths(state)
        D = max_steps(self.field_size)
        best = max(sigma[go_name(f)] * (1 - steps_to(view.agent, f) / (D + 1)) for f in view.foods)
        collected = view.n_slots - len(view.foods)
        return self.scale / view.n_slots * (collected + best)
