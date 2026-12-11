"""
LBF domain arguments (D28): turns a 1-player state tuple into an argumentation framework.
GO(f) "go for food f"; NEARER(f, g) attacks GO(g); RICHER(f, g) attacks GO(g).
When f is nearer and g is richer, one one-way attack settles it by the detour rule, so the graph is acyclic.
Reads the plain tuple, so it imports nothing from argrl.envs, argrl.agents or lbforaging (CLAUDE.md §5).
"""

from __future__ import annotations
from dataclasses import dataclass
from argrl.argumentation.framework import Argument, ArgumentationFramework

State = tuple[int, ...]

GO_BASE_SCORE = 1.0  # provisional until the talk on Thu 10 Dec (D28.3); alternative 0.5
EMPTY_SLOT = (-1, -1, 0)


@dataclass(frozen=True)
class Food:
    row: int
    col: int
    level: int


@dataclass(frozen=True)
class LBFView:
    foods: tuple[Food, ...]  # uncollected only
    n_slots: int  # K
    agent: tuple[int, int, int]  # row, col, level


# 1 player: K food slots of (row, col, level), then (row, col, level) of the agent
def decode_state(state: State) -> LBFView:
    if len(state) < 6 or len(state) % 3:
        raise ValueError(f"a 1-player state has 3K + 3 entries with K >= 1, got {len(state)}")
    slots = [tuple(state[i : i + 3]) for i in range(0, len(state) - 3, 3)]
    foods = tuple(Food(*s) for s in slots if s != EMPTY_SLOT)
    return LBFView(foods, len(slots), (state[-3], state[-2], state[-1]))


# d(f): steps needed to stand next to f
def steps_to(agent: tuple[int, ...], food: Food) -> int:
    return abs(agent[0] - food.row) + abs(agent[1] - food.col) - 1


def _pos(f: Food) -> str:
    return f"{f.row},{f.col}"


# named by position, not slot, so names survive slots shifting when a food is collected
def go_name(food: Food) -> str:
    return f"GO({_pos(food)})"


def nearer_name(f: Food, g: Food) -> str:
    return f"NEARER({_pos(f)};{_pos(g)})"


def richer_name(f: Food, g: Food) -> str:
    return f"RICHER({_pos(f)};{_pos(g)})"


def max_steps(field_size: int) -> int:
    """D: the largest d(f) on an n×n grid, since food never spawns on the border (2n − 5)."""
    return 2 * field_size - 5


def build_framework(
    state: State, *, field_size: int = 5, max_player_level: int = 2, detour: int = 1
) -> ArgumentationFramework:
    """D28: only the arguments that hold in `state`. Base scores are used by DF-QuAD only (D28.3)."""
    # TODO(D28): the 2-player arguments HEAVY, HELP and PARTNER are specified but built in Phase 3
    view = decode_state(state)
    D = max_steps(field_size)
    d = {f: steps_to(view.agent, f) for f in view.foods}
    args = [Argument(go_name(f), GO_BASE_SCORE, f"Go for the food at ({f.row}, {f.col}) (level {f.level}).") for f in view.foods]
    attacks: list[tuple[str, str]] = []
    for f in view.foods:
        for g in view.foods:
            if d[f] < d[g]:
                gap = d[g] - d[f]
                desc = f"The food at ({f.row}, {f.col}) is {gap} step{'s' * (gap != 1)} nearer than the food at ({g.row}, {g.col})."
                args.append(Argument(nearer_name(f, g), gap / D, desc))
                attacks.append((nearer_name(f, g), go_name(g)))
            if f.level > g.level:
                desc = f"The food at ({f.row}, {f.col}) is worth more than the food at ({g.row}, {g.col}) (level {f.level} vs {g.level})."
                args.append(Argument(richer_name(f, g), (f.level - g.level) / max_player_level, desc))
                attacks.append((richer_name(f, g), go_name(g)))
            # f nearer, g richer: one one-way attack (D28.2)
            if d[f] < d[g] and g.level > f.level:
                if d[g] - d[f] <= detour:
                    attacks.append((richer_name(g, f), nearer_name(f, g)))
                else:
                    attacks.append((nearer_name(f, g), richer_name(g, f)))
    return ArgumentationFramework(args, attacks)
