from itertools import product
import pytest
from argrl.agents.value_iteration import enumerate_states
from argrl.argumentation.lbf_arguments import (
    Food,
    build_framework,
    decode_state,
    go_name,
    nearer_name,
    richer_name,
)
from argrl.argumentation.semantics.grounded import grounded_extension
from argrl.envs.state_space import _conflict

F, G = Food(1, 1, 1), Food(3, 2, 2)
EXAMPLE_A = (1, 1, 1, 3, 2, 2, 0, 0, 2)  # worked examples, week-4 plan §4.4
EXAMPLE_B = (1, 1, 1, 2, 3, 2, 0, 2, 2)


def two_food_states() -> list[tuple[int, ...]]:
    """Every 2-food placement on 5×5: interior, non-conflicting cells, all levels, every agent cell (4,140)."""
    inner = [(r, c) for r in range(1, 4) for c in range(1, 4)]
    out = []
    for i, a in enumerate(inner):
        for b in inner[i + 1 :]:
            if _conflict(a, b):
                continue
            for fl, gl, al in product(range(1, 4), range(1, 4), range(1, 3)):
                for ar, ac in product(range(5), range(5)):
                    if (ar, ac) not in (a, b):
                        out.append((*a, fl, *b, gl, ar, ac, al))
    return out


def test_decode_one_food():
    v = decode_state((2, 3, 1, 0, 4, 2))
    assert v.foods == (Food(2, 3, 1),) and v.n_slots == 1 and v.agent == (0, 4, 2)


def test_decode_skips_collected():
    v = decode_state((3, 2, 2, -1, -1, 0, 0, 0, 2))
    assert v.foods == (Food(3, 2, 2),) and v.n_slots == 2


@pytest.mark.parametrize("state", [(), (1, 1, 1), (1, 1, 1, 0, 0), (1, 1, 1, 0, 0, 2, 4)])
def test_decode_rejects_bad_length(state):
    with pytest.raises(ValueError):
        decode_state(state)


def test_example_a():
    af = build_framework(EXAMPLE_A)
    n, r = nearer_name(F, G), richer_name(G, F)
    assert set(af.arguments) == {go_name(F), go_name(G), n, r}
    assert af.attacks == {(n, go_name(G)), (r, go_name(F)), (n, r)}  # long detour: NEARER wins
    assert af.arguments[n].base_score == pytest.approx(3 / 5)
    assert af.arguments[r].base_score == pytest.approx(1 / 2)
    assert af.arguments[go_name(F)].base_score == af.arguments[go_name(G)].base_score == 1.0
    assert grounded_extension(af) == {n, go_name(F)}


def test_example_b():
    g = Food(2, 3, 2)
    af = build_framework(EXAMPLE_B)
    n, r = nearer_name(F, g), richer_name(g, F)
    assert af.attacks == {(n, go_name(g)), (r, go_name(F)), (r, n)}  # short detour: RICHER wins
    assert af.arguments[n].base_score == pytest.approx(1 / 5)
    assert af.arguments[r].base_score == pytest.approx(1 / 2)
    assert grounded_extension(af) == {r, go_name(g)}


def test_one_food_single_argument():
    states = enumerate_states()
    assert len(states) == 648
    for s in states:
        af = build_framework(s)
        assert list(af.arguments) == [go_name(Food(*s[:3]))] and not af.attacks


def test_always_acyclic_and_nonempty():
    states = enumerate_states() + two_food_states()
    assert len(states) == 648 + 4140
    for s in states:
        af = build_framework(s)
        assert af.is_acyclic()
        assert any(a.startswith("GO(") for a in grounded_extension(af)), s


def test_ties_accept_both():
    af = build_framework((1, 1, 2, 3, 3, 2, 2, 2, 2))  # agent in the middle, d = 1 to both
    assert not af.attacks and grounded_extension(af) == {"GO(1,1)", "GO(3,3)"}


def test_names_stable_after_collection():
    before = build_framework(EXAMPLE_A)
    after = build_framework((3, 2, 2, -1, -1, 0, 1, 2, 2))  # GO(1,1) collected; (3,2) moves to slot 0
    assert go_name(G) in before.arguments and set(after.arguments) == {go_name(G)}


def test_descriptions_filled():
    af = build_framework(EXAMPLE_A)
    assert all(a.description for a in af.arguments.values())
    assert af.arguments[nearer_name(F, G)].description == "The food at (1, 1) is 3 steps nearer than the food at (3, 2)."
