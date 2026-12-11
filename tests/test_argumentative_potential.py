import dataclasses
import numpy as np
import pytest
from argrl.agents.q_learning import QLearningAgent
from argrl.agents.value_iteration import enumerate_states, optimal_actions, value_iteration
from argrl.argumentation.framework import ArgumentationFramework
from argrl.argumentation.lbf_arguments import build_framework
from argrl.argumentation.semantics.dfquad import dfquad_strengths
from argrl.argumentation.semantics.grounded import grounded_extension
from argrl.envs.lbf_env import LBFEnv
from argrl.shaping.argumentative import ArgumentativePotential
from argrl.shaping.potential import PotentialShaper
from test_lbf_arguments import EXAMPLE_A, EXAMPLE_B, two_food_states

GAMMA = 0.99
ONE_FOOD = enumerate_states()
TWO_FOOD = two_food_states()
SEMANTICS = ["grounded", "dfquad"]


def collected_one(s):
    """Two-food states after one food is collected: the other moves to slot 0."""
    return [(*s[3:6], -1, -1, 0, *s[6:]), (*s[:3], -1, -1, 0, *s[6:])]


@pytest.fixture(scope="module")
def solved():
    return value_iteration(ONE_FOOD, gamma=GAMMA)


@pytest.mark.parametrize(
    "semantics, state, expected",
    [
        ("grounded", EXAMPLE_A, 5 / 12),
        ("dfquad", EXAMPLE_A, 1 / 3),
        ("grounded", EXAMPLE_B, 1 / 3),
        ("dfquad", EXAMPLE_B, 0.3),
    ],
)
def test_example_values(semantics, state, expected):
    assert ArgumentativePotential(semantics)(state) == pytest.approx(expected, abs=1e-12)


def test_one_food_semantics_agree():
    grounded, dfquad = ArgumentativePotential("grounded"), ArgumentativePotential("dfquad")
    for s in ONE_FOOD:
        d = abs(s[0] - s[3]) + abs(s[1] - s[4]) - 1
        assert grounded(s) == dfquad(s) == pytest.approx(1 - d / 6, abs=1e-12)


def test_base_scores_one_equals_grounded():
    for s in TWO_FOOD:
        af = build_framework(s)
        ones = ArgumentationFramework((dataclasses.replace(a, base_score=1.0) for a in af.arguments.values()), af.attacks)
        g = grounded_extension(af)
        assert dfquad_strengths(ones) == {a: float(a in g) for a in af.arguments}  # Corollary 1 (D26)


@pytest.mark.parametrize("semantics", SEMANTICS)
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_bounded(semantics, scale):
    phi = ArgumentativePotential(semantics, scale=scale)
    states = ONE_FOOD + TWO_FOOD + [c for s in TWO_FOOD for c in collected_one(s)]
    assert all(0.0 <= phi(s) <= scale for s in states)


@pytest.mark.parametrize("semantics", SEMANTICS)
def test_shaped_vi_argumentative(solved, semantics):
    V, Q = solved
    phi = ArgumentativePotential(semantics)
    V_shaped, Q_shaped = value_iteration(ONE_FOOD, gamma=GAMMA, phi=phi)
    for s in ONE_FOOD:
        assert V_shaped[s] == pytest.approx(V[s] - phi(s), abs=1e-8)  # Ng et al. 1999, Corollary 2
        assert optimal_actions(Q_shaped, s) == optimal_actions(Q, s)


@pytest.mark.parametrize("semantics", SEMANTICS)
def test_collecting_first_food_is_rewarded(semantics):
    shaper = PotentialShaper(ArgumentativePotential(semantics), GAMMA)
    checked = 0
    for s in TWO_FOOD:
        agent_pos, al = s[6:8], s[8]
        for slot, after in zip((s[:3], s[3:6]), collected_one(s)):
            if abs(slot[0] - agent_pos[0]) + abs(slot[1] - agent_pos[1]) == 1 and al >= slot[2]:
                assert shaper(s, after, terminated=False) > 0, s
                checked = checked + 1
    assert checked > 0


@pytest.mark.parametrize("semantics", SEMANTICS)
def test_q_init_equivalence(semantics):
    """Wiewiora (2003): shaped with Q = 0 matches unshaped with Q(s, ·) = Φ(s), on the same experience."""
    phi = ArgumentativePotential(semantics)
    shaper = PotentialShaper(phi, GAMMA)
    shaped, plain = QLearningAgent(6, gamma=GAMMA, seed=0), QLearningAgent(6, gamma=GAMMA, seed=0)

    class PhiInit(dict):
        def __missing__(self, s):
            self[s] = np.full(6, phi(s))
            return self[s]

    plain.q = PhiInit()
    env, rng = LBFEnv(max_num_food=2, max_episode_steps=15), np.random.default_rng(0)
    endings = {"terminated": 0, "truncated": 0}
    for seed in range(300):
        s, _ = env.reset(seed=seed)
        while True:
            a = int(rng.integers(6))
            s_next, r, terminated, truncated, _ = env.step(a)
            shaped.update(s, a, r, s_next, terminated, shaping=shaper(s, s_next, terminated))
            plain.update(s, a, r, s_next, terminated)
            if terminated or truncated:
                endings["terminated" if terminated else "truncated"] += 1
                break
            s = s_next
    assert min(endings.values()) > 0  # both endings were exercised
    assert set(shaped.q) == set(plain.q)
    for s in shaped.q:
        np.testing.assert_allclose(shaped.q[s] + phi(s), plain.q[s], rtol=0, atol=1e-12)


@pytest.mark.parametrize("semantics", SEMANTICS)
def test_not_constant(semantics):
    phi = ArgumentativePotential(semantics)
    assert len({round(phi(s), 12) for s in ONE_FOOD}) > 1
    assert len({round(phi(s), 12) for s in TWO_FOOD}) > 1


def test_terminal_raises():
    with pytest.raises(ValueError):
        ArgumentativePotential("grounded")((-1, -1, 0, 0, 0, 2))


def test_unknown_semantics_rejected():
    with pytest.raises(ValueError):
        ArgumentativePotential("preferred")
