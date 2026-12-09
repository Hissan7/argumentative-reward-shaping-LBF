import numpy as np
import pytest
from argrl.agents.value_iteration import enumerate_states, optimal_actions, value_iteration
from argrl.envs.lbf_env import LBFEnv
from argrl.shaping.potential import PotentialShaper, shaping_reward

GAMMA = 0.99
STATES = enumerate_states()


def random_phi(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {s: float(rng.uniform(-1, 1)) for s in STATES}


@pytest.fixture(scope="module")
def solved():
    return value_iteration(STATES, gamma=GAMMA)


def test_zero_on_terminated():
    assert shaping_reward(0.4, 123.0, GAMMA, terminated=True) == -0.4

    def phi(s):
        assert s != "end", "Φ must not be evaluated on a terminal state"
        return 0.4

    assert PotentialShaper(phi, GAMMA)("s", "end", terminated=True) == -0.4


def test_uses_phi_next_on_truncation():
    assert shaping_reward(0.4, 0.7, GAMMA, terminated=False) == pytest.approx(GAMMA * 0.7 - 0.4)
    assert PotentialShaper({"s": 0.4, "t": 0.7}.get, GAMMA)("s", "t", terminated=False) == pytest.approx(GAMMA * 0.7 - 0.4)


def test_telescoping():
    phi = random_phi(0)
    shaper, env, rng = PotentialShaper(phi.__getitem__, GAMMA), LBFEnv(), np.random.default_rng(1)
    endings = {"terminated": 0, "truncated": 0}
    for seed in range(200):
        s0, _ = env.reset(seed=seed)
        s, total, t = s0, 0.0, 0
        while True:
            s_next, _, terminated, truncated, _ = env.step(int(rng.integers(6)))
            total = total + GAMMA**t * shaper(s, s_next, terminated)
            t = t + 1
            if terminated or truncated:
                break
            s = s_next
        endings["terminated" if terminated else "truncated"] += 1
        expected = (0.0 if terminated else GAMMA**t * phi[s_next]) - phi[s0]
        assert total == pytest.approx(expected, abs=1e-12)
    assert min(endings.values()) > 0  # both endings were tested


@pytest.mark.parametrize("phi_kind", ["random", "v_star"])
def test_shaped_vi_value_shift(solved, phi_kind):
    V, _ = solved
    phi = random_phi(2) if phi_kind == "random" else V  # Φ = V* is Ng et al.'s ideal potential
    V_shaped, _ = value_iteration(STATES, gamma=GAMMA, phi=phi.__getitem__)
    for s in STATES:
        assert V_shaped[s] == pytest.approx(V[s] - phi[s], abs=1e-8)  # Ng et al. 1999, Corollary 2


@pytest.mark.parametrize("phi_kind", ["random", "v_star"])
def test_shaped_vi_same_optimal_actions(solved, phi_kind):
    V, Q = solved
    phi = random_phi(3) if phi_kind == "random" else V
    _, Q_shaped = value_iteration(STATES, gamma=GAMMA, phi=phi.__getitem__)
    assert all(optimal_actions(Q_shaped, s) == optimal_actions(Q, s) for s in STATES)
