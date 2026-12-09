from functools import reduce
import numpy as np
import pytest
from argrl.argumentation.framework import Argument, ArgumentationFramework
from argrl.argumentation.semantics.dfquad import aggregate, combine, dfquad_strengths
from argrl.argumentation.semantics.grounded import grounded_extension

# graphs below are transcribed from Rago, Toni, Aurisicchio & Baroni (2016), Figs. 1–4 and Section 6
STAGE1_SCORES = {"A1": 0.5, "A2": 0.5, "P1": 0.7, "P2": 0.5, "P3": 0.9}
STAGE1_SUPPORTS = [("P1", "A1"), ("P2", "A1"), ("P3", "A2")]


def bs_af(scores: dict, attacks=(), supports=()):
    return ArgumentationFramework([Argument(n, s) for n, s in scores.items()], attacks, supports)


def random_baf(rng, attack_only: bool = False, unit_scores: bool = False):
    n = int(rng.integers(1, 7))
    names = [f"a{i}" for i in range(n)]
    attacks, supports = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.4:
                (attacks if attack_only or rng.random() < 0.5 else supports).append((names[i], names[j]))
    scores = {x: 1.0 if unit_scores else float(rng.random()) for x in names}
    return bs_af(scores, attacks, supports)


def test_aggregate():
    assert aggregate([]) == 0.0
    assert aggregate([0.5, 0.5, 0.5]) == 0.875
    assert aggregate([0.3, 1.0, 0.2]) == 1.0  # Prop. 7
    rng = np.random.default_rng(0)
    for _ in range(100):
        vs = rng.random(int(rng.integers(1, 6))).tolist()
        recursive = reduce(lambda a, b: a + b - a * b, vs)  # Def. 1 with f (Eqs. 13–17)
        assert aggregate(vs) == pytest.approx(recursive, abs=1e-12)


def test_combine_branches():
    assert combine(0.5, 0.8, 0.2) == pytest.approx(0.5 - 0.5 * 0.6)  # Eq. 19
    assert combine(0.5, 0.2, 0.8) == pytest.approx(0.5 + 0.5 * 0.6)  # Eq. 20
    for v in (0.0, 0.3, 1.0):
        assert combine(0.7, v, v) == 0.7  # Lemma 3, Eq. 21


def test_base_score_half_matches_bipolar_mediating_function():
    # Rago, Čyras & Toni (2016), Prop. 3: c(0.5, va, vs) = 0.5 + 0.5 (vs − va)
    grid = np.linspace(0, 1, 11)
    for va in grid:
        for vs in grid:
            assert combine(0.5, va, vs) == pytest.approx(0.5 + 0.5 * (vs - va), abs=1e-12)


def test_paper_Q0():
    # Fig. 1: P1, P2 support A1; P3 supports A2; C2, C3, C4 attack P2; C1 attacks A2; all base scores 0.5
    names = ["A1", "A2", "P1", "P2", "P3", "C1", "C2", "C3", "C4"]
    attacks = [("C2", "P2"), ("C3", "P2"), ("C4", "P2"), ("C1", "A2")]
    sigma = dfquad_strengths(bs_af(dict.fromkeys(names, 0.5), attacks, STAGE1_SUPPORTS))
    assert sigma["P2"] == pytest.approx(0.0625, abs=1e-12)
    assert sigma["A1"] == pytest.approx(0.765625, abs=1e-12)
    assert sigma["A2"] == pytest.approx(0.5, abs=1e-12)
    assert all(sigma[x] == 0.5 for x in ["P1", "P3", "C1", "C2", "C3", "C4"])


def test_paper_section6_stage1():
    sigma = dfquad_strengths(bs_af(STAGE1_SCORES, supports=STAGE1_SUPPORTS))
    assert sigma["A1"] == pytest.approx(0.925, abs=1e-12)
    assert sigma["A2"] == pytest.approx(0.95, abs=1e-12)


def test_paper_section6_stage2():
    sigma = dfquad_strengths(bs_af({**STAGE1_SCORES, "C1": 0.2}, [("C1", "A2")], STAGE1_SUPPORTS))
    assert sigma["A1"] == pytest.approx(0.925, abs=1e-12)
    assert sigma["A2"] == pytest.approx(0.85, abs=1e-12)


def test_reverse_engineering_value():
    # Section 7 and Fig. 4, stage 3: BS(C1) = 0.05 makes A2 equal to A1
    sigma = dfquad_strengths(bs_af({**STAGE1_SCORES, "C1": 0.05}, [("C1", "A2")], STAGE1_SUPPORTS))
    assert sigma["A1"] == pytest.approx(0.925, abs=1e-12)
    assert sigma["A2"] == pytest.approx(0.925, abs=1e-12)


def test_paper_example3():
    scores = {"A1": 0.5, "A2": 0.5, "P1": 0.9, "P2": 0.9, "C1": 0.1}
    sigma = dfquad_strengths(bs_af(scores, [("C1", "A1")], [("P1", "A1"), ("P2", "A2")]))
    assert sigma["A1"] == pytest.approx(0.9, abs=1e-12)
    assert sigma["A2"] == pytest.approx(0.95, abs=1e-12)


def test_corollary1_matches_grounded():
    rng = np.random.default_rng(1)
    for _ in range(200):
        f = random_baf(rng, attack_only=True, unit_scores=True)
        sigma = dfquad_strengths(f)
        g = grounded_extension(f)
        assert sigma == {a: 1.0 if a in g else 0.0 for a in f.arguments}


def test_direction_props_14_15():
    rng = np.random.default_rng(2)
    for _ in range(200):
        f = random_baf(rng)
        sigma = dfquad_strengths(f)
        for a, arg in f.arguments.items():
            va = aggregate([sigma[b] for b in sorted(f.attackers(a))])
            vs = aggregate([sigma[b] for b in sorted(f.supporters(a))])
            if va >= vs:
                assert sigma[a] <= arg.base_score
            else:
                assert sigma[a] >= arg.base_score


def test_zero_strength_argument_has_no_effect():
    # Prop. 6: an attacker or supporter of strength 0 changes nothing
    rng = np.random.default_rng(3)
    for _ in range(100):
        f = random_baf(rng)
        target = sorted(f.arguments)[-1]
        base = dfquad_strengths(f)
        for rel in ("attacks", "supports"):
            extra = {"attacks": set(f.attacks), "supports": set(f.supports)}
            extra[rel].add(("zero", target))
            g = ArgumentationFramework([*f.arguments.values(), Argument("zero", 0.0)], extra["attacks"], extra["supports"])
            sigma = dfquad_strengths(g)
            del sigma["zero"]
            assert sigma == base


def test_small_attacker_small_change():
    # Theorem 1: an attacker of strength ε moves the target by at most ε
    rng = np.random.default_rng(4)
    for _ in range(100):
        f = random_baf(rng)
        target = sorted(f.arguments)[-1]
        before = dfquad_strengths(f)[target]
        for eps in (1e-2, 1e-4, 1e-8):
            g = ArgumentationFramework(
                [*f.arguments.values(), Argument("eps", eps)], [*f.attacks, ("eps", target)], f.supports
            )
            assert abs(dfquad_strengths(g)[target] - before) <= eps + 1e-15


@pytest.mark.parametrize(
    "attacks, supports",
    [([("a", "b"), ("b", "a")], []), ([("a", "a")], []), ([("a", "b")], [("b", "a")])],
)
def test_cyclic_raises(attacks, supports):
    with pytest.raises(ValueError, match="acyclic"):
        dfquad_strengths(bs_af({"a": 0.5, "b": 0.5}, attacks, supports))


def test_bit_identical_across_input_orders():
    rng = np.random.default_rng(5)
    for _ in range(100):
        f = random_baf(rng)
        args, attacks, supports = list(f.arguments.values()), list(f.attacks), list(f.supports)
        for lst in (args, attacks, supports):
            rng.shuffle(lst)
        assert dfquad_strengths(ArgumentationFramework(args, attacks, supports)) == dfquad_strengths(f)
