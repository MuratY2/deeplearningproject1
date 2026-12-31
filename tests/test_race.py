"""Race rules (promptrec.experiments.race): which (candidate, seed index) gets the next render, from scores alone."""
import math

import pytest

from promptrec.experiments import race


def _table(means, step=0.0):
    """score(c, j) = means[c] + step * j, with a log of the calls."""
    calls = []

    def score(c, j):
        calls.append((c, j))
        return means[c] + step * j
    return score, calls


def _pairs(records):
    return [(r["candidate"], r["seed_index"]) for r in records]


def _seed_indices_in_order(records):
    seen = {}
    for r in records:
        assert r["seed_index"] == seen.get(r["candidate"], 0)
        seen[r["candidate"]] = r["seed_index"] + 1


def test_grid_is_seed_by_seed_in_candidate_order():
    score, calls = _table([0.1, 0.9, 0.5])
    recs = race.run_race(score, 3, 8, {"name": "grid"})
    assert _pairs(recs) == [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2)]
    assert calls == _pairs(recs) and [r["score"] for r in recs] == [0.1, 0.9, 0.5, 0.1, 0.9, 0.5, 0.1, 0.9]


def test_halving_renders_the_better_halves_then_the_survivor():
    means = [0.01 * ((7 * c) % 16) for c in range(16)]           # a fixed shuffle of 16 levels
    score, calls = _table(means)
    recs = race.run_race(score, 16, 40, {"name": "halving"})
    assert len(recs) == 40 and calls == _pairs(recs)
    _seed_indices_in_order(recs)
    rounds = [recs[:16], recs[16:24], recs[24:28], recs[28:30], recs[30:31]]
    assert _pairs(rounds[0]) == [(c, 0) for c in range(16)]
    by_mean = sorted(range(16), key=lambda c: -means[c])
    for r, size in zip(rounds[1:], (8, 4, 2, 1)):
        assert [x["candidate"] for x in r] == by_mean[:size]     # the better half, best first
    survivor = by_mean[0]
    assert all(x["candidate"] == survivor for x in recs[30:]) and recs[-1]["seed_index"] == 40 - 31 + 4


def test_halving_ranks_by_the_mean_so_far():
    # candidate 1 is best on seed 0, but candidate 0 has the better mean after two seeds
    table = {(0, 0): 0.5, (1, 0): 0.6, (2, 0): 0.1, (3, 0): 0.2, (0, 1): 0.9, (1, 1): 0.3}
    recs = race.run_race(lambda c, j: table.get((c, j), 0.0), 4, 8, {"name": "halving"})
    assert _pairs(recs) == [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1), (0, 1), (0, 2), (0, 3)]


def test_ucb_greedy_continues_the_best_mean_and_a_large_bonus_spreads():
    score, _ = _table([0.5, 0.8, 0.6, 0.7])
    greedy = race.run_race(score, 4, 12, {"name": "ucb", "bonus": 0})
    assert _pairs(greedy[4:]) == [(1, j) for j in range(1, 9)]
    score, _ = _table([0.5, 0.8, 0.6, 0.7])
    wide = race.run_race(score, 4, 12, {"name": "ucb", "bonus": 100.0})
    counts = [sum(r["candidate"] == c for r in wide) for c in range(4)]
    assert counts == [3, 3, 3, 3]                                # the bonus dominates: renders spread evenly
    _seed_indices_in_order(wide)
    # a bonus that matters: candidate 0 trails by 0.02, bonus 0.1 makes it worth a second seed
    score, _ = _table([0.78, 0.8])
    recs = race.run_race(score, 2, 4, {"name": "ucb", "bonus": 0.1})
    assert _pairs(recs) == [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert 0.8 + 0.1 / math.sqrt(2) < 0.78 + 0.1                 # why candidate 0 gets the 4th render


def test_ties_go_to_the_lower_index():
    flat = lambda c, j: 0.5
    assert _pairs(race.run_race(flat, 3, 5, {"name": "ucb", "bonus": 0}))[3:] == [(0, 1), (0, 2)]
    assert _pairs(race.run_race(flat, 4, 7, {"name": "halving"}))[4:] == [(0, 1), (1, 1), (0, 2)]
    assert race.mean_pick([{"candidate": 2, "score": 0.5}, {"candidate": 1, "score": 0.5}], 1)["candidate"] == 1
    assert race.best_record([{"candidate": 2, "score": 0.5}, {"candidate": 1, "score": 0.5}])["candidate"] == 2   # first of equal records


@pytest.mark.parametrize("rule", [{"name": "grid"}, {"name": "halving"}, {"name": "ucb", "bonus": 0.03}])
def test_a_budget_below_the_candidates_renders_the_first_ones_once(rule):
    score, calls = _table([0.1, 0.9, 0.5, 0.7, 0.3])
    recs = race.run_race(score, 5, 3, rule)
    assert _pairs(recs) == [(0, 0), (1, 0), (2, 0)] == calls
    assert _pairs(race.run_race(score, 5, 5, rule)) == [(c, 0) for c in range(5)]


def test_max_seeds_caps_every_rule():
    score, _ = _table([0.1, 0.9, 0.5])
    grid = race.run_race(score, 3, 100, {"name": "grid"}, max_seeds=2)
    assert _pairs(grid) == [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]
    greedy = race.run_race(score, 3, 100, {"name": "ucb", "bonus": 0}, max_seeds=4)
    assert len(greedy) == 12 and all(r["seed_index"] < 4 for r in greedy)
    assert _pairs(greedy[3:6]) == [(1, 1), (1, 2), (1, 3)] and greedy[6]["candidate"] == 2   # the best is full: the next best
    means = [0.01 * c for c in range(16)]
    halving = race.run_race(_table(means)[0], 16, 100, {"name": "halving"}, max_seeds=6)
    assert len(halving) == 16 + 8 + 4 + 2 + 1 + 1 and all(r["seed_index"] < 6 for r in halving)
    assert [r["candidate"] for r in halving[-2:]] == [15, 15] and halving[-1]["seed_index"] == 5
    # a round in which some candidates are full: they are skipped, the others still render
    halving = race.run_race(_table([0.9, 0.8, 0.1, 0.2])[0], 4, 100, {"name": "halving"}, max_seeds=1)
    assert len(halving) == 4
    assert len(race.run_race(score, 3, 2, {"name": "grid"}, max_seeds=1)) == 2


def test_score_is_called_once_per_record_in_order():
    for rule in ({"name": "grid"}, {"name": "halving"}, {"name": "ucb", "bonus": 0.03}):
        calls = []

        def score(c, j):
            calls.append((c, j))
            return ((c * 37 + j * 11) % 17) / 17

        recs = race.run_race(score, 6, 30, rule)
        assert calls == _pairs(recs) and len(recs) == 30
        _seed_indices_in_order(recs)


def test_mean_pick_with_and_without_enough_renders():
    recs = [{"candidate": 0, "score": 0.9}, {"candidate": 1, "score": 0.7}, {"candidate": 1, "score": 0.8},
            {"candidate": 2, "score": 0.6}, {"candidate": 2, "score": 0.5}, {"candidate": 2, "score": 0.7}]
    assert race.mean_pick(recs, 1) == {"candidate": 0, "mean": 0.9, "renders": 1}
    assert race.mean_pick(recs, 2) == {"candidate": 1, "mean": pytest.approx(0.75), "renders": 2}
    assert race.mean_pick(recs, 3) == {"candidate": 2, "mean": pytest.approx(0.6), "renders": 3}
    assert race.mean_pick(recs, 4) == {"candidate": 0, "mean": 0.9, "renders": 1}            # nobody has 4: all candidates
    assert race.best_record(recs) == recs[0]


def test_bad_inputs_stop_with_a_message():
    score = lambda c, j: 0.0
    for kwargs, msg in (({"n_candidates": 0}, "n_candidates"), ({"budget": 0}, "budget"), ({"max_seeds": 0}, "max_seeds"),
                        ({"rule": {"name": "ucb"}}, "bonus"), ({"rule": {"name": "ucb", "bonus": -1}}, "bonus"),
                        ({"rule": {"name": "softmax"}}, "unknown race rule"), ({"rule": "grid"}, "mapping"),
                        ({"rule": {"name": "grid", "bonus": 1}}, "unknown keys"), ({"n_candidates": 2.0}, "n_candidates")):
        args = {"n_candidates": 3, "budget": 5, "rule": {"name": "grid"}, "max_seeds": None, **kwargs}
        with pytest.raises(ValueError, match=msg):
            race.run_race(score, args["n_candidates"], args["budget"], args["rule"], args["max_seeds"])
    with pytest.raises(ValueError):
        race.mean_pick([], 1)
    with pytest.raises(ValueError, match="min_renders"):
        race.mean_pick([{"candidate": 0, "score": 0.1}], 0)
    with pytest.raises(ValueError):
        race.best_record([])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_score_that_is_not_a_finite_number_stops_the_race(bad):
    for rule in ({"name": "grid"}, {"name": "halving"}, {"name": "ucb", "bonus": 0.03}):
        for at in ((0, 0), (2, 0), (0, 1)):                       # the first render, a later first render, a second seed
            score = lambda c, j: bad if (c, j) == at else 0.5 - 0.1 * c
            with pytest.raises(ValueError, match=f"candidate {at[0]}, seed index {at[1]}"):
                race.run_race(score, 3, 9, rule)
    recs = [{"candidate": 0, "score": 0.9}, {"candidate": 1, "score": bad}]
    with pytest.raises(ValueError, match="candidate 1"):
        race.mean_pick(recs, 1)
    with pytest.raises(ValueError, match="candidate 1"):
        race.best_record(recs)
    with pytest.raises(ValueError, match="candidate 1"):
        race.best_record(recs[::-1])                              # wherever the bad record stands
