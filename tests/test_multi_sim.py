"""Two-suspect simulator on the synthetic grid (no city map), and its results table."""
import pytest

from planner.multi_sim import METHODS, metres, run_multi_episode, second_crime_sites
from scripts.multi_suspect_table import mcnemar, scarcity, summarise


@pytest.fixture(scope="module")
def episodes(grid_world):
    return [run_multi_episode(seed, 0.3, m, k=3, W=grid_world) for seed in range(4) for m in METHODS]


def test_episode_fields_and_score(episodes):
    for r in episodes:
        assert r["severe"] in (0, 1) and len(r["caught"]) == 2
        assert r["caught_severe"] == r["caught"][r["severe"]]
        expected = (3.0 * r["caught_severe"] + 1.0 * r["caught_minor"]) / 4.0
        assert r["score"] == pytest.approx(expected)


def test_same_scenario_for_every_method(episodes):
    by_seed = {}
    for r in episodes:
        by_seed.setdefault(r["seed"], set()).add(r["severe"])
    assert all(len(s) == 1 for s in by_seed.values())


def test_locked_methods_never_pull_a_unit_between_cases(episodes):
    assert all(r["pulls"] == 0 for r in episodes if r["method"] != "no_lock")


def test_table_lists_every_method_and_pairs(episodes):
    md = summarise(episodes)
    assert sum(line.startswith("| ") for line in md.splitlines()) == 1 + len(METHODS)  # header + one row each
    assert "4 paired scenarios per method" in md
    assert "vs Units split per case" in md


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 5) == 1.0
    assert mcnemar(10, 0) == pytest.approx(2 / 2 ** 10)


def test_metres_on_the_grid(grid):
    # neighbouring junctions are 0.003 deg apart: ~320 m east-west at 17.4 deg N, ~332 m north-south
    assert metres(grid, 0, 1) == pytest.approx(318.7, abs=2)
    assert metres(grid, 0, 9) == pytest.approx(331.6, abs=1)
    assert metres(grid, 4, 4) == 0.0


def test_second_crime_sites(grid_world):
    first = grid_world.central[0]
    assert second_crime_sites(grid_world, first, None) is grid_world.central
    near = second_crime_sites(grid_world, first, 400)
    assert near and first not in near and all(metres(grid_world.g, first, u) <= 400 for u in near)
    (nearest,) = second_crime_sites(grid_world, first, 1.0)  # nothing that close: fall back to the nearest
    others = [u for u in grid_world.central if u != first]
    assert metres(grid_world.g, first, nearest) == min(metres(grid_world.g, first, u) for u in others)


def test_scarce_episode_keeps_crimes_close(grid_world):
    for seed in range(4):
        r = run_multi_episode(seed, 0.3, "weighted", k=1, W=grid_world, max_sep_m=400)
        assert r["k"] == 1 and r["max_sep_m"] == 400 and 0 < r["sep_m"] <= 400


def test_scarcity_table_one_row_per_run(grid_world):
    runs = [[run_multi_episode(seed, 0.3, m, k=k, W=grid_world, max_sep_m=700) for seed in range(3)
             for m in ("weighted", "equal")] for k in (1, 2)]
    lines = scarcity(runs).splitlines()
    assert len(lines) == 2 + 2
    assert lines[2].startswith("| 1 | 700 m |") and lines[3].startswith("| 2 | 700 m |")
