"""Resuming the SUMO replication (planner/sumo_sim.py sweep, scripts/sumo_pilot.py). No SUMO needed."""
import fcntl
import json
from threading import Semaphore

import pytest

from planner import sumo_sim
from planner.sumo_sim import feed, job_key, pending_jobs, read_log
from scripts.sumo_pilot import progress


def _row(seed, method="proposed", demand="normal", hit=True, **kw):
    return dict({"seed": seed, "coverage": 0.3, "method": method, "demand": demand, "k": 4, "intercepted": hit}, **kw)


def test_pending_jobs_skip_finished_episodes_and_group_by_seed():
    done = {job_key(_row(0, m, d)) for m in ("proposed", "b2_once") for d in ("normal", "peak")}
    done.add(job_key(_row(1, "proposed", "peak")))
    blocks = pending_jobs([0.3], ["proposed", "b2_once"], ["normal", "peak"], range(3), done)
    assert [{j[0] for j in b} for b in blocks] == [{1}, {2}]     # seed 0 is finished
    assert [len(b) for b in blocks] == [3, 4]                    # seed 1 misses three episodes
    assert all(j[5] == (j[0] % 2 == 1) for b in blocks for j in b)  # odd seeds: held-out driver


def test_read_log_reruns_failures_and_a_line_cut_short(tmp_path):
    log = tmp_path / "x.jsonl"
    assert read_log(log) == []
    ok, failed = _row(1), {**_row(2), "error": "TraCIException('x')"}
    log.write_text(json.dumps(ok) + "\n" + json.dumps(failed) + "\n" + json.dumps(_row(3))[:40])
    assert read_log(log) == [ok]


def test_deadline_finishes_the_started_seed(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(sumo_sim.time, "time", lambda: clock[0])
    jobs = feed([["a1", "a2", "a3"], ["b1"]], Semaphore(10), deadline=5.0)
    assert next(jobs) == "a1"
    clock[0] = 6.0
    assert list(jobs) == ["a2", "a3"]


class _InlinePool:
    """multiprocessing.Pool stand-in that runs the jobs in this process, one at a time."""
    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def imap_unordered(self, fn, jobs):
        return map(fn, jobs)


def test_sweep_grows_the_log_without_repeating(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    log = tmp_path / "reports" / "x.jsonl"
    log.write_text(json.dumps(_row(0)))  # an old log without a final newline
    ran = []

    def job(a):
        ran.append(a[0])
        return _row(a[0], a[2], a[3])

    monkeypatch.setattr(sumo_sim, "ROOT", tmp_path)
    monkeypatch.setattr(sumo_sim, "Pool", _InlinePool)
    monkeypatch.setattr(sumo_sim, "_job", job)
    args = ("x", [0.3], ["proposed"], ["normal"])
    assert len(sumo_sim.sweep(*args, runs=3, seed0=0)) == 3
    assert len(sumo_sim.sweep(*args, runs=5, seed0=0)) == 5
    assert len(sumo_sim.sweep(*args, runs=5, seed0=0)) == 5  # nothing left to do
    assert ran == [1, 2, 3, 4]
    assert [json.loads(line)["seed"] for line in log.read_text().splitlines()] == [0, 1, 2, 3, 4]


def test_second_sweep_on_the_same_log_is_refused(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    log = tmp_path / "reports" / "x.jsonl"
    log.write_text(json.dumps(_row(0)) + "\n")
    monkeypatch.setattr(sumo_sim, "ROOT", tmp_path)
    monkeypatch.setattr(sumo_sim, "Pool", _InlinePool)
    monkeypatch.setattr(sumo_sim, "_job", lambda a: _row(a[0], a[2], a[3]))
    args = ("x", [0.3], ["proposed"], ["normal"])
    with log.open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another sweep"):
            sumo_sim.sweep(*args, runs=3, seed0=0)
    assert read_log(log) == [_row(0)]
    assert len(sumo_sim.sweep(*args, runs=3, seed0=0, minutes=0)) == 1  # free again; 0 minutes runs nothing
    assert len(sumo_sim.sweep(*args, runs=3, seed0=0)) == 3


def test_progress_pairs_only_seeds_both_methods_finished():
    rows = [_row(0, hit=True), _row(1, hit=True), _row(2, hit=False), _row(3, hit=True),
            _row(0, "b2_once", hit=False), _row(1, "b2_once", hit=True), _row(2, "b2_once", hit=False)]
    line = progress(rows, 200).splitlines()[-1]
    assert line.startswith("| normal | 30% | 3 of 200 | 67% (")
    assert line.endswith("| 1 / 0, p = 1 |")


@pytest.mark.parametrize("name", ["sumo_pilot"])
def test_saved_log_has_no_duplicate_episodes(name):
    keys = [job_key(r) for r in read_log(sumo_sim.ROOT / "reports" / f"{name}.jsonl")]
    assert keys and len(keys) == len(set(keys))
