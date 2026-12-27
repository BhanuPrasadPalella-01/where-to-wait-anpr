"""Wilson intervals, McNemar tests and pairing in scripts/result_intervals.py, on small known cases."""
import pytest

from scripts.result_intervals import index, load, main, mcnemar, paired, rate, versus, wilson


def test_wilson_known_values():
    p, lo, hi = wilson(5, 10)
    assert p == 0.5 and lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    # no successes: the interval still has width (the normal approximation would give 0-0)
    assert wilson(0, 20) == pytest.approx((0.0, 0.0, 0.1611), abs=1e-4)
    assert wilson(20, 20)[1:] == pytest.approx((0.8389, 1.0), abs=1e-4)
    assert wilson(0, 0) == (0.0, 0.0, 0.0)


def test_mcnemar_known_values():
    assert mcnemar(1, 0) == 1.0                                   # one discordant pair proves nothing
    assert mcnemar(4, 0) == pytest.approx(0.125)                  # 2 * 0.5**4
    assert mcnemar(3, 8) == pytest.approx(0.2266, abs=1e-4)
    assert mcnemar(140, 45) == pytest.approx(1.5e-12, rel=0.05)   # the headline comparison
    assert mcnemar(7, 3) == mcnemar(3, 7)


def _rows(method, outcomes, cov=0.3):
    return [{"method": method, "seed": s, "coverage": cov, "intercepted": hit} for s, hit in enumerate(outcomes)]


def test_pairing_counts_only_discordant_scenarios():
    rows = _rows("a", [1, 1, 0, 0, 1]) + _rows("b", [1, 0, 1, 0, 0])
    by = index(rows, "coverage")
    assert paired(by["a"], by["b"]) == (2, 1)
    assert versus(by["a"], by["b"]) == "2 / 1, p = 1"


def test_pairing_keeps_coverages_apart():
    # same seeds at two coverages are different scenarios, not the same one twice
    rows = _rows("a", [1, 0], 0.1) + _rows("a", [0, 0], 0.6) + _rows("b", [0, 0], 0.1) + _rows("b", [1, 1], 0.6)
    by = index(rows, "coverage")
    assert len(by["a"]) == 4
    assert paired(by["a"], by["b"]) == (1, 2)


def test_rate_format():
    assert rate(_rows("a", [1, 0, 0, 0])) == "1/4 = 25.0% (4.6%–69.9%)"


def test_report_reproduces_the_saved_results():
    md = main()
    assert "140 / 45, p = 1.5e-12" in md                        # proposed vs B2, section 6
    assert "200/500 = 40.0%" in md and "172/500 = 34.4%" in md   # held-out driver
    for heading in ("## 6.", "## 7.", "## 8.", "## 9.", "## 10.", "### 10a."):
        assert heading in md


def test_growing_the_sumo_log_keeps_the_pilot_chases():
    # scripts/sumo_pilot.py appends to this log; its first 20 seeds must stay the published pilot
    pilot = [r for r in load("sumo_pilot") if r["seed"] < 10020 and r["demand"] == "normal"]
    assert rate([r for r in pilot if r["method"] == "proposed"]) == "7/20 = 35.0% (18.1%–56.7%)"
