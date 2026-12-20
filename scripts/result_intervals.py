"""95% Wilson intervals and paired McNemar tests for the planner results (reports/RESULTS.md sections 6-10).

Reads the saved episode logs in reports/*.jsonl; runs no simulations. Every rate is printed as
"k/n = p% (lo–hi)" and every comparison as wins / losses on the same seeds with an exact McNemar p.

    .venv/bin/python scripts/result_intervals.py > reports/intervals.md
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.multi_suspect_table import mcnemar  # noqa: E402
from scripts.sumo_pilot import wilson  # noqa: E402

REPORTS = ROOT / "reports"
NAMES = {"proposed": "**Proposed**", "timer": "+ 30 s timer", "no_neg": "− negative evidence",
         "no_gate": "Without feasibility gate", "b2_once": "B2 plan once", "b1_static": "B1 checkpoints",
         "b0_chase": "B0 chase"}


def load(name: str) -> list[dict]:
    path = REPORTS / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rate(rows, key="intercepted") -> str:
    """'k/n = p% (lo–hi)' with the 95% Wilson interval, for a yes/no field."""
    k, n = sum(bool(r[key]) for r in rows), len(rows)
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {p:.1%} ({lo:.1%}–{hi:.1%})"


def index(rows, *keys) -> dict:
    """{method: {(key values..., seed): row}} so two methods can be paired on the same scenario."""
    by = {}
    for r in rows:
        by.setdefault(r["method"], {})[tuple(r.get(k) for k in keys) + (r["seed"],)] = r
    return by


def paired(a: dict, b: dict, key="intercepted") -> tuple[int, int]:
    """(wins, losses) of a over b on the scenarios both ran: a caught and b not, and the reverse."""
    common = a.keys() & b.keys()
    return (sum(bool(a[s][key]) and not b[s][key] for s in common),
            sum(bool(b[s][key]) and not a[s][key] for s in common))


def versus(a: dict, b: dict, key="intercepted") -> str:
    w, l = paired(a, b, key)
    return f"{w} / {l}, p = {mcnemar(w, l):.2g}"


def coverage_section() -> str:
    """Section 6: interception by camera coverage, and the paired comparisons pooled over coverages."""
    rows = load("final_coverage")
    for r in rows:
        r["coverage"] = round(r["coverage"], 2)
    covs = sorted({r["coverage"] for r in rows})
    methods = [m for m in ("b0_chase", "b1_static", "b2_once", "proposed", "timer", "no_neg")
               if any(r["method"] == m for r in rows)]
    out = ["## 6. Interception by camera coverage (`final_coverage.jsonl`)", "",
           "| Cameras | " + " | ".join(NAMES[m] for m in methods) + " | Proposed vs B2, W / L, p |",
           "|---|" + "---|" * (len(methods) + 1)]
    by = index(rows, "coverage")
    for c in covs:
        cells = [rate([r for r in rows if r["coverage"] == c and r["method"] == m]) for m in methods]
        pa = {s: r for s, r in by["proposed"].items() if s[0] == c}
        pb = {s: r for s, r in by["b2_once"].items() if s[0] == c}
        out.append(f"| {c:.0%} | " + " | ".join(cells) + f" | {versus(pa, pb)} |")
    held = [r for r in rows if r["held_out"]]
    hb = index(held, "coverage")
    out += ["", "Pooled over all coverages, paired on (coverage, seed):", "",
            f"- Proposed {rate([r for r in rows if r['method'] == 'proposed'])} vs "
            f"B2 {rate([r for r in rows if r['method'] == 'b2_once'])}: {versus(by['proposed'], by['b2_once'])}",
            f"- Proposed vs + 30 s timer: {versus(by['proposed'], by['timer'])}",
            f"- Proposed vs − negative evidence: {versus(by['proposed'], by['no_neg'])}",
            f"- Held-out driver only: Proposed {rate([r for r in held if r['method'] == 'proposed'])} vs "
            f"B2 {rate([r for r in held if r['method'] == 'b2_once'])}: {versus(hb['proposed'], hb['b2_once'])}"]
    return "\n".join(out)


def clone_section() -> str:
    """Section 7: cloned plate, with and without the feasibility gate."""
    rows = load("final_clone")
    by = index(rows)
    out = ["## 7. Cloned plate (`final_clone.jsonl`)", "",
           "| | Clone fooled the belief | Interception |", "|---|---|---|"]
    for m in ("no_gate", "proposed"):
        g = list(by[m].values())
        label = "**With gate**" if m == "proposed" else NAMES[m]
        out.append(f"| {label} | {rate(g, 'clone_accepted')} | {rate(g)} |")
    out += ["", f"- Interception, with gate vs without, paired: {versus(by['proposed'], by['no_gate'])}",
            f"- Clone fooled, without gate vs with, paired: {versus(by['no_gate'], by['proposed'], 'clone_accepted')}"]
    return "\n".join(out)


def units_section() -> str:
    """Section 8: interception by fleet size, one log per unit count."""
    out = ["## 8. Number of police units (`final_k{1,2,4,6,8}.jsonl`)", "",
           "| Units | B1 checkpoints | B2 plan once | **Proposed** | Proposed vs B2, W / L, p |",
           "|---|---|---|---|---|"]
    for k in (1, 2, 4, 6, 8):
        by = index(load(f"final_k{k}"))
        cells = [rate(list(by[m].values())) for m in ("b1_static", "b2_once", "proposed")]
        out.append(f"| {k} | " + " | ".join(cells) + f" | {versus(by['proposed'], by['b2_once'])} |")
    return "\n".join(out)


def sumo_section() -> str:
    """Section 9: SUMO pilot by traffic demand; failed episodes (rows with "error") are left out."""
    rows = [r for r in load("sumo_pilot") if "error" not in r]
    methods = ("b0_chase", "b1_static", "b2_once", "proposed")
    out = ["## 9. SUMO replication pilot (`sumo_pilot.jsonl`)", "",
           "| Demand | " + " | ".join(NAMES[m] for m in methods) + " | Proposed vs B2, W / L, p |",
           "|---|" + "---|" * (len(methods) + 1)]
    for d in sorted({r["demand"] for r in rows}):
        by = index([r for r in rows if r["demand"] == d])
        cells = [rate(list(by[m].values())) for m in methods]
        out.append(f"| {d} | " + " | ".join(cells) + f" | {versus(by['proposed'], by['b2_once'])} |")
    return "\n".join(out)


def multi_section() -> str:
    """Sections 10 and 10a: two suspects; each method against severity-weighted on the same seeds."""
    out = ["## 10. Two suspects at once (`multi_suspect.jsonl`)", "",
           "| Method | Severe caught | Minor caught | Severe, vs weighted: W / L, p |", "|---|---|---|---|"]
    by = index(load("multi_suspect"))
    labels = {"weighted": "**Severity-weighted, useful locks**", "equal": "Equal weights, useful locks",
              "hard_lock": "Severity-weighted, hard locks", "no_lock": "Severity-weighted, no lock",
              "split": "Units split per case"}
    for m in [m for m in labels if m in by]:
        g = list(by[m].values())
        vs = "—" if m == "weighted" else versus(by["weighted"], by[m], "caught_severe")
        out.append(f"| {labels[m]} | {rate(g, 'caught_severe')} | {rate(g, 'caught_minor')} | {vs} |")
    out += ["", "### 10a. Unit scarcity, crimes within 800 m (`multi_scarce_k{1,2,3,4}_near.jsonl`)", "",
            "| Units | Severe caught: weighted | Severe caught: equal | Minor caught: weighted | Minor caught: equal "
            "| Severe, weighted vs equal: W / L, p |", "|---|---|---|---|---|---|"]
    for k in (1, 2, 3, 4):
        by = index(load(f"multi_scarce_k{k}_near"))
        w, e = list(by["weighted"].values()), list(by["equal"].values())
        out.append(f"| {k} | {rate(w, 'caught_severe')} | {rate(e, 'caught_severe')} | {rate(w, 'caught_minor')} "
                   f"| {rate(e, 'caught_minor')} | {versus(by['weighted'], by['equal'], 'caught_severe')} |")
    return "\n".join(out)


def main() -> str:
    parts = ["# Intervals and paired tests for the planner results",
             "", "Generated by `scripts/result_intervals.py` from the saved episode logs; no new simulations. "
             "Rates: k/n = rate (95% Wilson interval). Comparisons: wins / losses on the same seeds, exact "
             "two-sided McNemar p.", ""]
    for section in (coverage_section, clone_section, units_section, sumo_section, multi_section):
        parts += [section(), ""]
    return "\n".join(parts)


if __name__ == "__main__":
    print(main())
