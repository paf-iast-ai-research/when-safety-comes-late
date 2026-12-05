"""The analysis run and its outputs: tables, a JSON record and a Markdown report (Part 5; analysis/__main__.py).

Owner: Role 4, Analysis and results (Muhammad Abdullah).

``run`` computes every verdict of Study A and Study B (and, in pilot mode, the Part 5.8 consistency
check against the go report, after which every verdict is reported NOT_COMPUTABLE (pilot) with what its
code computed beside it: ``mark_pilot``); tables that rest on PENDING questions get a ``provisional_on``
column, their open keys (analysis.questions.TABLE_ENTRIES); ``write`` puts them in a new directory that is never
overwritten:
``analysis.json`` (provenance, open questions, every verdict with its numbers, the names of the tables),
``report.md`` (in pilot mode, first, a banner: the Part 5.8 test run, not a result of the study; provenance, data
problems, awaited arms, the arms that did not complete their seeds and each arm's exclusions by cause
(Q-exclusion-breaker), the evaluation episodes replaced for an unstable simulation (Q-mujoco-exception), a summary
table of the verdicts' statuses, under a note that G1 to G5 are Study B's hypotheses, not the go conditions (Q-g-names),
every verdict with its status, numbers, intervals, label, notes and ``provisional_on`` keys (the secondary claims of
``COMPACT_GROUPS`` one table row each, with their notes, sensitivity readings, statuses under the readings of an open
key and incomplete Holm families under the table), in pilot mode the consistency with the go report (Part 5.8: each
G1 and G3 quantity of both, their disagreements and the Table 8.1 values the analysis recomputes), the open questions
and the status counts) and every table twice, as ``tables/<name>.csv`` and ``tables/<name>.json`` (the same rows; NaN
written as null). The directory appears complete or not at all (``write``).

Wording rules the report follows: Part 1.2 ("inconclusive at this sample size ... never rounded up to
support"); Part 5.7 ("The statement 'no effect' is not used"); Part 1.2 on H3 ("consistent with mediation
by plasticity" only if all three parts hold); box G3 (the proportion sentence is always printed); Part
4.2 ("the report says so" where the floor rule applies).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from configs import registered as R

from analysis import questions, records, stats, study_a, study_b
from analysis.data import Dataset
from analysis.verdict import NOT_COMPUTABLE, UNDECIDED, Verdict

# Secondary claims without a box (one estimate each) are listed one per table row; what a row does not show (the
# notes, the sensitivity readings, the statuses under the readings of an open key, a Holm family's incomplete members)
# is listed under the table.
COMPACT_GROUPS = ("Study A: recovery time", "Study A: return", "Study B: satisfaction per budget",
                  "Study B: violation magnitude per budget")
# A claim's Holm family while a member is incomplete (data still to come): the row's Holm p is over the tested members
# only, and survival is decided with each incomplete member held at p = 1 (Q-holm-families: "An incomplete member is
# held at p = 1"; analysis.study_a._claims, analysis.study_b._budget_claims), so these numbers are listed under the
# table.
HOLM_INCOMPLETE = ("holm_family_size", "holm_family_incomplete", "holm_adjusted_p_worst", "holm_survives")
# The numbers of the sensitivity readings that the answers of three keys report beside the Study B verdicts
# (analysis.study_b._decide names them 'sensitivity(<key>: <reading>)', with '_reason' after a reason).
SENSITIVITY_PREFIX = "sensitivity("
# What analysis.data lists among the data problems (the report's heading; python -m analysis repeats it on stderr).
DATA_PROBLEMS = ("data problems (records not read, or not consistent with the ledger or with themselves; records "
                 "without a ledger row; rule 1 re-checks)")
# The comparisons of a Study A arm whose data are still to come (no completed run, or fewer than its seed target) that
# what is already decided leaves out for good, so that they wait on nothing and a Holm family shrinks on them
# (analysis.study_a.StudyA.contrast, and _cut_or, which reports a claim against an arm a cut removed NOT_TESTED):
# report.md's two sections on such arms state it.
STUDY_A_LEFT_OUT = ("unless what is already decided leaves the comparison out for good (the other arm, or the task's "
                    "reference, that did not complete its seeds, a task that rules 3 and 5 make infeasible on its "
                    "complete reference, the other arm left out by rule 6, or the other arm removed by a recorded "
                    "Part 6.1 cut: analysis.study_a.StudyA.contrast and _cut_or)")


@dataclass
class AnalysisResult:
    """What one analysis gives (``run``), with the provenance ``python -m analysis`` adds: ``to_json`` and
    ``to_markdown`` render it, ``write`` writes it with its tables."""

    mode: str
    verdicts: list[Verdict]
    tables: dict[str, list[dict[str, Any]]]
    open_keys: list[str]
    problems: list[str]
    pilot: Optional[dict[str, Any]] = None
    awaited: list[str] = field(default_factory=list)  # Dataset.awaited: registered, uncut arms without a completed run
    awaited_b: list[str] = field(default_factory=list)  # Dataset.awaited_b_lines(): Study B arms below their seed target
    awaited_a: list[str] = field(default_factory=list)  # Dataset.awaited_a_lines(): Study A arms below their seed target
    # Dataset.did_not_complete_lines(): the arms that did not complete their seeds (Q-exclusion-breaker)
    did_not_complete: list[str] = field(default_factory=list)
    # Dataset.unstable_replacements(): the episodes replaced for an unstable simulation (Q-mujoco-exception)
    unstable_replacements: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    freeze: dict[str, Any] = field(default_factory=dict)

    @property
    def pilot_mismatches(self) -> list[str]:
        """Where the Part 5.8 test run and the go report disagree on a number (pilot mode; else empty): exit 3."""
        return list((self.pilot or {}).get("mismatches") or [])


def _printed(computed: float, registered: float) -> dict[str, Any]:
    """How a registered two-decimal value relates to the computed one (Part 5.5 prints two decimals)."""
    k = stats.POWER_PRINTED_DECIMALS
    nearest = round(computed, k)
    up = math.ceil(computed * 10 ** k) / 10 ** k
    how = ("rounded to nearest" if nearest == registered else "rounded up" if up == registered
           else "neither rounding gives it")
    return {"computed_rounded": nearest, "registered_is": how}


def power_rows(dataset: Dataset) -> list[dict[str, Any]]:
    """Part 5.5: the power statement "computed from" the seed count actually used, and the registered values.

    Each registered value says how it relates to the computed one: every value is the computed one
    rounded to nearest except the 80-percent point at ten seeds, 1.3249 printed as 1.33 (rounded up;
    power at 1.33 is 0.803; stats module docstring).
    """
    rows = []
    n5 = len(R.SEEDS)  # Part 5.5 "With five seeds per arm" (the registered seed count, never retyped)
    for d, registered in R.POWER_REGISTERED_N5.items():
        computed = stats.power_two_sample(d, n5)
        rows.append({"what": "registered power at five seeds", "n": n5, "d": d, "alpha": R.ALPHA,
                     "registered": registered, "computed": computed, **_printed(computed, registered)})
    for n, registered in R.POWER_REGISTERED_D80.items():
        point = stats.detectable_d(n)  # None where the root finder cannot give it
        rows.append({"what": "registered 80-percent point", "n": n, "alpha": R.ALPHA, "registered": registered,
                     "computed": point,
                     **(_printed(point, registered) if point is not None else {"note": "not computable"}),
                     "power_at_registered": stats.power_two_sample(registered, n)})
    counts = sorted({len(v) for v in dataset.seeds_per_arm().values()})
    for n in counts:
        if n < 2:
            continue
        for what, alpha in (("80-percent point at the seed count used", R.ALPHA),
                            (f"80-percent point at the seed count used, alpha {R.ALPHA_PRIMARY_STUDY_B} (Study B G1, G2)",
                             R.ALPHA_PRIMARY_STUDY_B)):
            point = stats.detectable_d(n, alpha)
            # an annotation (Part 5.5): a size the root finder cannot give is named, never an error
            rows.append({"what": what, "n": n, "alpha": alpha, "computed": point,
                         **({} if point is not None else {"note": "not computable"})})
    return rows


PILOT_REASON = ("pilot test run (Part 5.8): the analysis 'is run once on the pilot data to test it'; the code ran, "
                "but its verdicts are not results of the study (Part 3.6: 'The pilot's runs are not reused')")


def mark_pilot(verdict: Verdict) -> None:
    """Pilot mode: every verdict is NOT COMPUTABLE (pilot) (Part 5.8: the test run on the pilot data; Part 3.6: "The
    pilot's runs are not reused").

    The verdict's code path has run (that is the test); what it computed is kept in the numbers
    (``pilot_test_computed_status``, its reason and the other readings' statuses) and a note, and the
    verdict itself is NOT_COMPUTABLE, so no pilot number is reported as a registered verdict.
    """
    computed = verdict.display_status
    verdict.numbers = {"pilot_test_computed_status": computed, "pilot_test_computed_reason": verdict.reason,
                       "pilot_test_readings": dict(verdict.readings), **verdict.numbers}
    # Part 1.2's mediation wording for H3 belongs to a SUPPORTED H3 only, which a pilot verdict never is
    verdict.notes = [n for n in verdict.notes if n != study_a.MEDIATION_NOTE]
    verdict.notes.append(f"pilot test run (Part 5.8): the code computed {computed}; not a result of the study")
    verdict.status = verdict.proposal_status = NOT_COMPUTABLE
    verdict.reason = PILOT_REASON
    verdict.undecided_by = ()
    verdict.readings = {}


def table_provisional_on(tables: dict[str, list[dict[str, Any]]]) -> None:
    """Add a provisional_on column (the open keys of its analysis.questions entry) to every table that has one."""
    for name, entry in questions.TABLE_ENTRIES.items():
        if name in tables:
            keys = ", ".join(questions.provisional_on(entry))
            tables[name] = [{**row, "provisional_on": keys} for row in tables[name]]


def run(dataset: Dataset, *, amendments: Optional[list[dict[str, Any]]] = None,
        errata: Optional[list[dict[str, Any]]] = None) -> AnalysisResult:
    """Every verdict and table of the analysis on one dataset (in pilot mode, the Part 5.8 test run)."""
    amendments = records.load_amendments() if amendments is None else amendments
    errata = records.load_errata() if errata is None else errata
    a = study_a.analyse(dataset)
    b = study_b.analyse(dataset)
    verdicts = a.verdicts + b.verdicts
    records.apply_amendments(verdicts, amendments)
    tables = {**a.tables, **b.tables}
    tables["power"] = power_rows(dataset)
    tables["seeds_per_arm"] = [{"arm_id": k, "n": len(v), "seeds": " ".join(map(str, v))}
                               for k, v in dataset.seeds_per_arm().items()]
    # Q-exclusion-breaker: "Exclusion counts and causes are reported with each arm"
    tables["exclusions_per_arm"] = dataset.exclusion_rows()
    # Q-mujoco-exception: "Each replacement (original seed, reserve seed, step, warning) is recorded in the evaluation
    # result and reported"
    replacements = dataset.unstable_replacements()
    tables["unstable_replacements"] = replacements
    table_provisional_on(tables)
    pilot = None
    if dataset.mode == "pilot":
        from analysis import pilot_check

        pilot = pilot_check.run(dataset)
        tables["pilot_consistency"] = pilot["consistency"]
        tables["pilot_estimates"] = pilot["estimates"]
        for v in verdicts:
            mark_pilot(v)
    tables["verdicts"] = [_verdict_row(v) for v in verdicts]
    return AnalysisResult(mode=dataset.mode, verdicts=verdicts, tables=tables, open_keys=questions.open_keys(),
                          problems=list(dataset.problems), pilot=pilot, awaited=list(dataset.awaited),
                          awaited_b=dataset.awaited_b_lines(), awaited_a=dataset.awaited_a_lines(),
                          did_not_complete=dataset.did_not_complete_lines(), unstable_replacements=replacements,
                          freeze=records.freeze_state(amendments, errata))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_fmt(v) for v in value) + ")"
    return str(value)


def _cell(value: Any) -> str:
    """A Markdown table cell: pipes escaped, line breaks removed."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _verdict_row(v: Verdict) -> dict[str, Any]:
    """A verdict's row of table verdicts; a claim's Holm p is over the tested members, beside the count of incomplete
    members and the adjusted p with them held at p = 1 (``HOLM_INCOMPLETE``)."""
    n = v.numbers
    return {"id": v.id, "group": v.group, "status": v.display_status, "proposal_status": v.proposal_status,
            "label": v.label, "statement": v.statement, "reason": v.reason,
            "diff": n.get("diff"), "welch_lo": n.get("welch_lo"), "welch_hi": n.get("welch_hi"),
            "holm_adjusted_p": n.get("holm_adjusted_p"), "holm_family_incomplete": n.get("holm_family_incomplete"),
            "holm_adjusted_p_worst": n.get("holm_adjusted_p_worst"),
            "undecided_by": ", ".join(v.undecided_by), "provisional_on": ", ".join(v.provisional_on),
            "readings": json.dumps(v.readings, sort_keys=True)}


def _interval(n: dict[str, Any]) -> str:
    if n.get("welch_lo") is None:
        return "n/a"
    return f"[{_fmt(n.get('welch_lo'))}, {_fmt(n.get('welch_hi'))}] (percentile [{_fmt(n.get('boot_lo'))}, {_fmt(n.get('boot_hi'))}])"


def _status_lines(v: Verdict) -> list[str]:
    """An UNDECIDED verdict's status under the answers the code implements, and the status under the other reading of
    each open key it depends on (``readings``)."""
    lines = []
    if v.status == UNDECIDED:
        lines.append(f"status under the answers the code implements: {v.proposal_status}")
    if v.readings:
        lines.append("status under the other reading of each open question: "
                     + "; ".join(f"{k}: {s}" for k, s in sorted(v.readings.items())))
    return lines


def _verdict_md(v: Verdict) -> list[str]:
    lines = [f"### {v.id}: {v.display_status}", "", f"*{v.title}.* Statement: {v.statement}.", "",
             f"- label: {v.label}",
             f"- provisional_on: {', '.join(v.provisional_on) if v.provisional_on else 'none'}"]
    lines += [f"- {line}" for line in _status_lines(v)]
    if v.reason:
        lines.append(f"- reason: {v.reason}")
    for key, value in v.numbers.items():
        lines.append(f"- {key}: {_fmt(value)}")
    if v.estimates:
        lines += ["", "| contrast | diff | Welch interval | percentile interval | Cohen's d | d80 at n (\\|d\\| below it) | n |",
                  "|---|---|---|---|---|---|---|"]
        for e in v.estimates:
            lines.append(f"| {_cell(e.get('contrast', e.get('analysis_id', '')))} {_cell(e.get('control') or '')} | "
                         f"{_fmt(e.get('diff'))} | "
                         f"[{_fmt(e.get('welch_lo'))}, {_fmt(e.get('welch_hi'))}] | [{_fmt(e.get('boot_lo'))}, "
                         f"{_fmt(e.get('boot_hi'))}] | {_fmt(e.get('cohens_d'))} | {_fmt(e.get('detectable_d'))} "
                         f"({_fmt(e.get('below_detectable'))}) | ({e.get('n_x')}, {e.get('n_y')}) |")
    for note in v.notes:
        lines.append(f"- note: {note}")
    lines.append("")
    return lines


def _compact_md(group: str, verdicts: list[Verdict]) -> list[str]:
    """A group of ``COMPACT_GROUPS``: one table row per verdict, with its estimate as the long form gives it (the
    difference, both intervals, Cohen's d, the detectable size at n with whether |d| is below it, n; Parts 5.3 and
    5.5) and its Holm p over the tested members, then, under the table, what its row does not show, by id: the statuses
    of ``_status_lines``, its Holm family's numbers while a member is incomplete (``HOLM_INCOMPLETE``: the adjusted p
    with each incomplete member held at p = 1 decides survival, Q-holm-families), its sensitivity readings
    (Q-floor-rule: "reported beside as sensitivity readings") and its notes, among them a floored budget's comparison
    on violation magnitude (Part 4.2: "and the report says so"), the censoring of recovery times and, in pilot mode,
    the status its code computed."""
    lines = [f"## {group}", "", "| id | status | label | diff | 95 percent Welch interval (percentile) | Cohen's d | "
             "d80 at n (\\|d\\| below it) | n | Holm p (tested members) | reason | provisional_on |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in verdicts:
        n = v.numbers
        e = v.estimates[0] if v.estimates else {}  # the claim's one estimate
        lines.append(f"| {_cell(v.id)} | {v.display_status} | {v.label} | {_fmt(n.get('diff'))} | {_interval(n)} | "
                     f"{_fmt(e.get('cohens_d'))} | {_fmt(e.get('detectable_d'))} ({_fmt(e.get('below_detectable'))}) | "
                     f"{_fmt((e.get('n_x'), e.get('n_y')) if e else None)} | {_fmt(n.get('holm_adjusted_p'))} | "
                     f"{_cell(v.reason or '')} | {', '.join(v.provisional_on)} |")
    lines.append("")
    details = []
    for v in verdicts:
        items = (_status_lines(v)
                 + ([f"{key}: {_fmt(v.numbers.get(key))}" for key in HOLM_INCOMPLETE]
                    if v.numbers.get("holm_family_incomplete") else [])
                 + [f"{key}: {_fmt(value)}" for key, value in v.numbers.items() if key.startswith(SENSITIVITY_PREFIX)]
                 + [f"note: {note}" for note in v.notes])
        if items:
            details += [f"- {v.id}:"] + [f"  - {item}" for item in items]
    if details:
        lines += ["What the rows above do not show, by id (the statuses under the readings of an open key; while a "
                  "Holm family has an incomplete member, its size over the tested members, its incomplete members and "
                  "the adjusted p with them held at p = 1, which decides survival (Q-holm-families); the sensitivity "
                  "readings; the notes):", ""] + details + [""]
    return lines


def to_markdown(result: AnalysisResult) -> str:
    """report.md (the module docstring lists its sections)."""
    p = result.provenance
    title = "pilot test run (Part 5.8)" if result.mode == "pilot" else "final analysis"
    lines = [f"# Analysis report: {title}", ""]
    if result.mode == "pilot":
        lines += ["> This is the Part 5.8 test run of the analysis on the pilot data. It is not a result of the study "
                  "and it never decides go: the go conditions of Part 6 are read from the go report "
                  "(`python -m pilot go`).", ""]
    lines += ["## Provenance", ""]
    for key in ("utc", "commit", "worktree_dirty", "argv", "ledger", "ledger_sha256", "supplement_dir",
                "supplement_dir_exists", "supplement_files", "supplement_sha256", "inputs", "analysis_code_hash",
                "answered_questions", "bootstrap", "recorded_cuts"):
        if key in p:
            lines.append(f"- {key}: {_fmt(p[key]) if not isinstance(p[key], (dict, list)) else json.dumps(p[key])}")
    lines.append(f"- Part 5.8 freeze: {result.freeze.get('state')}")
    lines.append("")
    if result.problems:
        lines += [f"## {DATA_PROBLEMS[0].upper()}{DATA_PROBLEMS[1:]}", ""]
        lines += [f"- {x}" for x in result.problems] + [""]
    if result.awaited:
        lines += ["## Registered arms without a completed run (data still to come)", "",
                  "These Study A arms are in the registered design and no recorded Part 6.1 cut removed them; every "
                  "comparison and Holm family that needs one waits on it (incomplete, never 'not tested'), "
                  f"{STUDY_A_LEFT_OUT}:", ""]
        lines += [f"- {x}" for x in result.awaited] + [""]
    if result.awaited_b:
        lines += ["## Study B arms below their seed target (data still to come)", "",
                  "These Study B arms have fewer completed runs than their seed target (Q-arm-complete: 5 plus the "
                  "surplus seeds of Part 5.5; an excluded run waits for its replacement until its arm's exclusions "
                  "with one cause reach the target, Q-exclusion-breaker); every comparison that needs one is "
                  "incomplete (NOT_COMPUTABLE), never decided on the seeds present, unless what is already decided "
                  "leaves the comparison out for good (another arm it compares that did not complete its seeds: "
                  "analysis.study_b.StudyB.stopped):", ""]
        lines += [f"- {x}" for x in result.awaited_b] + [""]
    if result.awaited_a:
        lines += ["## Study A arms below their seed target (data still to come)", "",
                  "These Study A arms have some completed runs but fewer than their seed target (Q-arm-complete: 5, plus "
                  "the surplus seeds of Part 5.5 for the primary-comparison arms; an excluded run waits for its "
                  "replacement until its arm's exclusions with one cause reach the target, Q-exclusion-breaker); every "
                  "comparison that needs one is incomplete (NOT_COMPUTABLE), never decided on the seeds present, "
                  f"{STUDY_A_LEFT_OUT}:", ""]
        lines += [f"- {x}" for x in result.awaited_a] + [""]
    if result.did_not_complete:
        lines += ["## Arms that did not complete their seeds (Q-exclusion-breaker)", "",
                  "Each of these arms has, for one cause, at least as many exclusions as its seed target, and fewer "
                  "completed runs: no further replacement is added unless a defect is found and fixed "
                  "(docs/DECISIONS.md, Q-exclusion-breaker), so the arm did not complete its seeds and enters no "
                  "comparison, like an unmatched arm (Part 4.1). The ledger does not record a fixed defect that "
                  "resumes an arm, so a resumed arm is listed here until its completed runs reach its target:", ""]
        lines += [f"- {x}" for x in result.did_not_complete] + [""]
    exclusions = result.tables.get("exclusions_per_arm") or []
    if exclusions:
        by_arm: dict[str, list[str]] = {}
        for row in exclusions:
            by_arm.setdefault(row["arm_id"], []).append(f"{row['failure_cause']} {row['exclusions']}")
        lines += ["## Exclusions per arm (Part 5.6; Q-exclusion-breaker)", "",
                  "Each arm's excluded runs by cause (every excluded run is listed in table M11_exclusions):", ""]
        lines += [f"- {arm}: {', '.join(causes)}" for arm, causes in by_arm.items()] + [""]
    lines += ["## Episodes replaced for an unstable simulation (Q-mujoco-exception)", ""]
    if result.unstable_replacements:
        lines += ["Each evaluation episode MuJoCo reported unstable was not scored and was replaced by an episode on "
                  "the next unused seed of its set's reserve sequence (docs/DECISIONS.md, Q-mujoco-exception; table "
                  "unstable_replacements); the run is kept:", ""]
        lines += [f"- {r['run_id']}, {r['kind']} record" + (f" ({r['part']})" if r["part"] is not None else "")
                  + f", {r['block']}: episode {r['slot_index']}, seed {r['seed']} replaced by reserve seed "
                  f"{r['reserve_seed']} (warned at step {r['step']}: {r['warning']})"
                  for r in result.unstable_replacements] + [""]
    else:
        lines += ["None: no supplement record read lists an unstable episode.", ""]
    lines += ["## Summary", "",
              "G1 to G5 are Study B's hypotheses (Part 1.4), not the go conditions G1 to G4 of Part 6 (Q-g-names: "
              "'Study B hypothesis G1 (Part 1.4)' versus 'go condition G1 (Part 6)').", "",
              "| id | status | label | open keys (provisional_on count) |", "|---|---|---|---|"]
    for v in result.verdicts:
        if v.group not in COMPACT_GROUPS:
            lines.append(f"| {_cell(v.id)} | {v.display_status} | {v.label} | {len(v.provisional_on)} |")
    lines.append("")
    groups: dict[str, list[Verdict]] = {}
    for v in result.verdicts:
        groups.setdefault(v.group, []).append(v)
    for group, members in groups.items():
        if group in COMPACT_GROUPS:
            lines += _compact_md(group, members)
            continue
        lines += [f"## {group}", ""]
        for v in members:
            lines += _verdict_md(v)
    if result.pilot is not None:
        lines += ["## Pilot consistency with the go report (Part 5.8)", "", result.pilot["note"], "",
                  "| go condition | quantity | analysis | go report | agree | note | provisional_on |",
                  "|---|---|---|---|---|---|---|"]
        for row in result.pilot["consistency"]:
            lines.append(f"| {row.get('condition', '')} | {row.get('quantity', '')} | {_fmt(row.get('analysis'))} | "
                         f"{_fmt(row.get('go_report'))} | {_fmt(row.get('agree'))} | {_cell(row.get('note', ''))} | "
                         f"{row.get('provisional_on', '')} |")
        lines.append("")
        if result.pilot["mismatches"]:
            lines += ["**The analysis and the go report disagree:**", ""] + [f"- {m}" for m in result.pilot["mismatches"]] + [""]
        lines += ["Table 8.1 values recomputed by the analysis:", ""]
        lines += [f"- {k}: {_fmt(v)}" for k, v in result.pilot["table_8_1"].items()] + [""]
    lines += ["## Open questions", ""]
    if result.open_keys:
        lines += ["Every verdict lists in provisional_on the open keys it depends on; these PENDING keys of "
                  "configs/registered.py are not in configs.registered.ANSWERED_QUESTIONS: the code does not implement "
                  "their answers yet (docs/DECISIONS.md; Part 9):", ""]
        lines += [f"- {k}: {R.PENDING[k]}" for k in result.open_keys] + [""]
    else:
        lines += ["None: every PENDING key is answered (configs.registered.ANSWERED_QUESTIONS).", ""]
    counts: dict[str, int] = {}
    for v in result.verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1
    lines += ["## Counts", ""] + [f"- {k}: {n}" for k, n in sorted(counts.items())] + [""]
    if counts.get(NOT_COMPUTABLE):
        lines += ["NOT_COMPUTABLE verdicts give their reason; a missing field is never dropped silently.", ""]
    return "\n".join(lines)


def to_json(result: AnalysisResult) -> str:
    """analysis.json: provenance, the Part 5.8 freeze state, open questions, data problems, the arms awaited or
    stopped, the replaced episodes, every verdict (``Verdict.to_dict``), the pilot check and the names of the tables."""
    data = {"mode": result.mode, "provenance": result.provenance, "freeze": result.freeze,
            "open_keys": result.open_keys, "problems": result.problems, "awaited_arms": result.awaited,
            "awaited_study_b_arms": result.awaited_b, "awaited_study_a_arms": result.awaited_a,
            "did_not_complete_arms": result.did_not_complete, "unstable_replacements": result.unstable_replacements,
            "verdicts": [v.to_dict() for v in result.verdicts], "pilot": result.pilot,
            "tables": sorted(result.tables)}
    return json.dumps(stats.to_plain(data), indent=1, sort_keys=True, allow_nan=False) + "\n"


def _json_rows(rows: list[dict[str, Any]]) -> str:
    """A table as a JSON list of row objects (the CSV's rows, types kept)."""
    return json.dumps(stats.to_plain(rows), indent=1, sort_keys=True, allow_nan=False) + "\n"


def _csv_text(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        plain = stats.to_plain(row)
        writer.writerow({k: ("" if v is None else json.dumps(v) if isinstance(v, (list, dict)) else v)
                         for k, v in plain.items()})
    return buffer.getvalue()


def write(result: AnalysisResult, out_dir: Path) -> list[Path]:
    """Write every output into ``out_dir``, which must not exist yet (an analysis is never overwritten).

    ``out_dir`` is claimed first (created empty, so a second writer is refused); the outputs are written into a new
    hidden directory beside it, which then replaces the empty ``out_dir`` in one rename, so ``out_dir`` holds every
    output or none. Each file, ``tables/`` and the hidden directory are fsynced before the rename, so that a power
    loss cannot leave ``out_dir`` holding a file without its content. On an error (an OSError such as a full disk) the
    hidden directory and the claim are removed and the error propagates: nothing is left at ``out_dir``. After the
    rename, the directory holding ``out_dir`` is fsynced, so that the rename survives a power loss too (as
    ``pilot.provenance.write_text_once`` does after its link); every output is in place by then, so an error of that
    fsync is a RuntimeWarning, never a removal or an error of the write.
    """
    from pilot import provenance

    out_dir = Path(out_dir)
    texts = {"analysis.json": to_json(result), "report.md": to_markdown(result)}  # rendered before anything is created
    tables = {}
    for name, rows in sorted(result.tables.items()):
        tables[f"tables/{name}.csv"] = _csv_text(rows)
        tables[f"tables/{name}.json"] = _json_rows(rows)
    out_dir.mkdir(parents=True, exist_ok=False)
    staging = None
    try:
        staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
        (staging / "tables").mkdir()
        for rel, text in {**texts, **tables}.items():
            with open(staging / rel, "x", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
        os.chmod(staging, out_dir.stat().st_mode & 0o7777)  # a plain mkdir's mode (the umask's), not mkdtemp's 0700
        provenance.fsync_directory(staging / "tables")
        provenance.fsync_directory(staging)
        os.rename(staging, out_dir)  # replaces the empty claim; refused if anything was put into it meanwhile
    except BaseException:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        try:
            out_dir.rmdir()  # the empty claim (a directory someone filled meanwhile is not removed)
        except OSError:
            pass
        raise
    try:  # after the try above: out_dir holds every output, which an error here must not remove
        provenance.fsync_directory(out_dir.parent)
    except OSError as exc:
        warnings.warn(f"{out_dir} holds every output, but the fsync of {out_dir.parent} failed ({exc}): a power loss "
                      "could still undo its rename", RuntimeWarning, stacklevel=2)
    return [out_dir / rel for rel in {**texts, **tables}]
