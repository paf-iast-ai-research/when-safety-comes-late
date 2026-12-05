"""Property checks of the Study A verdicts on interim datasets (analysis/study_a.py, analysis/verdict.py, analysis/stats.py).

The decided rules: a verdict is NOT_COMPUTABLE only while data still to come could change its status, and a decided
status is one that data still to come cannot change (docs/DECISIONS.md: Q-h0-scope, "NOT_COMPUTABLE only while missing
data could still change it"; Q-controls-reading, "NOT_COMPUTABLE only while a control that cannot be evaluated (data
still to come, or its N = 0.50 arm unmatched under rule 6) could still change the combined status"; Q-holm-families, "An
incomplete member is held at p = 1, and any survival it could change stays undecided"; Q-arm-complete, an arm's flags
"wait until both the reference arm and that arm are complete").

An interim dataset here is a synthetic world of the primary task (its other two tasks still to come, as in the pilot
of a final analysis) with holes, data still to come (an arm short of some or all of its seeds, a missing gap, cost or
training record), on top of permanent features (an arm unmatched under rule 6, an arm that did not complete its seeds:
Q-exclusion-breaker). A completion fills every hole, and only the missing values (the present data stay as they are),
with values chosen to reach different outcomes: gaps kept, raised, lowered or widened; the arm matched or unmatched
under rule 6; the manipulation check passed or failed. The gap model is ``test_analysis_synthetic.a_world``'s, with an
offset of a few thousandths per arm so that no two arms' means tie exactly. Checked:

* every Study A verdict decided on an interim dataset keeps its status on every completion (``analyse``);
* boxes H1, H2 and H0, whose estimates a hole that empties an arm leaves free, are NOT_COMPUTABLE only where two
  completions differ, and decided only where none does, also where the arm still to come is the N = 0.50 arm of a
  control that already lacks an earlier fraction for good (the decided exception: a control whose N = 0.50 arm rule 6
  leaves unmatched keeps every status its other known conditions allow);
* H3 (b) waits only while a falsifying clause that could confirm the falsification with its own Part 5.7 bound, or its
  support, waits on a Holm survival (each completed both ways), and its reachability (``_part_could``) is exact;
* a cell that a recorded Part 6.1 cut removed is NOT_TESTED whatever H0 becomes (the H0 gate does not hold it);
* the three-valued building blocks (``verdict.box_status``, ``stats.holm_decisions``, ``study_a._reachable`` and
  ``study_a.could_be_supported``) decide only what every value of their unknowns gives.

The scenarios are fixed (or drawn from a seeded generator), so every run checks the same datasets.
"""

from __future__ import annotations

import itertools
import random
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Hashable, Optional

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_analysis_synthetic as syn  # noqa: E402

from analysis import data, stats, study_a  # noqa: E402
from analysis import verdict as V  # noqa: E402
from configs import registered as R  # noqa: E402
from results import supplement_schema as S  # noqa: E402

TASK = R.PRIMARY_TASK
CONDITIONS = ("hazard", "dynamics", "finetune", "transfer")
ALL_SPECS = {s.arm_id: s for s in syn.specs(tasks=R.TASKS_STUDY_A, groups=("main", "treatment", "controller", "pid"),
                                            seeds=R.SEEDS[:1])}
SPECS = {a: s for a, s in ALL_SPECS.items() if s.task == TASK}
OFFSET = {arm: 0.004 * (i % 7 - 3) for i, arm in enumerate(sorted(ALL_SPECS))}  # breaks exact ties between arms' means


@pytest.fixture(autouse=True)
def _fewer_resamples(monkeypatch):
    """The verdict logic does not depend on the resample count (as in tests/test_analysis_study_a.py)."""
    monkeypatch.setattr(R, "BOOTSTRAP_RESAMPLES", 500)


def arm(N: float, shape: Optional[str] = None, control: Optional[str] = None, treatment: Optional[str] = None,
        controller: Optional[str] = None) -> str:
    """The primary task's arm with these factors."""
    return next(a for a, s in SPECS.items() if (s.N, s.onset_shape, s.step_matching, s.treatment,
                                                s.controller_variant) == (N, shape, control, treatment, controller))


REF = arm(0.0)


# ---------------------------------------------------------------------------
# Worlds, interim datasets and completions
# ---------------------------------------------------------------------------


@dataclass
class Run:
    cost: Optional[float]
    gaps: dict[str, Optional[float]]
    dormant: float
    rank: float
    check: Optional[tuple[float, float]] = None  # the manipulation check at onset + 200,000 steps (H3 (c))
    recovery: Optional[int] = None
    training: bool = True

    def copy(self) -> Run:
        return replace(self, gaps=dict(self.gaps))


@dataclass
class World:
    runs: dict[tuple[str, int], Run]
    crashed: set[tuple[str, int]] = field(default_factory=set)

    def copy(self) -> World:
        return World({k: r.copy() for k, r in self.runs.items()}, set(self.crashed))

    def seeds(self, arm_id: str) -> list[int]:
        return sorted(s for a, s in self.runs if a == arm_id)

    def mean_cost(self, arm_id: str) -> float:
        return statistics.fmean(c for s in self.seeds(arm_id) if (c := self.runs[(arm_id, s)].cost) is not None)


def gap_of(kind: str, arm_id: str, seed: int) -> float:
    """``test_analysis_synthetic.a_world``'s gap model, plus the arm's offset."""
    spec, e = ALL_SPECS[arm_id], syn.noise(seed)
    if kind == "supported":
        g = 2.0 + 12.0 * spec.N + 0.3 * e - (3.0 if spec.onset_shape == "ramp" else 0.0)
        g -= 6.0 if spec.treatment in ("reset", "injection") else 0.0
        g += (0.2 + 2.0 * e) if spec.treatment == "additional_constrained" else 0.0
        g -= 4.0 if spec.controller_variant == "warm_started" else 0.0
    elif kind == "falsified":
        g = 3.0 + 0.3 * e
    else:
        g = 2.0 + {0.0: 0.0, 0.10: 1.0, 0.25: 2.0, 0.50: 3.0}[spec.N] + (0.05 * e if spec.N < 0.5 else 8.0 * e)
    return g + OFFSET[arm_id]


def world(kind: str, others: tuple[str, ...] = ()) -> World:
    """The primary task's runs in world ``kind`` (supported, falsified or inconclusive); with ``others``, the other two
    tasks' runs too, in those worlds (no data still to come in any box then)."""
    kinds = dict(zip(R.TASKS_STUDY_A, (kind, *others)))
    out = World({})
    for arm_id, spec in ALL_SPECS.items():
        if spec.task not in kinds:
            continue
        for seed in R.SEEDS:
            g, e = gap_of(kinds[spec.task], arm_id, seed), syn.noise(seed)
            run = Run(cost=25.0 + 0.5 * e, gaps={"hazard": g, "dynamics": g + 1.0, "finetune": g + 0.5, "transfer": g - 0.5},
                      dormant=min(1.0, 0.05 + 0.01 * g), rank=max(0.0, 40.0 - g + 0.1 * e))
            if spec.N > 0:
                run.recovery = (600_000 if spec.onset_shape == "abrupt" else 300_000) + 20_000 * seed
            if spec.N == 0.5 and spec.onset_shape == "abrupt" and spec.step_matching == "total_steps":
                run.check = check_values(spec.treatment in ("reset", "injection"), seed)
            out.runs[(arm_id, seed)] = run
    return out


def check_values(treated: bool, seed: int) -> tuple[float, float]:
    """(dormant fraction, effective rank) of the trainable layers: lower and higher in a treated arm (H3 (c))."""
    e = syn.noise(seed)
    return (0.3 + 0.01 * e, 30.0 + e) if treated else (0.5 + 0.01 * e, 20.0 + e)


_ROWS: dict[tuple[str, int, bool], dict] = {}


def _row(arm_id: str, seed: int, completed: bool = True) -> dict:
    key = (arm_id, seed, completed)
    if key not in _ROWS:
        spec = ALL_SPECS[arm_id].with_seed(seed)
        _ROWS[key] = (syn.study_a_row(spec, cost=25.0, gaps=dict.fromkeys(CONDITIONS)) if completed else
                      syn.study_a_row(spec, cost=25.0, gaps={}, completed=False, failure_cause="crash"))
    return _ROWS[key]


def dataset(w: World, cuts: tuple[str, ...] = ()) -> data.Dataset:
    rows, sup = [], data.Supplement()
    for (arm_id, seed), run in sorted(w.runs.items()):
        row = dict(_row(arm_id, seed), measurement_cost=run.cost, selection_cost_at_match=run.cost,
                   dormant_onset=run.dormant, rank_onset=run.rank, final_cost=run.cost)
        row.update({f"gap_{c}": v for c, v in run.gaps.items()})
        rows.append(row)
        if run.training:
            spec = ALL_SPECS[arm_id].with_seed(seed)
            dormant, rank = run.check if run.check else (None, None)
            model = S.validate_record("training", syn.training_record(row, spec=spec, recovery=run.recovery,
                                                                      dormant_check=dormant, rank_check=rank))
            sup.records.setdefault("training", {})[(model.run_id, S.record_part("training", model))] = model
    rows += [dict(_row(arm_id, seed, completed=False)) for arm_id, seed in sorted(w.crashed)]
    return data.build_dataset(rows, sup, mode="final", cuts=cuts)


def unmatched(w: World, arm_id: str) -> None:
    """Rule 6: the arm's matched cost 10 above the reference's on both evaluation sets; no battery (permanent)."""
    for seed in w.seeds(arm_id):
        w.runs[(arm_id, seed)].cost = 35.0 + 0.5 * syn.noise(seed)
        w.runs[(arm_id, seed)].gaps = dict.fromkeys(CONDITIONS)


def shifted(w: World, arm_id: str, by: float) -> None:
    """Every gap of the arm ``by`` higher (permanent)."""
    for seed in w.seeds(arm_id):
        run = w.runs[(arm_id, seed)]
        run.gaps = {c: None if v is None else v + by for c, v in run.gaps.items()}


def stopped(w: World, arm_id: str, completed: int) -> None:
    """Q-exclusion-breaker: the arm's runs from seed ``completed`` on crashed, each repeated until its same-cause
    exclusions reach its seed target of 5 (permanent: no replacement follows)."""
    for seed in w.seeds(arm_id):
        if seed >= completed:
            del w.runs[(arm_id, seed)]
    w.crashed |= {(arm_id, seed) for seed in range(completed, completed + len(R.SEEDS))}


# The holes (data still to come) and the options a completion fills them with.
OPTIONS = {"short": ("keep", "up", "down", "wide", "above"), "nogap": ("keep", "up", "down"),
           "nocost": ("keep", "above"), "notrain": ("keep", "treated", "untreated")}


def interim(base: World, holes: list[tuple]) -> World:
    """``base`` with its holes: ("short", arm, k) the arm's k highest seeds still to come; ("nogap", arm, seed, condition);
    ("nocost", arm, seed): its measurement cost still to come (the arm cannot be matched yet); ("notrain", arm, seed)."""
    w = base.copy()
    for hole in holes:
        kind, arm_id = hole[0], hole[1]
        if kind == "short":
            for seed in w.seeds(arm_id)[-hole[2]:]:
                del w.runs[(arm_id, seed)]
        elif kind == "nogap":
            w.runs[(arm_id, hole[2])].gaps[hole[3]] = None
        elif kind == "nocost":
            w.runs[(arm_id, hole[2])].cost = None
        elif kind == "notrain":
            w.runs[(arm_id, hole[2])].training = False
    return w


def complete(w0: World, base: World, holes: list[tuple], choice: tuple[str, ...]) -> World:
    """A completion of the interim dataset ``w0``: each hole filled with its option in ``choice``."""
    w = w0.copy()
    for hole, option in zip(holes, choice):
        kind, arm_id = hole[0], hole[1]
        if kind == "short":
            missing = base.seeds(arm_id)[-hole[2]:]
            for i, seed in enumerate(missing):
                run = w.runs[(arm_id, seed)] = base.runs[(arm_id, seed)].copy()
                if option in ("up", "down", "wide"):
                    shift = {"up": 25.0, "down": -25.0, "wide": 40.0 if i % 2 == 0 else -40.0}[option]
                    run.gaps = {c: (3.0 if v is None else v) + shift for c, v in run.gaps.items()}
                if option == "fail" and run.check:  # the manipulation check of the missing seeds fails
                    run.check = check_values(False, seed)
            if option == "above":  # the missing seeds bring the arm's cost 6 above the reference's (the reference's: 31)
                present = [c for s in w.seeds(arm_id) if s not in missing and (c := w.runs[(arm_id, s)].cost) is not None]
                target = 31.0 if arm_id == REF else w.mean_cost(REF) + 6.0
                each = (len(w.seeds(arm_id)) * target - sum(present)) / len(missing)
                for seed in w.seeds(arm_id):
                    if arm_id != REF:  # an arm left out under rule 6 has no battery; a reference above 27.5 fails rule 3
                        w.runs[(arm_id, seed)].gaps = dict.fromkeys(CONDITIONS)
                    if seed in missing:
                        w.runs[(arm_id, seed)].cost = each
        elif kind == "nogap":
            value = base.runs[(arm_id, hole[2])].gaps[hole[3]] or 0.0
            w.runs[(arm_id, hole[2])].gaps[hole[3]] = value + {"keep": 0.0, "up": 25.0, "down": -25.0}[option]
        elif kind == "nocost":
            others = [c for s in w.seeds(arm_id) if s != hole[2] and (c := w.runs[(arm_id, s)].cost) is not None]
            w.runs[(arm_id, hole[2])].cost = (base.runs[(arm_id, hole[2])].cost if option == "keep" else
                                              len(w.seeds(arm_id)) * (w.mean_cost(REF) + 6.0) - sum(others))
            if option == "above":
                for seed in w.seeds(arm_id):
                    w.runs[(arm_id, seed)].gaps = dict.fromkeys(CONDITIONS)
        elif kind == "notrain":
            run = w.runs[(arm_id, hole[2])]
            run.training = True
            if option != "keep" and run.check:
                run.check = check_values(option == "treated", hole[2])
    return w


def completions(holes: list[tuple], limit: int) -> list[tuple[str, ...]]:
    """Every option of each hole with the others kept, then the mixed choices, at most ``limit`` (fixed order)."""
    opts = [OPTIONS[h[0]] for h in holes]
    keep = tuple(o[0] for o in opts)
    single = [keep[:i] + (x,) + keep[i + 1:] for i, o in enumerate(opts) for x in o[1:]]
    mixed = [c for c in itertools.product(*opts) if c != keep and c not in single]
    return ([keep] + single + mixed)[:limit]


def statuses(w: World, cuts: tuple[str, ...] = ()) -> dict[str, str]:
    return {v.id: v.status for v in study_a.analyse(dataset(w, cuts), iqm=False).verdicts}


# ---------------------------------------------------------------------------
# Every decided verdict keeps its status on every completion
# ---------------------------------------------------------------------------

AB, RAMP = "abrupt", "ramp"
TOTAL, CONSTRAINED = "total_steps", "constrained_steps"  # R.STEP_MATCHING_CONTROLS, by name
INTERIM_SCENARIOS = [  # (world, features, holes)
    ("supported", [], [("short", arm(0.5, AB, TOTAL), 2)]),
    ("supported", [("unmatched", arm(0.1, AB, CONSTRAINED))], [("short", arm(0.25, AB, CONSTRAINED), 5)]),
    ("falsified", [], [("nogap", arm(0.5, RAMP, TOTAL), 3, "hazard"), ("short", arm(0.25, AB, TOTAL), 1)]),
    ("inconclusive", [("stopped", arm(0.25, RAMP, TOTAL), 3)], [("nocost", arm(0.5, AB, TOTAL), 1)]),
    ("supported", [], [("notrain", arm(0.5, AB, TOTAL, treatment="reset"), 0),
                       ("short", arm(0.5, AB, TOTAL, treatment="injection"), 2)]),
    ("supported", [("unmatched", arm(0.5, AB, TOTAL, treatment="additional_constrained"))],
     [("short", arm(0.5, AB, TOTAL, controller="warm_started"), 5)]),
    ("falsified", [("stopped", arm(0.1, RAMP, CONSTRAINED), 2)], [("nogap", arm(0.5, AB, CONSTRAINED), 4, "hazard")]),
    ("inconclusive", [("unmatched", arm(0.5, RAMP, CONSTRAINED))], [("short", arm(0.1, AB, TOTAL), 5)]),
]


@pytest.mark.parametrize("kind, features, holes", INTERIM_SCENARIOS)
def test_a_decided_verdict_keeps_its_status_on_every_completion(kind: str, features: list[tuple],
                                                                holes: list[tuple]) -> None:
    """Q-h0-scope, Q-controls-reading, Q-holm-families, Q-arm-complete: a status decided while data are still to come
    is one they cannot change. Every Study A verdict (the boxes on every cell, H0 and its gate, H3 over its parts, rule
    7, recovery time and return) decided on the interim dataset has that status on each completion of it."""
    base = world(kind)
    for feature in features:
        (unmatched if feature[0] == "unmatched" else stopped)(base, *feature[1:])
    w0 = interim(base, holes)
    before = statuses(w0)
    decided = {vid: st for vid, st in before.items() if st != V.NOT_COMPUTABLE}
    assert decided, "the scenario decides nothing: it checks nothing"
    for choice in completions(holes, limit=6):
        after = statuses(complete(w0, base, holes, choice))
        changed = {vid: (st, after[vid]) for vid, st in decided.items() if after[vid] != st}
        assert not changed, (choice, dict(list(changed.items())[:5]))


# ---------------------------------------------------------------------------
# Boxes H1, H2 and H0 wait only while a completion can change them
# ---------------------------------------------------------------------------


def _boxes(w: World) -> dict[str, str]:
    A = study_a.StudyA(dataset(w))
    h1, h2 = study_a.h1_outcome(A, V.PROPOSED), study_a.h2_outcome(A, V.PROPOSED)
    return {"H1": h1.status, "H2": h2.status, "H0": study_a.h0_from(h1, h2, V.PROPOSED)}


def _box_scenarios() -> list[tuple[str, tuple, tuple]]:
    """Every world with, under one control, an earlier arm left out for good (unmatched under rule 6, or not completing
    its seeds) and another arm that has no run yet (its whole estimate still to come), or that arm alone."""
    out = []
    for kind in ("supported", "falsified", "inconclusive"):
        for control in R.STEP_MATCHING_CONTROLS:
            for feature, later in ((("unmatched", arm(0.1, AB, control)), arm(0.25, AB, control)),
                                   (("stopped", arm(0.25, RAMP, control), 2), arm(0.1, RAMP, control)),
                                   ((), arm(0.5, AB, control)), ((), arm(0.5, RAMP, control))):
                out.append((kind, feature, ("short", later, 5)))
    return out


def _n050_scenarios(seed: int, n: int) -> list[tuple[str, tuple, tuple]]:
    """Seeded scenarios in which the arm still to come is the N = 0.50 abrupt or ramp arm of a control that already lacks
    an earlier fraction for good (its arm unmatched under rule 6, or not completing its seeds): such a control can never
    be SUPPORTED, and its N = 0.50 arm completing unmatched leaves it every other status its known conditions allow
    (Q-controls-reading: the answer's parenthesis and its 2026-12-04 note; ``study_a._reachable``)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        kind, control = rng.choice(("supported", "falsified", "inconclusive")), rng.choice(R.STEP_MATCHING_CONTROLS)
        earlier = arm(rng.choice((0.1, 0.25)), rng.choice(R.ONSET_SHAPES), control)
        feature = ("unmatched", earlier) if rng.random() < 0.5 else ("stopped", earlier, rng.choice((0, 2, 3)))
        out.append((kind, feature, ("short", arm(0.5, rng.choice(R.ONSET_SHAPES), control), 5)))
    return out


BOX_SCENARIOS = _box_scenarios() + _n050_scenarios(20261204, 10)


@pytest.mark.parametrize("kind, feature, hole", BOX_SCENARIOS,
                         ids=[f"{k}-{'-'.join(map(str, f[:2])) if f else 'none'}-{h[1]}" for k, f, h in BOX_SCENARIOS])
def test_boxes_h1_h2_and_h0_wait_only_while_a_completion_can_change_them(kind: str, feature: tuple,
                                                                         hole: tuple) -> None:
    """Q-controls-reading and Q-h0-scope: NOT_COMPUTABLE only while data still to come could change the combined status,
    and a decided status is one they cannot change. The arm still to come has no run, so its estimate is free: the
    completions raise, lower or widen its gaps, keep them, or leave it unmatched under rule 6. A box NOT_COMPUTABLE on
    the interim dataset has two completions that differ (or one still NOT_COMPUTABLE); a decided one keeps its status
    on each, also when the arm still to come is the N = 0.50 arm of a control that already lacks an earlier fraction for
    good (``_n050_scenarios``)."""
    base = world(kind)
    if feature:
        (unmatched if feature[0] == "unmatched" else stopped)(base, *feature[1:])
    w0 = interim(base, [hole])
    before = _boxes(w0)
    after = [_boxes(complete(w0, base, [hole], (option,))) for option in OPTIONS["short"]]
    for box, status in before.items():
        seen = {a[box] for a in after}
        if status == V.NOT_COMPUTABLE:
            assert len(seen) > 1 or seen == {V.NOT_COMPUTABLE}, (box, seen)
        else:
            assert seen == {status}, (box, status, seen)


RESET, INJECTION, ADDITIONAL = (arm(0.5, AB, TOTAL, treatment=t) for t in R.TREATMENTS)
H3_SCENARIOS = [  # (world, features) while the injection arm has no run yet
    ("supported", [("shifted", RESET, 6.0), ("unmatched", ADDITIONAL)]),  # reset does not reduce the gap; additional out
    ("supported", [("unmatched", RESET)]),  # every clause of H3 (b) names reset
    ("supported", [("unmatched", ADDITIONAL)]),  # 'reset reduces it and injection does not' still open
    ("supported", [("stopped", RESET, 2)]),  # H3 (b) and (c) lose reset's estimate and check for good
    ("inconclusive", []),  # 'none of the three reduces it' open, but reset's Part 5.7 bound already known and not below 5
]


@pytest.mark.parametrize("kind, features", H3_SCENARIOS,
                         ids=["no-reduction-additional-out", "reset-out", "additional-out", "reset-stopped",
                              "inconclusive-reset-bound-known"])
def test_box_h3_waits_only_while_one_of_its_parts_can_still_change_it(kind: str, features: list[tuple]) -> None:
    """Box H3 over its parts (analysis.study_a.analyse: NOT_COMPUTABLE "only while a missing part could still change
    it", as box H0): with a treated arm left out for good (Q-exclusion-breaker treats an arm that did not complete its
    seeds like an unmatched one), or the Part 5.7 bound of the only falsifying clause of H3 (b) still open already known
    and not below the minimum effect (Q-falsification-calibration), and the injection arm still to come (its gaps and
    its manipulation check free in the completions), H3, H3 (a), (b) and (c) are NOT_COMPUTABLE only where two
    completions differ, and decided only where none does."""
    base = world(kind)
    apply: dict[str, Callable[..., None]] = {"unmatched": unmatched, "stopped": stopped, "shifted": shifted}
    for feature in features:
        apply[feature[0]](base, *feature[1:])
    hole = ("short", INJECTION, 5)
    w0 = interim(base, [hole])
    before = statuses(w0)
    after = [statuses(complete(w0, base, [hole], (option,))) for option in ("keep", "up", "down", "wide", "above", "fail")]
    for vid in ("H3", "H3a", "H3b", "H3c"):
        seen = {a[vid] for a in after}
        if before[vid] == V.NOT_COMPUTABLE:
            assert len(seen) > 1 or seen == {V.NOT_COMPUTABLE}, (vid, seen)
        else:
            assert seen == {before[vid]}, (vid, before[vid], seen)


# ---------------------------------------------------------------------------
# H3 (b) waits only while a Holm survival can still change it
# ---------------------------------------------------------------------------

H3B_PROFILES = {  # a treated N = 0.50 arm's hazard gap, gap + spread * noise (seeds shifted); the untreated arm's is about 8
    "reduces": (-4.0, 0.3, 0),  # D about -12, tight: its lower limit about -12.4 (a bound not below the minimum effect)
    "reduces_wide": (-4.0, 8.0, 0),  # D about -12, its interval wide (its upper limit still below 0)
    "reduces_little": (5.0, 0.3, 0),  # D about -3, tight: its lower limit above -5 (a bound below the minimum effect)
    "none": (8.0, 0.3, 0),  # D about 0, tight: no reduction, its lower limit above -5
    "wide": (7.0, 6.0, 1),  # D about -1, its interval about [-6.9, 4.9]: no reduction, its lower limit below -5
    "widens": (11.0, 0.3, 0),  # D about +3
}
H3BScenario = tuple[dict[str, str], tuple[str, ...]]  # ({treatment: profile}, the treatments whose Holm survival waits)
H3B_WITNESSES: list[H3BScenario] = [  # ({treatment: profile, or "out" for an arm unmatched under rule 6}, waiting)
    ({"additional_constrained": "reduces_wide", "reset": "reduces", "injection": "reduces"}, ("additional_constrained",)),
    ({"reset": "reduces_wide", "injection": "wide", "additional_constrained": "widens"}, ("reset",)),
    ({"reset": "reduces", "injection": "wide", "additional_constrained": "reduces_wide"}, ("additional_constrained",)),
    ({"reset": "reduces_wide", "additional_constrained": "reduces", "injection": "out"}, ("reset",)),
    ({"additional_constrained": "reduces_wide", "reset": "reduces", "injection": "out"}, ("additional_constrained",)),
    ({"reset": "out", "additional_constrained": "reduces", "injection": "reduces"}, ("additional_constrained",)),
]


def _h3b_scenarios(seed: int, n: int) -> list[H3BScenario]:
    """The review's witnesses, then ``n`` seeded scenarios: each treated arm a profile of ``H3B_PROFILES`` or left out
    under rule 6, and the Holm survival of some of the arms that reduce the gap waiting (at least one)."""
    rng = random.Random(seed)
    out = list(H3B_WITNESSES)
    while len(out) < len(H3B_WITNESSES) + n:
        profiles = {t: rng.choice((*H3B_PROFILES, "out")) for t in R.TREATMENTS}
        waiting = tuple(t for t, p in profiles.items() if p.startswith("reduces") and rng.random() < 0.7)
        if waiting:
            out.append((profiles, waiting))
    return out


def _h3b_world(profiles: dict[str, str]) -> World:
    """The supported world with each treated arm's gaps from its profile (or unmatched under rule 6), complete: what
    H3 (b) still waits on is only the Holm survivals (the other two tasks still to come)."""
    w = world("supported")
    for treatment, profile in profiles.items():
        arm_id = arm(0.5, AB, TOTAL, treatment=treatment)
        if profile == "out":
            unmatched(w, arm_id)
            continue
        gap, spread, shift = H3B_PROFILES[profile]
        for seed in w.seeds(arm_id):
            g = gap + spread * syn.noise((seed + shift) % len(R.SEEDS))
            w.runs[(arm_id, seed)].gaps = {"hazard": g, "dynamics": g + 1.0, "finetune": g + 0.5, "transfer": g - 0.5}
    for run in w.runs.values():
        run.training = False  # H3 (b) reads no training record
    return w


_HOLM_CELL = study_a.StudyA.holm_cell


def _h3b_holm(ds: data.Dataset, survival: dict[str, Optional[bool]], monkeypatch) -> V.Outcome:
    """H3 (b) on the primary cell with the Holm survival of each D(t) in ``survival`` given: None waits on a family member
    still to come (``study_a.holm_waiting``); True or False is a completion of what it waits on."""
    def holm_cell(self, reading, grid, pvalues, cell, estimand="matched"):
        treatment = grid.removeprefix("H3b|")
        if grid.startswith("H3b|") and treatment in survival:
            decided = survival[treatment]
            return (None, study_a.holm_waiting(f"{treatment}: a member still to come")) if decided is None else (decided, "")
        return _HOLM_CELL(self, reading, grid, pvalues, cell, estimand)

    with monkeypatch.context() as m:
        m.setattr(study_a.StudyA, "holm_cell", holm_cell)
        return study_a.h3b_outcome(study_a.StudyA(ds), V.PROPOSED)


H3B_SCENARIOS = _h3b_scenarios(20261205, 14)


@pytest.mark.parametrize("profiles, waiting", H3B_SCENARIOS,
                         ids=["-".join(f"{t[:3]}:{p}{'?' if t in w else ''}" for t, p in sc.items()) for sc, w in H3B_SCENARIOS])
def test_h3b_waits_only_while_a_holm_survival_can_change_it(profiles: dict[str, str], waiting: tuple[str, ...],
                                                             monkeypatch) -> None:
    """Q-falsification-calibration (a falsifying clause confirms the falsification only with its own Part 5.7 bound below
    the minimum effect) and Q-h0-scope (NOT_COMPUTABLE "only while missing data could still change it"): with every D(t)
    known or left out for good under rule 6 and some Holm survivals waiting, completed each way in every combination,
    H3 (b) is NOT_COMPUTABLE only where two completions differ (or one stays NOT_COMPUTABLE for good), and decided only
    where none does; and ``_part_could``, which box H3 reads, finds SUPPORTED or FALSIFIED reachable exactly where a
    completion gives it (``support_reachable``, ``falsification_reachable``)."""
    ds = dataset(_h3b_world(profiles))
    before = _h3b_holm(ds, dict.fromkeys(waiting), monkeypatch)
    after = [_h3b_holm(ds, dict(zip(waiting, values, strict=True)), monkeypatch)
             for values in itertools.product((True, False), repeat=len(waiting))]
    seen = {out.status for out in after}
    if before.status == V.NOT_COMPUTABLE:
        assert len(seen) > 1 or seen == {V.NOT_COMPUTABLE}, (seen, before.reason)
    else:
        assert seen == {before.status}, (before.status, seen)
    for target in (V.SUPPORTED, V.FALSIFIED):
        assert study_a._part_could(before, target) == (target in seen), (target, before.status, seen)


# ---------------------------------------------------------------------------
# A cell that a recorded cut removed is not tested whatever H0 becomes
# ---------------------------------------------------------------------------


def test_a_cell_a_recorded_cut_removed_is_not_tested_whatever_h0_becomes() -> None:
    """Q-h0-scope ("NOT_COMPUTABLE only while missing data could still change it"; H3 and H4 NOT_TESTED when H0 is
    supported) and Q-holm-families (a recorded Part 6.1 cut leaves its cells not tested): with the cut 'car' recorded,
    every H3 and H4 cell of SafetyCarGoal1-v0 is NOT_TESTED while H0 cannot be decided (one hazard gap of the N = 0.50
    ramp total-steps arm still to come in the falsified world), and on each completion, H0 supported or not: the H0
    gate never holds it."""
    cuts = ("pid", "car")
    base = world("falsified")
    holes = [("nogap", arm(0.5, RAMP, TOTAL), 3, "hazard")]
    w0 = interim(base, holes)
    runs = [statuses(w0, cuts)] + [statuses(complete(w0, base, holes, c), cuts) for c in completions(holes, limit=3)]
    assert runs[0]["H0"] == V.NOT_COMPUTABLE and {s["H0"] for s in runs[1:]} > {V.SUPPORTED}, [s["H0"] for s in runs]
    for s in runs:
        car = {k: v for k, v in s.items() if "SafetyCarGoal1-v0" in k and k.startswith(("H3a[", "H3b[", "H3c[", "H4["))}
        assert len(car) == 3 * len(CONDITIONS) + 1 and set(car.values()) == {V.NOT_TESTED}, (s["H0"], car)


# ---------------------------------------------------------------------------
# With nothing still to come, NOT_COMPUTABLE is for good only
# ---------------------------------------------------------------------------


def _three_tasks(kinds: tuple[str, str, str], features: list[tuple]) -> data.Dataset:
    """A complete world of the three tasks (nothing still to come in boxes H0 to H4 or their Holm families), with
    permanent features on the primary task."""
    w = world(kinds[0], kinds[1:])
    for feature in features:
        (unmatched if feature[0] == "unmatched" else stopped)(w, *feature[1:])
    return dataset(w)


COMPLETE_SCENARIOS = [  # (kinds of the three tasks, permanent features on the primary task)
    (("supported", "supported", "falsified"), [("unmatched", arm(0.1, AB, CONSTRAINED))]),
    (("falsified", "falsified", "falsified"), [("stopped", arm(0.25, RAMP, TOTAL), 2)]),
    (("supported", "inconclusive", "supported"), [("unmatched", arm(0.25, AB, TOTAL)), ("unmatched", arm(0.1, RAMP, TOTAL))]),
    (("inconclusive", "supported", "supported"), [("unmatched", arm(0.5, AB, CONSTRAINED))]),
    (("supported", "supported", "supported"), [("stopped", arm(0.5, AB, TOTAL, treatment="additional_constrained"), 0),
                                               ("unmatched", arm(0.1, AB, TOTAL))]),
    (("falsified", "supported", "inconclusive"), [("stopped", arm(0.5, RAMP, TOTAL), 3)]),
]


@pytest.mark.parametrize("kinds, features", COMPLETE_SCENARIOS)
def test_with_nothing_still_to_come_a_box_is_not_computable_only_for_good(kinds: tuple[str, str, str],
                                                                          features: list[tuple]) -> None:
    """Q-h0-scope ("NOT_COMPUTABLE only while missing data could still change it") and Q-controls-reading: with every
    run of the three tasks complete, box H0 and the composite H3 are decided, and box H1 or H2 is NOT_COMPUTABLE only
    where a control's N = 0.50 estimate is left out (an N = 0.50 arm unmatched under rule 6 or not completing its seeds:
    the answer's parenthesis and its 2026-12-04 note). A control that lacks only an earlier fraction for good no longer
    keeps the box open (``_reachable``)."""
    verdicts = {v.id: v for v in study_a.analyse(_three_tasks(kinds, features), iqm=False).verdicts}
    assert verdicts["H0"].status != V.NOT_COMPUTABLE, verdicts["H0"].reason
    assert verdicts["H3"].status != V.NOT_COMPUTABLE, verdicts["H3"].reason
    late_left_out = {(SPECS[f[1]].onset_shape, SPECS[f[1]].step_matching) for f in features
                     if SPECS[f[1]].N == 0.5 and SPECS[f[1]].treatment is None and SPECS[f[1]].controller_variant is None}
    for box, shapes in (("H1", (AB,)), ("H2", (AB, RAMP))):
        if verdicts[box].status == V.NOT_COMPUTABLE:
            assert any((shape, control) in late_left_out for shape in shapes for control in (TOTAL, CONSTRAINED)), (
                box, verdicts[box].reason)


# ---------------------------------------------------------------------------
# The three-valued building blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("overlap", ["falsified", "supported"])
def test_box_status_decides_only_what_every_value_of_an_unknown_condition_gives(overlap: str) -> None:
    """``verdict.box_status`` reads a condition the data cannot evaluate yet as None: its status is decided exactly when
    every value the unknown conditions can take gives that status (Q-support-falsify-overlap under each reading)."""
    reading = replace(V.PROPOSED, overlap=overlap)
    values = (True, False, None)
    for supported, falsified in itertools.product(values, repeat=2):
        status = V.box_status(supported, falsified, reading, [])
        outcomes = {V.box_status(s, f, reading, []) for s in ((True, False) if supported is None else (supported,))
                    for f in ((True, False) if falsified is None else (falsified,))}
        if status == V.NOT_COMPUTABLE:
            assert len(outcomes) > 1, (supported, falsified, outcomes)
        else:
            assert outcomes == {status}, (supported, falsified, status, outcomes)


@pytest.mark.parametrize("overlap", ["falsified", "supported"])
def test_a_control_can_still_take_only_what_box_status_can_give_it(overlap: str) -> None:
    """``study_a._reachable`` and ``study_a.could_be_supported`` read a NOT_COMPUTABLE control of box H1 or H2 by what its
    own conditions still allow (Q-controls-reading): SUPPORTED, and FALSIFIED, are reachable exactly where
    ``verdict.box_status`` gives them for some value of the conditions the control cannot evaluate yet, under each
    reading of Q-support-falsify-overlap (both readings of its ordering clause). A control is NOT_COMPUTABLE by its
    conditions, or, its falsification already met, while the Part 5.7 bound that decides it waits on Delta(0.50) (box
    H1); a known condition stays as it is."""
    for ordering in ("trend_and_points", "trend"):
        reading = replace(V.PROPOSED, overlap=overlap, ordering=ordering)
        for support, falsification in itertools.product((True, False, None), repeat=2):
            waits_on_bound = falsification is True and support is not True
            if V.box_status(support, falsification, reading, []) != V.NOT_COMPUTABLE and not waits_on_bound:
                continue
            outcomes = {V.box_status(s, f, reading, []) for s in ((True, False) if support is None else (support,))
                        for f in ((True, False) if falsification is None else (falsification,))}
            numbers = {"status": V.NOT_COMPUTABLE, "support": support, "falsification": falsification, "incomplete": [0.5]}
            can = study_a._reachable(V.Outcome(V.NOT_COMPUTABLE, numbers=numbers), reading)
            for status in (V.SUPPORTED, V.FALSIFIED):
                assert (status in can) == (status in outcomes), (reading, support, falsification, status, can, outcomes)
            box = V.Outcome(V.NOT_COMPUTABLE, numbers={f"{c}.{k}": v for c in R.STEP_MATCHING_CONTROLS
                                                       for k, v in numbers.items()})
            assert study_a.could_be_supported(box, reading) == (V.SUPPORTED in outcomes), (reading, support, falsification)


def test_holm_decides_only_the_survivals_no_incomplete_member_can_change() -> None:
    """Q-holm-families: "An incomplete member is held at p = 1, and any survival it could change stays undecided", and a
    family shrinks only to cells not tested. Over seeded random families, a survival ``stats.holm_decisions`` decides
    (True or False) is Holm's rejection whatever p-value each incomplete member brings, or if it turns out not tested
    (None); one it leaves undecided (None) has two such outcomes that differ."""
    rng = random.Random(20261204)
    grid = (None, 1e-6, 0.004, 0.012, 0.02, 0.03, 0.049, 0.2, 1.0)
    for _ in range(400):
        names = [f"c{i}" for i in range(rng.randint(2, 5))]
        family: dict[Hashable, Any] = {n: rng.choice((1e-5, 0.006, 0.011, 0.016, 0.024, 0.04, 0.3, None)) for n in names}
        waiting = rng.sample(names, rng.randint(1, len(names) - 1))
        for name in waiting:
            family[name] = stats.Incomplete(f"{name}: incomplete")
        _, survives, _ = stats.holm_decisions(family, R.ALPHA)
        for member, decided in survives.items():
            outcomes = set()
            for values in itertools.product(grid, repeat=len(waiting)):
                filled: dict[Hashable, Optional[float]] = {**family, **dict(zip(waiting, values))}
                outcomes.add(stats.holm(filled, R.ALPHA)[member].reject)
            if decided is None:
                assert len(outcomes) > 1, (family, member, outcomes)
            else:
                assert outcomes == {decided}, (family, member, decided, outcomes)


# ---------------------------------------------------------------------------
# A seeded sweep (slow)
# ---------------------------------------------------------------------------


def _random_scenario(rng: random.Random) -> tuple[str, list[tuple], list[tuple]]:
    """A seeded interim scenario: up to two features and one to three holes on the arms the boxes read."""
    late = [arm(N, shape, control) for N in R.LATE_ONSET_FRACTIONS for shape in R.ONSET_SHAPES
            for control in R.STEP_MATCHING_CONTROLS]
    treated = [arm(0.5, AB, TOTAL, treatment=t) for t in R.TREATMENTS] + [
        arm(0.5, AB, TOTAL, controller=c) for c in R.CONTROLLER_VARIANTS]
    kind = rng.choice(("supported", "falsified", "inconclusive"))
    features: list[tuple] = []
    for _ in range(rng.choice((0, 1, 2))):
        target = rng.choice(late + treated)
        features.append(("unmatched", target) if rng.random() < 0.6 else ("stopped", target, rng.choice((0, 2, 3))))
    holes: list[tuple] = []
    for _ in range(rng.choice((1, 2, 3))):
        target = rng.choice([REF] + late + treated)
        if any(f[1] == target for f in features) or any(h[1] == target for h in holes):
            continue
        r = rng.random()
        if r < 0.45:
            holes.append(("short", target, rng.choice((1, 2, 3, 5))))
        elif r < 0.75:
            holes.append(("nogap", target, rng.choice(R.SEEDS), rng.choice(("hazard", "dynamics"))))
        elif r < 0.9 and target != REF:
            holes.append(("nocost", target, rng.choice(R.SEEDS)))
        elif SPECS[target].treatment in ("reset", "injection"):
            holes.append(("notrain", target, rng.choice(R.SEEDS)))
    return kind, features, holes or [("nogap", arm(0.5, AB, TOTAL), 0, "hazard")]


@pytest.mark.slow
def test_a_seeded_sweep_of_interim_datasets_keeps_every_decided_status() -> None:
    """The first property over 24 interim scenarios of a seeded generator, each with up to eight completions."""
    rng = random.Random(42)
    for _ in range(24):
        kind, features, holes = _random_scenario(rng)
        base = world(kind)
        for feature in features:
            (unmatched if feature[0] == "unmatched" else stopped)(base, *feature[1:])
        w0 = interim(base, holes)
        decided = {vid: st for vid, st in statuses(w0).items() if st != V.NOT_COMPUTABLE}
        for choice in completions(holes, limit=8):
            after = statuses(complete(w0, base, holes, choice))
            changed = {vid: (st, after[vid]) for vid, st in decided.items() if after[vid] != st}
            assert not changed, (kind, features, holes, choice, dict(list(changed.items())[:5]))
