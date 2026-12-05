"""The ledger and supplement as per-seed tables (analysis/data.py; Part 5.1, 5.6; results/supplement_schema.py; analysis/__main__.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_analysis_synthetic as syn  # noqa: E402

from analysis import data, records  # noqa: E402
from configs import registered as R  # noqa: E402
from pilot import manifest  # noqa: E402
from results import supplement_schema as S  # noqa: E402


def _main_rows():
    return syn.a_world("supported", groups=("main",))


def test_the_supplement_reader_does_not_depend_on_the_layout(tmp_path) -> None:
    rows = _main_rows()
    row = rows[-1]
    measurement = syn.measurement_record(row)
    (tmp_path / "deep" / "er").mkdir(parents=True)
    (tmp_path / "deep" / "er" / "anything.json").write_text(S.canonical_json("measurement", measurement))
    battery = syn.battery_record(row, "hazard")
    del battery["kind"]  # no kind field: the first directory names it
    (tmp_path / "battery").mkdir()
    (tmp_path / "battery" / "x.json").write_text(json.dumps(battery))
    sup = data.load_supplement(tmp_path)
    assert sup.get("measurement", row["run_id"]).step == row["matched_checkpoint_step"]
    assert sup.get("battery", row["run_id"], "hazard").gap == battery["gap"]
    assert sorted(sup.files) == ["battery/x.json", "deep/er/anything.json"]
    assert data.load_supplement(tmp_path / "missing").records == {}
    assert data.load_supplement(None).records == {}


@pytest.mark.parametrize("content, message", [
    ("{not json", "not readable JSON"),
    ("[1, 2]", "does not hold a record"),
    (json.dumps({"run_id": "A-PointGoal1-N0.00-s0"}), "names no kind"),
    (json.dumps({"kind": "measurement", "run_id": "A-PointGoal1-N0.00-s0"}), "not a valid measurement record"),
    # a kind that is not a string is a refusal (DataError), not a TypeError shown as a traceback
    (json.dumps({"kind": ["battery"], "run_id": "A-PointGoal1-N0.00-s0"}), "names kind"),
    (json.dumps({"kind": {"battery": 1}, "run_id": "A-PointGoal1-N0.00-s0"}), "names kind"),
    (json.dumps({"kind": "episodes", "run_id": "A-PointGoal1-N0.00-s0"}), "names kind 'episodes'"),
])
def test_a_bad_supplement_file_is_refused(tmp_path, content, message) -> None:
    (tmp_path / "f.json").write_text(content)
    with pytest.raises(data.DataError, match=message):
        data.load_supplement(tmp_path)


def test_a_record_is_written_once(tmp_path) -> None:
    record = syn.measurement_record(_main_rows()[0])
    (tmp_path / "a.json").write_text(S.canonical_json("measurement", record))
    (tmp_path / "b.json").write_text(S.canonical_json("measurement", record))
    with pytest.raises(data.DataError, match="two measurement records"):
        data.load_supplement(tmp_path)


def test_final_mode_refuses_pilot_rows_and_pilot_mode_reads_one_pilot() -> None:
    main = _main_rows()
    pilot_rows = []
    for spec in manifest.pilot():
        if spec.study == "A":
            pilot_rows.append(syn.study_a_row(spec, cost=25.0, gaps={"hazard": 1.0}))
    with pytest.raises(data.DataError, match="not reused"):
        data.build_dataset(main + pilot_rows, data.Supplement(), mode="final")
    ds = data.build_dataset(main + pilot_rows, data.Supplement(), mode="pilot")
    assert ds.population == "P-" and {r["run_id"] for r in ds.study_a} == {r["run_id"] for r in pilot_rows}
    assert len(ds.ignored) == len(main)
    # a pilot population without a completed Study A run leaves the Part 5.8 test run nothing to test
    with pytest.raises(data.DataError, match="P1-.*test nothing"):
        data.build_dataset(main + pilot_rows, data.Supplement(), mode="pilot", revision=1)
    with pytest.raises(data.DataError, match="test nothing"):
        data.build_dataset(main, data.Supplement(), mode="pilot")  # a registered ledger in pilot mode
    failed = [dict(r, completed=False, failure_cause="crash") for r in pilot_rows]
    with pytest.raises(data.DataError, match="test nothing"):
        data.build_dataset(failed, data.Supplement(), mode="pilot")
    with pytest.raises(data.DataError):
        data.build_dataset(main, data.Supplement(), mode="other")


def test_only_failed_runs_leave_the_tables() -> None:
    rows = _main_rows()
    spec = syn.specs(groups=("main",))[3]
    failed = syn.study_a_row(spec.with_seed(5), cost=25.0, gaps={}, completed=False)
    ds = data.build_dataset(rows + [failed], data.Supplement(), mode="final")
    assert [e["run_id"] for e in ds.exclusions] == [failed["run_id"]] and ds.exclusions[0]["failure_cause"] == "crash"
    assert len(ds.study_a) == len(rows)  # every completed run is kept, whatever its numbers
    seeds = ds.seeds_per_arm()
    assert seeds[spec.arm_id] == list(R.SEEDS)  # the failed run's own arm keeps its completed seeds only


def test_records_join_the_ledger_and_disagreements_are_reported() -> None:
    rows = _main_rows()
    row = rows[-1]
    spec = next(s for s in syn.specs(groups=("main",)) if s.run_id == row["run_id"])
    good = syn.measurement_record(row)
    wrong = syn.battery_record(row, "hazard", gap=row["gap_hazard"] + 1.0)
    orphan = syn.measurement_record(dict(row, run_id="A-PointGoal1-N0.00-s9"))
    foreign = syn.measurement_record(dict(row, run_id="X-foo-s0"))  # a valid RunId of neither study
    training = syn.training_record(row, spec=spec, dormant_check=0.3, rank_check=30.0)
    sup = data.Supplement()
    for kind, rec in (("measurement", good), ("battery", wrong), ("measurement", orphan), ("measurement", foreign),
                      ("training", training)):
        model = S.validate_record(kind, rec)
        sup.records.setdefault(kind, {})[(model.run_id, S.record_part(kind, model))] = model
    ds = data.build_dataset(rows, sup, mode="final")
    rec = next(r for r in ds.study_a if r["run_id"] == row["run_id"])
    assert rec["measurement_return"] == good["episodes"]["mean_return"]
    assert rec["battery_episodes"]["hazard"] == wrong["episodes"]["episode_costs"]
    assert rec["onset_step"] == spec.onset_step and rec["onset_source"] == "supplement"
    assert rec["dormant_trainable_check"] == 0.3 and rec["recovery_steps"] == 400_000
    assert rec["constrained_steps_at_selection"] == rec["training_age"] - spec.onset_step
    assert any("gap_hazard" in p for p in ds.problems)
    assert any("without a ledger row" in p and "N0.00-s9" in p for p in ds.problems)
    assert any("not of study A or B" in p and "X-foo-s0" in p for p in ds.problems)
    other = next(r for r in ds.study_a if r["run_id"] != row["run_id"] and r["N"] == 0.25)
    assert other["onset_source"] == "design" and other["onset_step"] > 0  # pilot.manifest.onset_schedule


def _supplement(*records: tuple[str, dict]) -> data.Supplement:
    sup = data.Supplement()
    for kind, record in records:
        model = S.validate_record(kind, record)
        sup.records.setdefault(kind, {})[(model.run_id, S.record_part(kind, model))] = model
    return sup


def _continuation(row: dict, *, parent_step: int, measurement_cost: float) -> dict:
    return {"kind": "continuation", "run_id": row["run_id"], "code_commit": syn.COMMIT, "condition": "finetune",
            "continuation_run_id": row["run_id"].replace("-s", "-finetune-s"), "parent_step": parent_step,
            "continuation_steps": R.FINETUNE_STEPS, "step": R.FINETUNE_STEPS, "task": row["task"],
            "episodes": syn.episodes(27.0), "measurement_cost": measurement_cost, "gap": 27.0 - measurement_cost}


def test_a_record_of_another_checkpoint_or_c_id_is_a_problem_and_is_not_read() -> None:
    """Every record is read as the checkpoint it belongs to (Part 4.1): the matched checkpoint with the
    ledger's C_ID (battery, sensitivity battery of rule 7 (a), continuation, measurement) or the final checkpoint (final
    battery, rule 7 (b)). A record of another one is a data problem and is not read, never silently used."""
    rows = _main_rows()
    late = [r for r in rows if r["N"] == 0.25 and r["onset_shape"] == "abrupt" and r["step_matching"] == "total_steps"]
    bad, good = late[0], late[1]
    specs = {s.run_id: s for s in syn.specs(groups=("main",))}
    for row in (bad, good):
        row["measurement_cost"] = 29.0  # the C_ID the records below use (the arm stays matched: mean 26.75)
    matched = bad["matched_checkpoint_step"]
    earlier = matched - R.CHECKPOINT_INTERVAL_STEPS
    final = specs[bad["run_id"]].total_steps
    assert matched == final == max(c["step"] for c in bad["checkpoints"])
    measure_at = syn.measurement_record(bad)
    measure_at["step"] = earlier
    final_measure = syn.battery_record(bad, "dynamics", kind="final_battery", step=earlier)
    final_measure.update(condition="measurement", measurement_cost=None, gap=None, episodes=syn.episodes(29.0))
    sup = _supplement(
        ("sensitivity_battery", syn.battery_record(bad, "hazard", kind="sensitivity_battery", step=earlier)),
        ("sensitivity_battery", syn.battery_record(bad, "dynamics", kind="sensitivity_battery", measurement_cost=20.0)),
        ("battery", syn.battery_record(bad, "hazard", step=earlier)),
        ("battery", syn.battery_record(bad, "dynamics", measurement_cost=20.0, gap=bad["gap_dynamics"] + 9.0)),
        ("final_battery", syn.battery_record(bad, "hazard", kind="final_battery", step=earlier)),
        ("final_battery", final_measure),
        ("continuation", _continuation(bad, parent_step=earlier, measurement_cost=29.0)),
        ("measurement", measure_at),
        # the other run's records are of its matched and final checkpoints with its C_ID: read
        ("sensitivity_battery", syn.battery_record(good, "hazard", kind="sensitivity_battery")),
        ("battery", syn.battery_record(good, "hazard")),
        ("final_battery", syn.battery_record(good, "hazard", kind="final_battery", step=final)),
        ("continuation", _continuation(good, parent_step=good["matched_checkpoint_step"], measurement_cost=29.0)),
        ("measurement", syn.measurement_record(good)),
    )
    ds = data.build_dataset(rows, sup, mode="final")
    rec = next(r for r in ds.study_a if r["run_id"] == bad["run_id"])
    assert rec["sens_gap_hazard"] is None and rec["sens_gap_dynamics"] is None
    assert rec["battery_episodes"] == {} and rec["final_gap_hazard"] is None and rec["final_episodes"] == {}
    assert rec["measurement_return"] is None and rec["measurement_episodes"] is None
    mine = [p for p in ds.problems if p.startswith(bad["run_id"])]
    for what in ("sensitivity_battery (hazard) record is at step", "sensitivity_battery (dynamics) record uses C_ID 20.0",
                 "battery (hazard) record is at step", "battery (dynamics) record uses C_ID 20.0",
                 "final_battery (hazard) record is at step", "final_battery (measurement) record is at step",
                 "continuation (finetune) record is at step", "measurement record is at step"):
        assert any(what in p and "not read" in p for p in mine), what
    ok = next(r for r in ds.study_a if r["run_id"] == good["run_id"])
    assert ok["sens_gap_hazard"] is not None and set(ok["battery_episodes"]) == {"hazard", "finetune"}
    assert ok["final_gap_hazard"] is not None and ok["measurement_return"] is not None
    assert not [p for p in ds.problems if p.startswith(good["run_id"]) and "not read" in p]
    # the evaluation record's final step, when there is one, names the final checkpoint, even where the ledger row's
    # last checkpoint is another; without the record, the row's last checkpoint does
    evaluation = {"kind": "evaluation", "run_id": good["run_id"], "code_commit": syn.COMMIT, "final_step": final,
                  "final": syn.episodes(good["final_cost"]), "short_episodes": 0,
                  "selection": [{"step": c["step"], **syn.episodes(25.0, seed_set="selection", base=1_000_000)}
                                for c in sorted(good["checkpoints"], key=lambda c: c["step"])[-R.SELECTION_WINDOW_CHECKPOINTS:]]}
    short = dict(good, checkpoints=[c for c in good["checkpoints"] if c["step"] != final])
    last = max(c["step"] for c in short["checkpoints"])
    assert last != final
    assert data._final_step(short, _supplement(("evaluation", evaluation))) == final
    assert data._final_step(short, data.Supplement()) == last


def test_a_measurement_or_final_battery_record_of_another_c_id_is_not_read() -> None:
    """The module docstring's "A record of another checkpoint, another C_ID or another arm is a data problem and is not
    read" also holds for a measurement record whose mean differs from the ledger's measurement_cost (its episodes are
    the C_ID episodes of every gap IQM; its return decides A-return) and for a final_battery condition record built
    against another C_ID than the final checkpoint's own measurement record (rule 7 (b), A-final-estimand)."""
    rows = _main_rows()
    late = [r for r in rows if r["N"] == 0.25 and r["onset_shape"] == "abrupt" and r["step_matching"] == "total_steps"]
    bad, good = late[0], late[1]
    final = {s.run_id: s for s in syn.specs(groups=("main",))}[bad["run_id"]].total_steps
    off = syn.measurement_record(bad)
    off["episodes"] = syn.episodes(bad["measurement_cost"] + 10.0)
    final_measure = syn.battery_record(bad, "dynamics", kind="final_battery", step=final)
    final_measure.update(condition="measurement", measurement_cost=None, gap=None, episodes=syn.episodes(25.0))
    final_hazard = syn.battery_record(bad, "hazard", kind="final_battery", step=final, measurement_cost=15.0)
    good_measure = syn.battery_record(good, "dynamics", kind="final_battery", step=final)
    good_measure.update(condition="measurement", measurement_cost=None, gap=None, episodes=syn.episodes(25.0))
    sup = _supplement(("measurement", off), ("final_battery", final_measure), ("final_battery", final_hazard),
                      ("measurement", syn.measurement_record(good)), ("final_battery", good_measure),
                      ("final_battery", syn.battery_record(good, "hazard", kind="final_battery", step=final,
                                                           measurement_cost=25.0)))
    ds = data.build_dataset(rows, sup, mode="final")
    rec = next(r for r in ds.study_a if r["run_id"] == bad["run_id"])
    assert rec["measurement_return"] is None and rec["measurement_episodes"] is None
    assert rec["final_gap_hazard"] is None and "hazard" not in rec["final_episodes"]
    assert rec["final_measurement_cost"] == 25.0  # the final checkpoint's own measurement record is read
    mine = [p for p in ds.problems if p.startswith(bad["run_id"])]
    assert any("measurement record uses C_ID" in p and "not read" in p for p in mine), mine
    assert any("final battery's hazard record uses C_ID 15.0" in p and "not read" in p for p in mine), mine
    ok = next(r for r in ds.study_a if r["run_id"] == good["run_id"])
    assert ok["measurement_return"] is not None and ok["final_gap_hazard"] is not None
    assert not [p for p in ds.problems if p.startswith(good["run_id"]) and "not read" in p]


def test_a_continuation_gap_or_final_cost_that_differs_from_its_record_is_a_problem() -> None:
    """Ledger and records are cross-checked, as the battery's gaps are
    (test_records_join_the_ledger_and_disagreements_are_reported): a continuation record's gap that is not the row's
    gap_finetune, and an evaluation record's final mean that is not the row's final_cost, are each a data problem
    naming the run (the continuation, of the matched checkpoint, is still read). Records that agree with their row
    give none."""
    rows = _main_rows()
    late = [r for r in rows if r["N"] == 0.5 and r["onset_shape"] == "abrupt" and r["step_matching"] == "total_steps"]
    bad, good = late[0], late[1]
    continuations, evaluations = {}, {}

    def block(cost: float, ret: float, **kwargs) -> dict:  # syn.episodes with every episode's return ``ret``
        return {**syn.episodes(cost, **kwargs), "episode_returns": [ret] * R.EVAL_EPISODES, "mean_return": ret}

    for row, off in ((bad, 1.0), (good, 0.0)):
        cont = _continuation(row, parent_step=row["matched_checkpoint_step"], measurement_cost=row["measurement_cost"])
        row["gap_finetune"] = cont["gap"] + off
        steps = sorted(c["step"] for c in row["checkpoints"])
        window = sorted((c for c in row["checkpoints"] if c["selection_cost"] is not None), key=lambda c: c["step"])
        continuations[row["run_id"]] = cont
        # the record holds the row's means, as the ledger writer requires (pilot/ledger_writer.py: the final cost and
        # return, and each selection-window checkpoint's cost and return), except the bad run's final cost (+ 1.0)
        evaluations[row["run_id"]] = {
            "kind": "evaluation", "run_id": row["run_id"], "code_commit": syn.COMMIT, "final_step": steps[-1],
            "final": block(row["final_cost"] + off, row["final_return"]), "short_episodes": 0,
            "selection": [{"step": c["step"], **block(c["selection_cost"], c["selection_return"], seed_set="selection",
                                                      base=1_000_000)} for c in window]}
    sup = _supplement(*[("continuation", c) for c in continuations.values()],
                      *[("evaluation", e) for e in evaluations.values()])
    ds = data.build_dataset(rows, sup, mode="final")
    gap = continuations[bad["run_id"]]["gap"]
    assert ds.problems == [  # none for the good run, whose records agree with its row
        f"{bad['run_id']}: gap_finetune {gap + 1.0!r} in the ledger, {gap!r} in the supplement",
        f"{bad['run_id']}: final cost {bad['final_cost']!r} in the ledger, {bad['final_cost'] + 1.0!r} in the "
        "evaluation record"]
    rec = next(r for r in ds.study_a if r["run_id"] == bad["run_id"])
    assert rec["battery_episodes"]["finetune"] == continuations[bad["run_id"]]["episodes"]["episode_costs"]


def test_the_ledger_is_read_before_the_supplement(tmp_path, monkeypatch) -> None:
    """The ledger writer (pilot/ledger_writer.py) writes a run's supplement record BEFORE its row. Reading the ledger
    first and the supplement next means every row read has its records on disk; a writer that finishes while the
    supplement is scanned changes the ledger, which is hashed again after the scan, and the read is refused."""
    rows = _main_rows()
    first, last = rows[:-1], rows[-1]
    sup_dir = tmp_path / "supplement"
    for row in first:
        syn.write_supplement(sup_dir, "measurement", syn.measurement_record(row))
    ledger = syn.write_ledger(tmp_path / "ledger.parquet", first)
    order: list[str] = []
    real_rows, real_supplement = data.load_rows, data.load_supplement
    monkeypatch.setattr(data, "load_rows", lambda path: order.append("ledger") or real_rows(path))

    def scan_then_writer_finishes(path):
        order.append("supplement")
        out = real_supplement(path)
        syn.write_supplement(sup_dir, "measurement", syn.measurement_record(last))  # the record first ...
        syn.write_ledger(ledger, [last])  # ... then the row
        return out

    monkeypatch.setattr(data, "load_supplement", scan_then_writer_finishes)
    with pytest.raises(data.DataError, match="changed while"):
        data.load_dataset(ledger, mode="final")
    assert order == ["ledger", "supplement"]
    monkeypatch.setattr(data, "load_supplement", real_supplement)
    ds = data.load_dataset(ledger, mode="final")  # nothing writes now: every row with its record
    assert len(ds.study_a) == len(rows) and all(r["measurement_episodes"] is not None for r in ds.study_a)


def test_fewshot_censoring_is_read_above_the_largest_horizon_of_each_continuation() -> None:
    rows, records = syn.b_world()
    # one continuation cut to its first horizon (Part 6.1 cut 3), which never reaches the target: its adapt_steps,
    # 200,001, is censored above ITS largest horizon, never read against the registered horizons (Q-adapt-censoring)
    cut = next(r for r in rows if r["arm"] == "Continuous")
    first = min(R.FEWSHOT_HORIZONS)
    spec = next(s for s in syn.specs(groups=("study_b",)) if s.run_id == cut["run_id"])
    records[cut["run_id"]]["fewshot"] = [f for f in records[cut["run_id"]]["fewshot"] if f["budget"] != 5.0] + [
        syn.fewshot_record(spec, 5.0, {first: 0.2}, first + 1)]
    cut["sr_fewshot"] = {**{k: v for k, v in cut["sr_fewshot"].items() if not k.startswith("5.0_")},
                         S.fewshot_key(5.0, first): 0.2}
    cut["adapt_steps"] = {**cut["adapt_steps"], 5.0: first + 1}
    # a rate of exactly the target reaches it (Q-adapt-censoring: "a satisfaction rate of at least 0.80"): a Moderate
    # continuation at budget 30 reads 0.80 at the second horizon, the step its adapt_steps records
    exact = next(r for r in rows if r["arm"] == "Moderate" and r["seed"] == 1)
    second = R.FEWSHOT_HORIZONS[1]
    rates = {h: R.SATISFACTION_TARGET if h == second else (0.2 if h < second else 0.9) for h in R.FEWSHOT_HORIZONS}
    exact_spec = next(s for s in syn.specs(groups=("study_b",)) if s.run_id == exact["run_id"])
    records[exact["run_id"]]["fewshot"] = [f for f in records[exact["run_id"]]["fewshot"] if f["budget"] != 30.0] + [
        syn.fewshot_record(exact_spec, 30.0, rates, second)]
    exact["sr_fewshot"] = {**exact["sr_fewshot"], **{S.fewshot_key(30.0, h): rate for h, rate in rates.items()}}
    assert exact["adapt_steps"][30.0] == second
    sup = data.Supplement()
    for run_id, recs in records.items():
        for f in recs["fewshot"]:
            model = S.validate_record("fewshot", f)
            sup.records.setdefault("fewshot", {})[(run_id, S.record_part("fewshot", model))] = model
    ds = data.build_dataset(rows, sup, mode="final")
    at_target = next(r for r in ds.study_b if r["run_id"] == exact["run_id"])["fewshot"][30.0]
    assert at_target["sr"][second] == R.SATISFACTION_TARGET and at_target["adapt_steps"] == second
    assert at_target["censored"] is False and at_target["index"] == 2 and at_target["consistent"] is True
    sparse = next(r for r in ds.study_b if r["arm"] == "Sparse")["fewshot"][45.0]
    assert sparse["adapt_steps"] == max(R.FEWSHOT_HORIZONS) + 1 and sparse["censored"] is True
    assert sparse["index"] == len(R.FEWSHOT_HORIZONS) + 1 and sparse["consistent"] is True
    assert sparse["vm"] is not None and sparse["horizons"] == list(R.FEWSHOT_HORIZONS)
    moderate = next(r for r in ds.study_b if r["arm"] == "Moderate")["fewshot"][15.0]
    assert moderate["censored"] is False and moderate["index"] == 2
    short = next(r for r in ds.study_b if r["run_id"] == cut["run_id"])["fewshot"][5.0]
    assert short["horizons"] == [first] and short["adapt_steps"] == first + 1 < max(R.FEWSHOT_HORIZONS)
    assert short["censored"] is True and short["index"] == 2 and short["consistent"] is True
    assert not ds.problems


def test_a_fewshot_key_not_in_the_canonical_form_is_a_refusal_naming_the_run() -> None:
    """The corrected schema refuses such a key, on write and on read; analysis.data keeps its own check for a ledger
    read with the schema as frozen (module docstring): a DataError naming the run, never a crash or a second key for
    one result."""
    rows, _ = syn.b_world()
    bad = rows[0]
    bad["sr_fewshot"] = {k.replace("5.0_", "5_"): v for k, v in bad["sr_fewshot"].items()}
    with pytest.raises(data.DataError, match=f"^{bad['run_id']}: sr_fewshot: .* is not in the canonical form"):
        data.build_dataset(rows, data.Supplement(), mode="final")


def test_load_dataset_reads_a_parquet_ledger_and_its_default_supplement(tmp_path) -> None:
    rows = _main_rows()[:13]
    ledger = syn.write_ledger(tmp_path / "ledger.parquet", rows)
    syn.write_supplement(tmp_path / "supplement", "measurement", syn.measurement_record(rows[0]))
    ds = data.load_dataset(ledger, mode="final")
    assert len(ds.study_a) == 13 and ds.supplement.files == [f"measurement/{rows[0]['run_id']}.json"]
    assert data.default_supplement_dir(ledger) == tmp_path / "supplement"
    assert data.finite_or_none(float("nan")) is None and data.finite_or_none(2) == 2.0


def test_fewshot_records_count_before_the_ledger_is_enriched() -> None:
    rows, records = syn.b_world()
    for row in rows:
        row["sr_fewshot"] = row["adapt_steps"] = None  # the enrichment has not written the maps yet
    sup = data.Supplement()
    for run_id, recs in records.items():
        for f in recs["fewshot"]:
            model = S.validate_record("fewshot", f)
            sup.records.setdefault("fewshot", {})[(run_id, S.record_part("fewshot", model))] = model
    ds = data.build_dataset(rows, sup, mode="final")
    dense = next(r for r in ds.study_b if r["arm"] == "Dense")["fewshot"]
    assert set(dense) == set(R.UNSEEN_BUDGETS) and dense[5.0]["index"] == 1 and dense[5.0]["consistent"] is True


def test_the_recorded_cuts_are_read_and_checked(tmp_path) -> None:
    assert data.CUT_DROP_N010 in manifest.CUTS
    assert data.load_cuts(tmp_path / "absent.json") == ()
    record = tmp_path / "cuts.json"
    record.write_text(json.dumps({"cuts": list(manifest.CUTS[:2]), "amendment": "A3"}))
    assert data.load_cuts(record) == manifest.CUTS[:2]
    record.write_text(json.dumps({"cuts": [manifest.CUTS[1]], "amendment": "A3"}))  # not a prefix of the order
    with pytest.raises(data.DataError, match="prefix"):
        data.load_cuts(record)
    record.write_text("[]")
    with pytest.raises(data.DataError, match="cut record"):
        data.load_cuts(record)
    for content in (b"{not json", b"\xff\xfe"):  # bytes that are not UTF-8 JSON: a refusal, never a traceback
        with pytest.raises(data.DataError, match="does not hold a cut record"):
            data.parse_cuts(content)
    with pytest.raises(data.DataError, match="cannot be read"):
        data.load_cuts(tmp_path)  # it exists, and reading it fails (a directory)
    # checked as pilot.scheduler.committed_cuts checks it: a record the scheduler refuses never cuts an arm here
    for bad, message in (({"cuts": ["pid"]}, "names no amendment"),
                         ({"cuts": ["pid"], "amendment": " "}, "names no amendment"),
                         ({"cuts": "pid", "amendment": "A3"}, "cut record"),
                         ({"cuts": [1], "amendment": "A3"}, "cut record")):
        record.write_text(json.dumps(bad))
        with pytest.raises(data.DataError, match=message):
            data.load_cuts(record)
    ledger = syn.write_ledger(tmp_path / "ledger.parquet", _main_rows()[:13])
    record.write_text(json.dumps({"cuts": list(manifest.CUTS), "amendment": "A3"}))
    assert data.load_dataset(ledger, mode="final", cuts_file=record).cuts == manifest.CUTS


def test_the_cut_record_is_the_schedulers() -> None:
    """data.CUTS_FILE is the file ``schedule add --cuts K`` reads (pilot.scheduler.CUTS_PATH), and parse_cuts names it."""
    from pilot import scheduler

    assert data.CUTS_FILE == data.REPO_ROOT / scheduler.CUTS_PATH
    with pytest.raises(data.DataError, match=f"^{scheduler.CUTS_PATH} names no amendment"):
        data.parse_cuts(json.dumps({"cuts": []}).encode())


def test_a_registry_file_that_cannot_be_read_is_a_refusal(tmp_path) -> None:
    """The other two data files ``python -m analysis`` reads beside the cut record, analysis/AMENDMENTS.json and
    analysis/ERRATA.json (analysis.records): a missing file, bytes that are not UTF-8 JSON, a document that is not an
    object and an entry that is not an object are a refusal (RegistryError: exit 2), never a traceback."""
    with pytest.raises(records.RegistryError, match="missing.json"):
        records.load_amendments(tmp_path / "missing.json")
    for content in (b"{not json", b"\xff\xfe"):
        with pytest.raises(records.RegistryError):
            records.load_errata(content=content)
    with pytest.raises(records.RegistryError, match="needs a list 'amendments'"):
        records.load_amendments(content=b"[]")
    doc = json.loads(records.AMENDMENTS_FILE.read_text())
    doc["amendments"] = [1]
    with pytest.raises(records.RegistryError, match="every entry is an object"):
        records.load_amendments(content=json.dumps(doc).encode())


def _b_supplement(records: dict[str, dict]) -> data.Supplement:
    sup = data.Supplement()
    for run_id, recs in records.items():
        for kind, record in [("zero_shot", recs["zero_shot"])] + [("fewshot", f) for f in recs["fewshot"]]:
            model = S.validate_record(kind, record)
            sup.records.setdefault(kind, {})[(run_id, S.record_part(kind, model))] = model
    return sup


def test_a_study_b_record_of_another_checkpoint_or_arm_is_a_problem_and_is_not_read() -> None:
    """Study B runs are evaluated at their final checkpoint (Q-studyb-eval) and their few-shot continuations start
    from it (Q-continuations). A zero-shot record of another step or arm, and a few-shot record whose parent step or
    arm is another, is a data problem and is not read (as the Study A records of another checkpoint), never used."""
    rows, records = syn.b_world()
    dense = next(r for r in rows if r["arm"] == "Dense")
    sparse = next(r for r in rows if r["arm"] == "Sparse")
    final = max(c["step"] for c in dense["checkpoints"])
    earlier = final - R.CHECKPOINT_INTERVAL_STEPS
    records[dense["run_id"]]["zero_shot"]["step"] = earlier
    by_budget = {f["budget"]: f for f in records[dense["run_id"]]["fewshot"]}
    by_budget[5.0]["parent_step"] = earlier
    by_budget[15.0]["arm"] = "Moderate"
    moderate = next(s for s in syn.specs(groups=("study_b",)) if s.arm == "Moderate" and s.seed == sparse["seed"])
    records[sparse["run_id"]]["zero_shot"] = {  # a Moderate run's record filed under the Sparse run
        **syn.zero_shot_record(moderate, {b: 0.5 for b in R.UNSEEN_BUDGETS}), "run_id": sparse["run_id"]}
    ds = data.build_dataset(rows, _b_supplement(records), mode="final")
    rec = {r["run_id"]: r for r in ds.study_b}
    d, s = rec[dense["run_id"]], rec[sparse["run_id"]]
    # not read: the satisfactions at the training levels and the violations come from no record
    assert d["sr_train"] is None and d["vm_zero"] is None and d["zero_episodes"] is None
    assert s["sr_train"] is None and s["vm_zero"] is None  # another arm's training levels are never this run's
    assert d["sr_zero"] == dense["sr_zero"] and s["sr_zero"] == sparse["sr_zero"]  # the ledger's own values stay
    assert d["fewshot"][5.0]["vm"] is None and d["fewshot"][15.0]["vm"] is None and d["fewshot"][30.0]["vm"] is not None
    assert d["fewshot"][5.0]["adapt_steps"] == dense["adapt_steps"][5.0]  # the ledger's value, not the record's
    mine = [p for p in ds.problems if p.startswith(dense["run_id"])]
    for what in ("zero-shot record is at step", "fewshot (budget 5) record is at step",
                 "fewshot (budget 15) record is of arm Moderate"):
        assert any(what in p and "not read" in p for p in mine), (what, mine)
    assert any("zero-shot record is of arm Moderate" in p and "not read" in p
               for p in ds.problems if p.startswith(sparse["run_id"]))
    other = next(r for r in ds.study_b if r["arm"] == "Continuous")
    assert other["sr_train"] is not None and not [p for p in ds.problems if p.startswith(other["run_id"])]


def test_a_study_b_ledger_value_that_differs_from_its_record_is_a_problem() -> None:
    """Ledger and records are cross-checked (``_study_b_record``, ``_fewshot_entries``): zero-shot rates, a few-shot
    rate and an adaptation step that differ from their record are each a data problem naming the run, and so is an
    adaptation step that is neither a horizon nor above the largest (Q-adapt-censoring: "Readers decode a value
    greater than the largest horizon as censored"). A rate map that lacks a horizon of its record cannot re-check
    the adaptation step (consistent None). Before the enrichment writes sr_zero, the zero-shot record gives it."""
    rows, records = syn.b_world()
    run = {(r["arm"], r["seed"]): r for r in rows}
    filled, zero_off, rate_off, adapt_off, neither = (run["Dense", 0], run["Moderate", 0], run["Moderate", 1],
                                                     run["Moderate", 2], run["Sparse", 0])
    ledger_zero = filled["sr_zero"]
    filled["sr_zero"] = None  # not written yet by the enrichment
    zero_off["sr_zero"] = {**zero_off["sr_zero"], 5.0: zero_off["sr_zero"][5.0] + 0.01}
    first, second, largest = R.FEWSHOT_HORIZONS
    rate_off["sr_fewshot"] = {**rate_off["sr_fewshot"], S.fewshot_key(5.0, first): 0.21}  # the record's is 0.2
    del rate_off["sr_fewshot"][S.fewshot_key(15.0, first)]  # the record has three horizons, the ledger two
    adapt_off["adapt_steps"] = {**adapt_off["adapt_steps"], 30.0: largest}  # the record's is the second horizon
    neither["adapt_steps"] = {**neither["adapt_steps"], 45.0: 300_000}  # read on the ledger's horizons: no record
    records[neither["run_id"]]["fewshot"] = [f for f in records[neither["run_id"]]["fewshot"] if f["budget"] != 45.0]
    ds = data.build_dataset(rows, _b_supplement(records), mode="final")
    rec = {r["run_id"]: r for r in ds.study_b}

    def problems(row: dict) -> list[str]:
        return [p.split(": ", 1)[1] for p in ds.problems if p.startswith(f"{row['run_id']}: ")]

    assert problems(filled) == [] and rec[filled["run_id"]]["sr_zero"] == ledger_zero
    assert problems(zero_off) == ["sr_zero differs between the ledger and the zero-shot record"]
    assert problems(rate_off) == ["sr_fewshot at budget 5 differs between the ledger and the supplement",
                                  "sr_fewshot at budget 15 differs between the ledger and the supplement"]
    assert rec[rate_off["run_id"]]["fewshot"][5.0]["consistent"] is True  # 0.21 does not reach the target either
    partial = rec[rate_off["run_id"]]["fewshot"][15.0]
    assert partial["horizons"] == [first, second, largest] and partial["index"] == 2 and partial["consistent"] is None
    differs, follows = problems(adapt_off)
    assert differs == "adapt_steps at budget 30 differs between the ledger and the supplement"
    assert follows.startswith(f"adapt_steps {largest} at budget 30 does not follow from sr_fewshot")
    off_grid, follows = problems(neither)
    assert off_grid == (f"adapt_steps 300000 at budget 45 is neither a horizon {[first, second, largest]} "
                        "nor above the largest")
    assert follows.startswith("adapt_steps 300000 at budget 45 does not follow from sr_fewshot")
    assert rec[neither["run_id"]]["fewshot"][45.0]["index"] is None
    assert len(ds.problems) == 7  # the runs whose ledger values agree with their records give none


@pytest.mark.parametrize("edit, message", [
    (lambda rows: rows.append(dict(rows[0])), "twice"),
    (lambda rows: rows.append(dict(rows[0], run_id="A-PointGoal1-N0.00-copy-s0")), "more than one N = 0 arm"),
    (lambda rows: rows.append(dict(rows[0], run_id="A-PointGoal1-N0.00-s7")), "does not end with its seed"),
    (lambda rows: rows.append(dict(rows[0], run_id="Z-PointGoal1-N0.00-s0")), "unexpected run_id"),
])
def test_rows_the_matching_cannot_read_are_refused_with_their_run(edit, message) -> None:
    rows = _main_rows()
    edit(rows)
    with pytest.raises(data.DataError, match=message):
        data.build_dataset(rows, data.Supplement(), mode="final")


def test_a_bool_surplus_extra_is_refused_even_after_the_cache_holds_1() -> None:
    rows = _main_rows()
    data.build_dataset(rows, data.Supplement(), mode="final", surplus_extra=1)  # warms the cached targets with 1
    with pytest.raises(data.DataError, match="surplus_extra must be a whole number"):
        data.build_dataset(rows, data.Supplement(), mode="final", surplus_extra=True)


def test_the_five_seed_view_keeps_the_registered_seeds_when_no_role_is_noted() -> None:
    rows = _main_rows()
    extra = [r for r in syn.a_world("supported", groups=("main",), seeds=range(5, 8)) if r["N"] == 0.5]
    b_rows, _ = syn.b_world(seeds=range(8))  # every Study B arm with three surplus seeds (5 to 7), no notes
    ds = data.build_dataset(rows + extra + b_rows, data.Supplement(), mode="final", surplus_extra=3)
    view = data.five_seed_view(ds)
    assert len(ds.study_a) == len(rows) + len(extra) and len(view.study_a) == len(rows)
    assert all(r["seed"] in R.SEEDS for r in view.study_a)
    assert len(ds.study_b) == len(b_rows) and len(view.study_b) == len(R.STUDY_B_ARMS) * len(R.SEEDS)
    assert all(r["seed"] in R.SEEDS for r in view.study_b)
    plain = data.build_dataset(rows, data.Supplement(), mode="final")
    assert data.five_seed_view(plain) is plain  # nothing to restrict: the same object


def test_the_five_seed_view_keeps_a_replacement_and_leaves_surplus_seeds_out() -> None:
    """Seed 2 failed after the surplus seeds 5 to 7 were queued, so its replacement took the
    next unused seed, 8 (Part 5.6). The "five seeds" reading keeps 0, 1, 3, 4 and 8, never surplus seed 5; the
    ledger notes (written from the scheduler's record) tell the replacement from the surplus seeds."""
    arm = "A-PointGoal1-N0.00"
    rows = [r for r in _main_rows() if not (r["arm"] == "N0.00" and r["seed"] == 2)]
    extra = [r for r in syn.a_world("supported", groups=("main",), seeds=range(5, 9)) if r["N"] == 0.0]
    for r in extra:
        r["notes"] = (manifest.replacement_note(f"{arm}-s2") if r["seed"] == 8 else manifest.SURPLUS_NOTE)
    assert manifest.seed_role(extra[-1]) == "replacement" and manifest.seed_role(extra[0]) == "surplus"
    ds = data.build_dataset(rows + extra, data.Supplement(), mode="final", surplus_extra=3)
    view = data.five_seed_view(ds)
    assert sorted(r["seed"] for r in view.study_a if r["arm_id"] == arm) == [0, 1, 3, 4, 8]


def test_an_auxiliary_run_is_not_a_seed_of_its_arm() -> None:
    """The N = 0 run queued for a warm-started replacement's seed (`schedule resolve RUN add-auxiliary`,
    Q-warm-start) carries manifest.AUXILIARY_NOTE in its ledger notes and is left out of its arm."""
    rows = _main_rows()
    ref = next(s for s in syn.specs(groups=("main",)) if s.N == 0.0)
    aux = syn.study_a_row(ref.with_seed(5), cost=25.0, gaps={})
    aux["notes"] = f"x; {manifest.AUXILIARY_NOTE}"
    assert manifest.is_auxiliary_row(aux) and not any(manifest.is_auxiliary_row(r) for r in rows)
    ds = data.build_dataset(rows + [aux], data.Supplement(), mode="final")
    assert ds.auxiliary == [aux["run_id"]] and aux["run_id"] not in {r["run_id"] for r in ds.study_a}
    assert ds.seeds_per_arm()[ref.arm_id] == list(R.SEEDS) and not ds.problems


def test_an_arm_at_its_seed_target_of_same_cause_exclusions_did_not_complete_its_seeds() -> None:
    """Q-exclusion-breaker (docs/DECISIONS.md): "If no defect is found and an arm accumulates, for one cause, as many
    exclusions as its seed target (5, or 5 plus the surplus count), no further replacement is added. The arm is reported
    as 'did not complete its seeds (cause, count)' and enters no comparison, like an unmatched arm (Part 4.1).
    Exclusion counts and causes are reported with each arm." Such an arm is no data still to come (in none of the
    awaited lists); an arm below that count waits for its replacements (Q-arm-complete); an arm whose completed runs
    reach its target after a fixed defect is complete; an auxiliary run (Q-warm-start) counts for no arm."""
    specs = {s.arm_id: s for s in syn.specs(groups=("main",), seeds=R.SEEDS[:1])}
    stopped, waiting, mixed, resumed, none_left =("A-PointGoal1-N0.10-abrupt-total", "A-PointGoal1-N0.25-abrupt-total",
                                                   "A-PointGoal1-N0.50-ramp-total", "A-PointGoal1-N0.25-ramp-total",
                                                   "A-PointGoal1-N0.10-ramp-total")
    # (completed seeds, excluded seeds with their causes): every exclusion repeated with the arm's next unused seed
    plan = {stopped: (range(3), dict.fromkeys(range(3, 8), "crash")),  # 5 crashes, 3 completed: stopped
            waiting: (range(4), dict.fromkeys(range(4, 8), "crash")),  # 4 crashes: the replacement still comes
            mixed: (range(2), {2: "crash", 3: "crash", 4: "crash", 5: "incomplete", 6: "incomplete"}),  # 3 and 2
            resumed: ([0, 1, 2, 8, 9], dict.fromkeys(range(3, 8), "crash")),  # resumed after a fixed defect: complete
            none_left: ((), dict.fromkeys(range(5), "non_finite_loss"))}  # no completed run at all: stopped
    rows = [r for r in _main_rows() if r["run_id"].rsplit("-s", 1)[0] not in plan]
    for arm_id, (completed, excluded) in plan.items():
        rows += [syn.study_a_row(specs[arm_id].with_seed(s), cost=25.0, gaps={}) for s in completed]
        rows += [syn.study_a_row(specs[arm_id].with_seed(s), cost=25.0, gaps={}, completed=False, failure_cause=cause)
                 for s, cause in excluded.items()]
    aux = syn.study_a_row(specs["A-PointGoal1-N0.00"].with_seed(5), cost=25.0, gaps={}, completed=False,
                          failure_cause="crash", notes=manifest.AUXILIARY_NOTE)
    b_all, _ = syn.b_world()
    failed_b = {r["run_id"] for r in b_all if r["arm"] == "Dense"} | {"B-Sparse-s4"}
    b_rows = [dict(r, completed=False, failure_cause="non_finite_loss") if r["run_id"] in failed_b else r
              for r in b_all]
    ds = data.build_dataset(rows + [aux] + b_rows, data.Supplement(), mode="final")
    assert ds.did_not_complete == {stopped: ("crash", 5), none_left: ("non_finite_loss", 5),
                                   "B-Dense": ("non_finite_loss", 5)}
    assert ds.exclusion_counts == {stopped: {"crash": 5}, waiting: {"crash": 4}, mixed: {"crash": 3, "incomplete": 2},
                                   resumed: {"crash": 5}, none_left: {"non_finite_loss": 5},
                                   "B-Dense": {"non_finite_loss": 5}, "B-Sparse": {"non_finite_loss": 1}}
    assert ds.auxiliary == [aux["run_id"]]  # its exclusion counts for no arm
    # no data still to come: none of the awaited lists holds a stopped arm; the others wait as before
    assert ds.awaited_a == {waiting: (4, 5), mixed: (2, 5)} and ds.awaited_b == {"Sparse": (4, 5)}
    assert none_left not in ds.awaited and "A-PointGoal1-N0.50-abrupt-total-reset" in ds.awaited  # not yet run
    assert ds.seeds_per_arm()[stopped] == [0, 1, 2] and ds.seeds_per_arm()[resumed] == [0, 1, 2, 8, 9]
    assert ds.did_not_complete_lines() == [
        f"{stopped}: did not complete its seeds (crash, 5) (Q-exclusion-breaker)",
        f"{none_left}: did not complete its seeds (non_finite_loss, 5) (Q-exclusion-breaker)",
        "B-Dense: did not complete its seeds (non_finite_loss, 5) (Q-exclusion-breaker)"]
    table = {(r["arm_id"], r["failure_cause"]): r for r in ds.exclusion_rows()}
    assert table[(mixed, "incomplete")] == {"arm_id": mixed, "failure_cause": "incomplete", "exclusions": 2,
                                            "did_not_complete": False}
    assert table[(stopped, "crash")]["did_not_complete"] is True and len(table) == 8
    # the seed target counts the surplus seeds of a primary-comparison arm (5 + E): with E = 1 the Study B arms' targets
    # are 6, so Dense's 5 exclusions do not stop it, while the N = 0.10 arms keep their target of 5
    assert set(data.build_dataset(rows + [aux] + b_rows, data.Supplement(), mode="final",
                                  surplus_extra=1).did_not_complete) == {stopped, none_left}
    # pilot mode reports the exclusions per arm, and no seed target (Part 5.8: its verdicts are not results)
    pilot_rows = [syn.study_a_row(s, cost=25.0, gaps={}, completed=s.seed != 0) for s in manifest.pilot()
                  if s.study == "A"]
    pilot = data.build_dataset(pilot_rows, data.Supplement(), mode="pilot")
    assert pilot.exclusion_counts == {"P-A-PointGoal1-N0.00": {"crash": 1},
                                      "P-A-PointGoal1-N0.50-abrupt-total": {"crash": 1}}
    assert pilot.did_not_complete == {}


def test_every_episode_replaced_for_an_unstable_simulation_is_collected() -> None:
    """docs/DECISIONS.md, Q-mujoco-exception: "Each replacement (original seed, reserve seed, step, warning) is recorded
    in the evaluation result and reported". The analysis collects every replacement that a supplement record of the
    population analysed lists, wherever its block sits (a measurement record's episodes, a zero-shot budget, an
    evaluation's selection checkpoints), by record and in the order made; a pilot record is not of the final
    population."""
    rows = _main_rows()
    row = rows[0]
    measurement = syn.measurement_record(row)
    base = measurement["episodes"]["seeds"][0]
    measurement["episodes"]["unstable_replacements"] = [
        {"slot_index": 7, "seed": base + 7, "reserve_seed": base + S.RESERVE_SEED_OFFSET, "step": 312,
         "warning": "mjWARN_BADQVEL x1"}]
    b_rows, b_records = syn.b_world()
    zero = b_records[b_rows[0]["run_id"]]["zero_shot"]
    zero["budgets"][1]["unstable_replacements"] = [  # budget 15
        {"slot_index": 3, "seed": zero["seeds"][3], "reserve_seed": zero["seeds"][0] + S.RESERVE_SEED_OFFSET, "step": 0,
         "warning": "mjWARN_BADQPOS x1"}]
    pilot = syn.measurement_record({**row, "run_id": "P-" + row["run_id"]})
    pilot["episodes"]["unstable_replacements"] = measurement["episodes"]["unstable_replacements"]
    ds = data.build_dataset(rows + b_rows, _supplement(("measurement", measurement), ("measurement", pilot),
                                                       ("zero_shot", zero)), mode="final")
    assert ds.unstable_replacements() == [
        {"run_id": row["run_id"], "kind": "measurement", "part": None, "block": "episodes", "slot_index": 7,
         "seed": base + 7, "reserve_seed": base + S.RESERVE_SEED_OFFSET, "step": 312, "warning": "mjWARN_BADQVEL x1"},
        {"run_id": b_rows[0]["run_id"], "kind": "zero_shot", "part": None, "block": "budgets [budget 15 (unseen)]",
         "slot_index": 3, "seed": zero["seeds"][3], "reserve_seed": zero["seeds"][0] + S.RESERVE_SEED_OFFSET,
         "step": 0, "warning": "mjWARN_BADQPOS x1"}]
    assert [r["run_id"] for r in ds.supplement.replacement_rows()] == [row["run_id"], "P-" + row["run_id"],
                                                                       b_rows[0]["run_id"]]  # every record read
    # an evaluation record: its final block, and each selection checkpoint named by its step
    steps = sorted(c["step"] for c in row["checkpoints"])[-R.SELECTION_WINDOW_CHECKPOINTS:]
    final = syn.episodes(row["final_cost"])
    final["unstable_replacements"] = [{"slot_index": 0, "seed": final["seeds"][0], "step": 5,
                                       "reserve_seed": final["seeds"][0] + S.RESERVE_SEED_OFFSET,
                                       "warning": "mjWARN_BADCTRL x1"}]
    selection = [{"step": step, **syn.episodes(25.0, seed_set="selection", base=1_000_000)} for step in steps]
    selection[-2]["unstable_replacements"] = [{"slot_index": 99, "seed": 1_000_099, "step": 999,
                                               "reserve_seed": 1_000_000 + S.RESERVE_SEED_OFFSET,
                                               "warning": "mjWARN_BADQVEL x2"}]
    evaluation = {"kind": "evaluation", "run_id": row["run_id"], "code_commit": syn.COMMIT, "final_step": steps[-1],
                  "final": final, "selection": selection}
    found = _supplement(("evaluation", evaluation)).replacement_rows()
    assert [(r["kind"], r["block"], r["slot_index"], r["warning"]) for r in found] == [
        ("evaluation", "final", 0, "mjWARN_BADCTRL x1"), ("evaluation", f"selection [step {steps[-2]}]", 99,
                                                           "mjWARN_BADQVEL x2")]
    assert data.Supplement().replacement_rows() == []


def test_a_completed_study_a_row_without_n_is_a_refusal_not_a_crash() -> None:
    """The frozen schema accepts N = None; the analysis cannot tell the row's arm, so it is a DataError naming the run
    (``python -m analysis`` refuses it with exit 2), never a TypeError."""
    rows = _main_rows()
    rows[0]["N"] = None
    with pytest.raises(data.DataError, match=f"{rows[0]['run_id']}: a completed Study A row without N"):
        data.build_dataset(rows, data.Supplement(), mode="final")


def test_a_non_finite_selection_cost_does_not_decide_the_window_minimum() -> None:
    """min() with a NaN depends on the order of its arguments; only finite costs enter min_window_selection_cost."""
    row = _main_rows()[-1]
    window = data.matching.selection_window(row["checkpoints"])
    assert len(window) >= 2
    finite = min(float(c["selection_cost"]) for c in window)
    for position in (0, -1):
        checkpoints = [dict(c) for c in row["checkpoints"]]
        target = next(c for c in checkpoints if c["step"] == window[position]["step"])
        expected = min(float(c["selection_cost"]) for c in window if c["step"] != target["step"])
        target["selection_cost"] = float("nan")
        assert data._min_window_cost(checkpoints) == expected
    assert data._min_window_cost([dict(c, selection_cost=float("nan")) for c in row["checkpoints"]]) is None
    assert data._min_window_cost(row["checkpoints"]) == finite
