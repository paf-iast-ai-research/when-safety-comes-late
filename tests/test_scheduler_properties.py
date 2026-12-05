"""Properties of the run scheduler (pilot/scheduler.py) over seeded random scenarios, and directed ones.

Each scenario drives one data root with the env fixture of tests/test_scheduler.py (tests/fake_launcher.py "trains"
the runs) whose HEAD is a stand-in git repository: a long-lived scheduler process (one ``Scheduler``, as `schedule
run`, restarted at times: its live runs are adopted), a fresh ``Scheduler`` for every operator command and every
`schedule status` (as the command line builds one per command), and an oracle that checks, after every step, the
state database, the event log, the stand-in repository and the ledgers, with rules of its own (never the scheduler's
rule functions). A scenario draws, from its seed, a sequence of:

* run outcomes, one per attempt of a run (written for exactly that attempt when it is spawned): complete, crash,
  SIGSEGV, non-finite multiplier, SIGKILL, SIGTERM recorded by the launcher, SIGHUP, a non-zero exit without a result,
  a failed evaluation, or a hang released later;
* commits between steps, each of a kind the oracle records: documentation, analysis code, a record, an erratum of
  analysis/ERRATA.json (complete or not), the scheduler's own code (code no run imports, which the running scheduler
  has loaded) and training code or configuration (files a run reads);
* operator commands: `resolve RUN restart`, `replace` with and without `--defect-fixed`, `unblock`, `requeue`,
  `reevaluate`, `retry-ledger`, `add-auxiliary`, `set-policy` and `add-surplus`, chosen from the decisions `schedule
  status` lists or at random; and `schedule add` of more runs, passes of the scheduler and restarts of it.

The designs are small: the pilot's N = 0 arm (seed target 3), a main N = 0 arm with warm-started runs that depend on
it (Q-warm-start), a Study B arm with its few-shot continuations (Part 3.3; Q-continuations) and the pilot's
unconstrained PPO run (a sidecar record), in smoke mode (--allow-pending, a clean tree) or registered mode, each queued
in the runbook's order (HANDOVER.md task 31: an N = 0 arm before the runs that depend on it). Invariants:

1. liveness: every run not in a final status can still progress without the operator, or `schedule status` lists it
   among the decisions; at the end of each scenario every listed decision is carried out (all outcomes succeed then)
   until every run is final, or is left with a decision the scheduler has no action for (an excluded continuation or
   auxiliary run; a restart held by restart_commit_mismatch, which the group's revert of HEAD releases here) or held
   by a launch gate (registered mode: a commit of the group releases it), and the scheduler accepts each action a
   decision names unconditionally;
2. the stop at the seed target (Table 9.1, Q-exclusion-breaker): an arm whose exclusions with one cause reach its
   seed target (3 for a pilot arm, 5 plus the surplus seeds for an arm of Part 5.5's set, 5 otherwise) gets no
   replacement, on any path, without `--defect-fixed` naming an erratum of a complete log committed at HEAD;
3. seeds (Q-seed-collision): a seed is used once in an arm, a replacement takes the arm's smallest unused seed >= 5,
   a surplus seed is >= 5;
4. restarts (Q-interrupted-run): a restarted attempt is queued on the commit its interrupted attempt ran on, keeps it
   while it is pending (a start that never trained included), starts only while HEAD differs from it in files no run
   reads, and is held (restart_commit_mismatch, naming exactly the files a run reads that changed) otherwise;
5. ledger rows: every ledgered run and every excluded run whose exclusion is written has exactly its row, in its
   ledger, with its cause, its attempt note and its replacement or surplus note, and no other run has a row;
6. the circuit breaker on the scheduler's own path (Q-exclusion-breaker): no automatic replacement of a run whose arm
   has MAX_SAME_CAUSE_EXCLUSIONS exclusions with its cause (or that many successive replacements stopped by the
   'exclude' policy), or while another excluded run of the arm waits for the operator, nor of a continuation, an
   auxiliary run or a blocked run; and no automatic replacement or ledger row from a scheduler whose loaded code
   HEAD changed;
7. a refused command (or `schedule add`) changes no run; never duplicate: a live launcher belongs to a training or
   evaluating run, one per run;
8. the cause of every exclusion and the origin of every interruption follow the end the oracle drew (Part 5.6;
   Q-interrupted-run: SIGTERM, SIGHUP and an end no scheduler watched are of machine origin, SIGKILL and a non-zero
   exit of process origin, SIGSEGV a crash);
9. after every pass of the running scheduler, whether a slot is free or not: no pending run whose dependency is
   excluded, blocked or superseded (it is blocked, so its decision is listed), unless that scheduler holds it for a
   refusal of the launcher; and an evaluated run only while its ledger row waits for a restart of the scheduler, its
   last event (the reason `schedule status` shows) naming HEAD now and the loaded files HEAD changed.

Every launcher child is killed when a scenario ends (``World.close``). The fast tests run one seed for each design,
mode and policy and six directed scenarios; `pytest -m slow` runs a wider sweep of longer scenarios. Seeded checks of
the classes round 3 fixed follow: runs that hang hold every slot while decisions are taken, and the warm-started runs
are queued before their N = 0 arm or without it (a decision names `schedule add --design main`, which the drain carries
out); ledger rows wait while HEAD changes the running scheduler's code again and again; restarts whose starts never
train; a state restored from an older backup while a launcher still runs; the search gate as `schedule status` and the
running scheduler judge it after commits of the checker; and the refusals for a blocked few-shot continuation.
"""

from __future__ import annotations

import json
import os
import random
import re
import signal
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
import test_scheduler
from test_scheduler import BASE, FAKE, PILOT_BASE, WARM, clean_git_repo, erratum_entry, spec

import pilot.scheduler as S
from pilot import manifest, provenance
from pilot.errors import PendingQuestionError
from pilot.manifest import RunSpec
from pilot.scheduler import Scheduler, SchedulerConfig, SchedulerError

env = test_scheduler.env  # the env fixture of tests/test_scheduler.py: (make, set_scenarios, paths, tmp_path)

FINAL = ("ledgered", "continued", "superseded")
# The oracle's own file kinds (never restart_neutral_path): the kind of each file a scenario commits
NEUTRAL_KINDS = ("doc", "analysis", "record", "erratum", "sched_code")
KIND_PATHS = {
    "doc": ("NOTES.md", "docs/operator-notes.md"),
    "analysis": ("analysis/fix_a.py", "analysis/__main__.py"),
    "record": ("pilot/cuts.json", "analysis/AMENDMENTS.json", "pilot/allocation.json"),
    "sched_code": ("pilot/scheduler.py",),  # code no run imports, loaded by the running scheduler
    "training": ("envs/onset.py", "code.py", "configs/omnisafe/PPOLag.yaml", "pilot/launch.py"),
}
LOADED_BY_SCHEDULER = {"pilot/scheduler.py"}  # what the running scheduler loaded, as found in the stand-in repository
CAUSES = {"crash": "crash", "segv": "crash", "nonfinite": "non_finite_multiplier"}  # Part 5.6, as the oracle draws
PROFILES = {  # outcome weights of one scenario
    "flaky": {"success": 45, "crash": 12, "segv": 3, "nonfinite": 7, "interrupt": 10, "sigterm": 6, "sighup": 3,
              "exit1": 4, "hang": 6, "evalfail": 6},
    "crashy": {"success": 30, "crash": 40, "segv": 5, "nonfinite": 10, "interrupt": 5, "sigterm": 3, "hang": 4,
               "exit1": 3},
    "killy": {"success": 35, "interrupt": 30, "exit1": 10, "sigterm": 10, "sighup": 5, "crash": 5, "hang": 5},
}
COMMAND = re.compile(r"`schedule resolve (\S+) ([a-z-]+)( --defect-fixed ERRATUM_ID)?`")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def warm_spec(seed: int) -> RunSpec:
    """A warm-started run that depends on the N = 0 run of its seed (Table 2.4; Q-warm-start)."""
    return replace(spec(seed, name=WARM, depends=[f"{BASE}-s{seed}"], group="controller"),
                   controller_variant="warm_started")


def unconstrained(seed: int) -> RunSpec:
    """A short copy of the pilot's unconstrained PPO run (Part 3.6), which ledger schema v1 cannot represent: its record
    is a sidecar (Q-ledger-v2; pilot.ledger_writer), under a stand-in run id."""
    real = next(s for s in manifest.pilot() if s.plugin == "unconstrained_ppo")
    return RunSpec.from_dict({**real.to_dict(), "run_id": f"T-B-unconstrained-s{seed}", "seed": seed,
                              "total_steps": 2_000_000})


def studyb_parent(seed: int) -> RunSpec:
    """A short Moderate Study B run under a stand-in arm id (``requeue`` refuses it: the design holds no such arm)."""
    moderate = next(s for s in manifest.study_b((seed,)) if s.arm == "Moderate")
    return RunSpec.from_dict({**moderate.to_dict(), "run_id": f"T-B-Moderate-s{seed}", "total_steps": 2_000_000})


DESIGNS: dict[str, Callable[[], list[RunSpec]]] = {
    "pilot": lambda: [spec(s, name=PILOT_BASE, pilot=True, group="pilot") for s in (0, 1, 2)],
    "base": lambda: [spec(s) for s in (0, 1, 2)],
    "warm": lambda: [warm_spec(s) for s in (0, 1, 2)],
    "studyb": lambda: [studyb_parent(s) for s in (0, 1)],
    "fewshot": lambda: manifest.study_b_fewshot([studyb_parent(s) for s in (0, 1)]),
    "sidecar": lambda: [unconstrained(s) for s in (0, 1, 2)],
    "hog": lambda: [spec(s, name=f"{BASE}-hog") for s in (0, 1, 2)],  # runs that hang (busy_scenario)
}
FAMILIES = {"pilot": ("pilot",), "warm": ("base", "warm"), "studyb": ("studyb", "fewshot")}


class World:
    """One data root, its stand-in repository, its schedulers and the oracle (module docstring)."""

    def __init__(self, env, monkeypatch, *, mode: str, policy: str, max_concurrent: int,
                 draw: Callable[[Any], str] | None = None) -> None:
        self.make, self.set_scenarios, self.paths, self.tmp = env
        self.mp, self.mode, self.draw = monkeypatch, mode, draw
        self.repo = self.tmp / "repo"
        clean_git_repo(self.repo)
        self.kinds: dict[str, str] = {"code.py": "training"}
        self.errata: list[tuple[str, bool]] = []  # (id, complete) of the committed log
        self.head = git(self.repo, "rev-parse", "HEAD")
        self.head_errata: dict[str, set[str]] = {self.head: set()}  # HEAD -> the ids of a log load_errata accepts
        self.commits = 0
        self._commit({"envs/onset.py": "x = 0\n", "analysis/__main__.py": "# entry\n", "pilot/allocation.json": "{}\n",
                      "NOTES.md": "notes\n"}, {"envs/onset.py": "training", "analysis/__main__.py": "analysis",
                                               "pilot/allocation.json": "record", "NOTES.md": "doc"})
        monkeypatch.setenv("FAKE_HANG_SECONDS", "40")  # a hang never released ends by itself
        real = provenance.imported_code_changed_between
        repo = self.repo.resolve()

        def changed_between(old: str, new: str, cwd: Path = provenance.REPO_ROOT) -> list[str]:
            if Path(cwd).resolve() != repo:
                return real(old, new, cwd)
            out = git(self.repo, "diff", "--name-only", "--no-renames", old, new)
            return sorted(set(out.splitlines()) & LOADED_BY_SCHEDULER)

        monkeypatch.setattr(provenance, "imported_code_changed_between", changed_between)
        self.cfg = {"repo_root": self.repo, "allow_dirty": False, "allow_pending": mode == "smoke",
                    "max_concurrent": max_concurrent}
        self.instances: list[Scheduler] = []
        self.assigned: dict[tuple[str, Any], str] = {}  # (run, attempt) -> outcome; (run, "eval") -> after reevaluate
        self.steps: list[tuple] = []
        self.events: Counter = Counter()
        self._oracle_init()
        self.generation = -1
        self.started: list[tuple[int, int]] = []  # (the last event id before it, generation) of each scheduler
        self.new_scheduler(on_interrupt=policy)

    # -- the stand-in repository ---------------------------------------------------------------------------------
    def _commit(self, files: dict[str, str | None], kinds: dict[str, str]) -> None:
        for rel, text in files.items():
            if text is None:
                git(self.repo, "rm", "-q", "--", rel)
            else:
                (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
                (self.repo / rel).write_text(text, encoding="utf-8")
                git(self.repo, "add", "--", rel)
        git(self.repo, "-c", "user.email=t@example.org", "-c", "user.name=t", "commit", "-qm", "c")
        self.kinds.update(kinds)
        self.head = git(self.repo, "rev-parse", "HEAD")
        ids = [i for i, _ in self.errata]
        valid = all(ok for _, ok in self.errata) and len(set(ids)) == len(ids)
        self.head_errata[self.head] = set(ids) if valid else set()
        self.mp.setenv("FAKE_COMMIT", self.head)  # the launcher records the commit it runs on

    def commit(self, kind: str, complete: bool = True, pick: int = 0) -> None:
        self.steps.append(("commit", kind, complete, pick))
        self.commits += 1
        n = self.commits
        if kind == "erratum":  # analysis/ERRATA.json with every entry so far; an incomplete one spoils the log
            self.errata.append((f"E{len(self.errata) + 1}", complete))
            entries = [erratum_entry(i, self.head) if ok else {"id": i, "commit": self.head} for i, ok in self.errata]
            self._commit({S.ERRATA_PATH: json.dumps({"fields": {f: f for f in S.ERRATUM_FIELDS}, "errata": entries})},
                         {S.ERRATA_PATH: "erratum"})
        else:
            rel = KIND_PATHS[kind][pick % len(KIND_PATHS[kind])]
            text = (json.dumps({"n": n}) + "\n" if kind == "record" else f"a: {n}\n" if rel.endswith(".yaml")
                    else f"x = {n}  # change {n}\n" if rel.endswith(".py") else f"# change {n}\n")
            self._commit({rel: text}, {rel: kind})
        self.check()

    def revert_files(self, commit: str, files: list[str]) -> None:
        """The group's way out of a restart_commit_mismatch here: HEAD gets those files back as at ``commit``."""
        self.steps.append(("revert", commit, files))
        change: dict[str, str | None] = {}
        for rel in files:
            out = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=self.repo, capture_output=True, text=True,
                                 check=False)
            change[rel] = out.stdout if out.returncode == 0 else None
        self._commit(change, {rel: self.kinds.get(rel, "training") for rel in files})
        self.check()

    def non_neutral_between(self, old: str, new: str) -> list[str]:
        """The files of a kind a run reads that differ between two commits (the oracle's kinds)."""
        try:
            out = git(self.repo, "diff", "--name-only", "--no-renames", old, new)
        except subprocess.CalledProcessError:
            return ["<incomparable>"]
        return sorted(p for p in out.splitlines() if self.kinds.get(p, "training") not in NEUTRAL_KINDS)

    def valid_erratum(self, *, commit_if_none: bool) -> str | None:
        ids = sorted(self.head_errata.get(self.head, set()))
        if not ids and commit_if_none:
            self.errata = [(i, True) for i, _ in self.errata]  # the next commit completes every entry
            self.commit("erratum", True)
            ids = sorted(self.head_errata.get(self.head, set()))
        return ids[-1] if ids else None

    # -- schedulers ------------------------------------------------------------------------------------------------
    def _builder(self, sched: Scheduler) -> Callable[[str, Path, Path], list[str]]:
        """The fake launcher's command line, with the outcome of exactly this attempt written as it is spawned (a run
        restarted under the policy is relaunched in the pass that settled its previous attempt)."""

        def build(stage: str, spec_path: Path, run_dir: Path) -> list[str]:
            run_id = Path(run_dir).name
            row = sched.db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            key = (run_id, row["attempt"])
            if key not in self.assigned:
                self.assigned[key] = self.draw(row) if self.draw else "success"
                self.steps.append(("outcome", run_id, row["attempt"], self.assigned[key]))
            outcome = self.assigned[key] if stage == "train" else self.assigned.get(
                (run_id, "eval"), "evalfail" if self.assigned[key] == "evalfail" else "success")
            self.set_scenarios(**{run_id: outcome})
            return [sys.executable, str(FAKE), stage, str(spec_path), str(run_dir)]

        return build

    def new_scheduler(self, on_interrupt: str | None = None) -> None:
        """A new `schedule run` process: the lock, the mode and policy, recover, one pass (the old one is gone: the
        runs it started and that end now leave no exit status)."""
        sched = self.make(**self.cfg, **({"on_interrupt": on_interrupt} if on_interrupt else {}))
        sched.cfg.command_builder = self._builder(sched)
        self.instances.append(sched)
        self.sched, self.sched_code, self.generation = sched, self.head, self.generation + 1
        # the events this process writes have larger ids (a launch is the process's that logged it)
        self.started.append((sched.db.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0],
                             self.generation))
        sched.run(once=True)
        self._settle_children()

    @contextmanager
    def cli(self, *, status: bool = False) -> Iterator[Scheduler]:
        """A fresh Scheduler, as the command line builds one per command; ``status``: `schedule status`, which takes no
        smoke flags (a smoke root's runs are judged by the flags of its last `schedule run`, ``_status_flags``)."""
        inst = self.make(**{**self.cfg, **({"allow_dirty": False, "allow_pending": False} if status else {})})
        try:
            yield inst
        finally:
            inst.db.close()

    def rows(self) -> list[dict]:
        with self.cli() as inst:
            return [dict(r) for r in inst.rows()]

    def snapshot(self) -> list[tuple]:
        cols = ("run_id", "status", "attempt", "replaced_by", "replaces", "failure_cause", "ledger_written", "spec",
                "seed", "arm_id", "launch_commit", "surplus")
        return [tuple(r[c] for c in cols) for r in self.rows()]

    def _hanging(self, run_id: str) -> bool:
        row = self.sched.db.execute("SELECT status, attempt FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return row is not None and row["status"] == "training" and self.assigned.get((run_id, row["attempt"])) == "hang"

    def _settle_children(self) -> None:
        """Wait for every launcher child that ends by itself (all but an unreleased hang): deterministic passes."""
        released = (self.tmp / "release").exists()
        for inst in self.instances:
            for run_id, proc in list(inst._procs.items()):
                if proc.poll() is None and (released or not self._hanging(run_id)):
                    proc.wait(timeout=120)

    def live(self) -> list[str]:
        return [run_id for inst in self.instances for run_id, proc in inst._procs.items() if proc.poll() is None]

    # -- steps -----------------------------------------------------------------------------------------------------
    def pass_(self, n: int = 1) -> None:
        self.steps.append(("pass", n))
        for _ in range(n):
            self.sched.step()
            self._settle_children()
            self.check("scheduler", passed=True)

    def release(self) -> None:
        self.steps.append(("release",))
        (self.tmp / "release").write_text("go", encoding="utf-8")
        self._settle_children()
        (self.tmp / "release").unlink()
        self.check("scheduler")

    def restart_scheduler(self) -> None:
        self.steps.append(("restart scheduler",))
        self.new_scheduler()
        self.check("fresh", passed=True)

    def add(self, label: str) -> None:
        self.steps.append(("add", label))
        before = self.snapshot()
        with self.cli() as inst:
            try:
                inst.add(DESIGNS[label]())
            except SchedulerError as exc:  # a run queued with another spec: refused as a whole
                assert self.snapshot() == before, f"`schedule add {label}` was refused ({exc}) but changed runs"
        self.check()

    def op(self, action: str, run_id: str | None = None, arg: Any = None, *, expect_ok: str = "") -> bool:
        """One operator command on a fresh Scheduler. ``expect_ok``: why the oracle holds that it must be accepted (a
        decision names it unconditionally); a refusal is then a violation. Returns whether it was accepted."""
        self.steps.append(("op", action, run_id, arg))
        before = self.snapshot()
        with self.cli() as inst:
            try:
                if action == "set-policy":
                    inst.set_policy(arg)
                elif action == "add-surplus":
                    inst.add_surplus(arg)
                else:
                    assert run_id is not None
                    inst.resolve(run_id, action, **({"defect_fixed": arg} if action == "replace" else {}))
                accepted = True
            except (SchedulerError, ValueError, KeyError, PendingQuestionError) as exc:
                accepted = False
                after = self.snapshot()
                self.expect(after == before, "atomic", f"{action} {run_id} {arg!r} was refused ({exc}) but changed "
                                                       f"{[(a, b) for a, b in zip(before, after) if a != b][:2]}")
                self.expect(not expect_ok, "refused listed action", f"{action} {run_id} {arg!r}: {expect_ok}; "
                                                                    f"refused: {exc}")
        if accepted and action == "reevaluate":
            self.assigned[(str(run_id), "eval")] = "success"  # the defect of the evaluation is fixed
        self.check()
        return accepted

    # -- the oracle -------------------------------------------------------------------------------------------------
    def expect(self, ok: bool, kind: str, text: str) -> None:
        if not ok:
            tail = "\n  ".join(map(str, self.steps[-40:]))
            pytest.fail(f"{kind}: {text}\nlast steps:\n  {tail}", pytrace=False)

    def _oracle_init(self) -> None:
        self.last_event = 0
        self.o_seeds: dict[str, set[int]] = {}
        self.o_excl: dict[str, list[tuple[str, str]]] = {}  # arm -> [(run, cause)]
        self.o_policy: set[str] = set()  # excluded by the 'exclude' policy
        self.o_aux: set[str] = set()
        self.o_extra = 0  # the data root's surplus seeds per arm
        self.o_replaced_by: dict[str, str] = {}
        self.o_last_decision: dict[str, str] = {}
        self.o_restart_commit: dict[tuple[str, int], str] = {}
        self.o_start_commit: dict[tuple[str, int], str] = {}
        self.o_attempt: dict[str, int] = {}
        self.o_launched: dict[tuple[str, int], int] = {}  # (run, attempt) -> the scheduler process that started it
        self.o_interrupted: set[tuple[str, int]] = set()
        self.o_trained: set[str] = set()  # finished training (a dependency a run may start from)
        self.o_ledger: set[str] = set()

    def target(self, run: RunSpec) -> int:
        """The arm's seed target (Q-exclusion-breaker; Q-arm-complete; Part 3.6: the pilot's three seeds)."""
        if run.pilot:
            return 3
        primary = run.group == "study_b" or (run.group == "main" and run.N in (0.0, 0.5))
        return 5 + (self.o_extra if primary else 0)

    def stale(self) -> list[str]:
        """The files the running scheduler loaded that HEAD changed since (its loaded code is not the commit's)."""
        if self.sched_code == self.head:
            return []
        return sorted(set(git(self.repo, "diff", "--name-only", self.sched_code, self.head).splitlines())
                      & LOADED_BY_SCHEDULER)

    def check(self, source: str = "command", *, passed: bool = False) -> None:
        """The oracle after a step; ``passed``: the step ended with a pass of the running scheduler."""
        stale = self.stale() if source == "scheduler" else []
        with self.cli() as inst:
            self._check_events(inst, stale)
            self._check_rows(inst)
            self._check_liveness(inst)
            self._check_ledgers(inst, stale)
            if passed:
                self._check_after_pass(inst)

    def _check_after_pass(self, inst: Scheduler) -> None:
        """9. what a pass leaves: no pending run whose dependency is excluded, blocked or superseded, every slot busy or
        not (it is blocked, so that `schedule status` lists its decision), unless this scheduler process holds it for a
        refusal of the launcher; and an evaluated run only while its ledger row waits for a restart of the scheduler,
        its last event (the reason `schedule status` shows) naming HEAD now and the loaded files HEAD changed."""
        rows = {r["run_id"]: r for r in inst.rows()}
        since = self.started[-1][0]  # the events of this scheduler process (and of the commands beside it)
        held = {r for (r,) in inst.db.execute(
            "SELECT run_id FROM events WHERE id > ? AND event IN ('launch_refused', 'launch_failed', "
            "'plugin_unavailable')", (since,))}
        last = inst._last_events()
        stale = self.stale()
        for run_id, r in rows.items():
            if r["status"] == "pending" and run_id not in held:
                bad = [d for d in RunSpec.from_json(r["spec"]).depends_on
                       if d in rows and rows[d]["status"] in ("excluded", "blocked", "superseded")]
                self.expect(not bad, "blocked late",
                            f"{run_id} is pending after a pass although its dependency {bad[0] if bad else ''} is "
                            f"{rows[bad[0]]['status'] if bad else ''}")
            elif r["status"] == "evaluated":
                event, detail = last.get(run_id, ("", ""))
                wanted = f"changed by HEAD {self.head}: {', '.join(stale)} (restart the scheduler)"
                self.expect(bool(stale) and event == "ledger_waiting" and detail.endswith(wanted), "stale reason",
                            f"{run_id} evaluated after a pass, its last event {event!r} ({detail!r}); the loaded "
                            f"files HEAD {self.head} changed: {stale}")

    def _chain(self, run_id: str, rows: dict[str, Any]) -> int:
        """Successive replacements stopped by the 'exclude' policy, ending at ``run_id``."""
        count, prev = 1, rows[run_id]["replaces"]
        while prev is not None and rows[prev]["replaces"] is not None and prev in self.o_policy:
            count, prev = count + 1, rows[prev]["replaces"]
        return count

    def _check_events(self, inst: Scheduler, stale: list[str]) -> None:
        events = list(inst.db.execute("SELECT id, run_id, event, detail FROM events WHERE id > ? ORDER BY id",
                                      (self.last_event,)))
        rows = {r["run_id"]: r for r in inst.rows()}
        specs = {run_id: RunSpec.from_json(r["spec"]) for run_id, r in rows.items()}
        replacements: list[dict] = []
        operator: dict[str, str] = {}  # run -> the detail of its operator `replace` in this step
        for ev in events:
            self.last_event = ev["id"]
            run_id, event, detail = ev["run_id"], ev["event"], ev["detail"] or ""
            self.events[event] += 1
            if event == "surplus":
                self.o_extra = int(detail.split()[0])
            if run_id not in rows:
                continue
            run = specs[run_id]
            arm = run.arm_id
            if event.startswith("added"):
                used = self.o_seeds.setdefault(arm, set())
                self.expect(run.seed not in used, "seed twice", f"{run_id}: seed {run.seed} of arm {arm} used again")
                m = re.search(r"replaces=([^;]+)", detail)
                if m:
                    smallest = min(set(range(5, 5 + len(used) + 2)) - used)
                    self.expect(run.seed == smallest, "seed rule", f"{run_id} replaces {m.group(1)} with seed "
                                                                   f"{run.seed}, not the arm's smallest unused seed >= 5 "
                                                                   f"({smallest})")
                    replaced = m.group(1)
                    excl = self.o_excl.get(arm, [])
                    cause = dict(excl).get(replaced)
                    counted = [c for r, c in excl if r not in self.o_policy and r not in self.o_aux]
                    replacements.append({
                        "replaced": replaced, "by": run_id, "cause": cause, "same": sum(c == cause for c in counted),
                        "stopped": max(Counter(counted).values(), default=0) >= self.target(run),
                        "waiting": [r for r, _ in excl if r != replaced and r not in self.o_replaced_by
                                    and specs[r].group not in manifest.CONTINUATION_GROUPS and r not in self.o_aux
                                    and not self.o_last_decision.get(r, "").startswith(
                                        (S.CODE_PROBLEM_DECISION, S.RECORDED_DECISION))],
                        "policy": replaced in self.o_policy, "aux": replaced in self.o_aux,
                        "continuation": specs[replaced].group in manifest.CONTINUATION_GROUPS,
                        "chain": self._chain(replaced, rows) if replaced in self.o_policy else 0})
                else:
                    self.expect("surplus" not in detail or run.seed >= 5, "seed rule", f"surplus {run_id} below 5")
                used.add(run.seed)
            elif event == "excluded":
                cause = detail.split(":", 1)[0]
                self.o_excl.setdefault(arm, []).append((run_id, cause))
                k = self.o_attempt.get(run_id, 0)  # 0: never started on this data root
                outcome = self.assigned.get((run_id, k))
                # an end without a final result is an interruption first (then 'incomplete': the cap or the 'exclude'
                # policy); a failure the launcher recorded, or a crash signal the scheduler saw, is excluded directly
                expected = "incomplete" if (run_id, k) in self.o_interrupted else CAUSES.get(str(outcome))
                self.expect(k == 0 or cause == expected, "cause", f"{run_id} attempt {k} ({outcome}) excluded with "
                                                                  f"cause {cause!r}, not {expected!r}")
            elif event == "interrupted":
                k = self.o_attempt.get(run_id, 0)
                self.o_interrupted.add((run_id, k))
                outcome = self.assigned.get((run_id, k))
                origin = detail[len(S.ORIGIN_PREFIX):].split(":", 1)[0]
                orphan = self.o_launched.get((run_id, k)) != self.generation  # its scheduler process is gone
                expected = ("machine" if orphan or outcome in ("sigterm", "sighup")
                            else "process" if outcome in ("interrupt", "exit1", "hang") else None)
                self.expect(origin == expected, "origin", f"{run_id} attempt {k} ({outcome}, orphan={orphan}) "
                                                          f"interrupted with origin {origin!r}, not {expected!r}")
            elif event == "excluded_by_policy":
                self.o_policy.add(run_id)
            elif event == S.AUXILIARY_EVENT:
                self.o_aux.add(run_id)
            elif event == "replace":
                operator[run_id] = detail
            elif event == "replaced":
                self.o_replaced_by[run_id] = detail
            elif event == "needs_decision":
                self.o_last_decision[run_id] = detail
            elif event == "restart":
                m = re.match(r"attempt (\d+), same seed and commit \((\w+)\)", detail)
                assert m is not None, detail
                k, commit = int(m.group(1)), m.group(2)
                self.o_restart_commit[(run_id, k)] = commit
                ran_on = self.o_start_commit.get((run_id, k - 1))
                self.expect(ran_on in (None, commit), "restart commit", f"{run_id}: attempt {k} is queued on {commit}, "
                                                                        f"its interrupted attempt ran on {ran_on}")
            elif event in ("trained", "continued"):
                self.o_trained.add(run_id)
            elif event == "train_starting":
                m = re.match(r"attempt=(\d+) commit=(\w+)", detail)
                assert m is not None, detail
                k, head = int(m.group(1)), m.group(2)
                early = [dep for dep in run.depends_on if dep not in self.o_trained]
                self.expect(not early, "dependency", f"{run_id} starts before {early} finished training")
                self.o_attempt[run_id] = k
                self.o_launched[(run_id, k)] = max(g for top, g in self.started if top < ev["id"])
                self.o_start_commit[(run_id, k)] = head
                queued = self.o_restart_commit.get((run_id, k))
                changed = self.non_neutral_between(queued, head) if k > 1 and queued not in (None, head) else []
                self.expect(not changed, "restart reads changed files", f"{run_id}: attempt {k} starts at {head} "
                                                                       f"although {changed} changed since {queued}")
            elif event == "restart_commit_mismatch":
                m = re.match(r"the interrupted attempt ran on (\w+); HEAD is (\w+), which changes (.*)$", detail)
                assert m is not None, detail
                files = self.non_neutral_between(m.group(1), m.group(2))[:10]
                self.expect(m.group(3).split(", ") == files, "restart hold", f"{run_id} held for {m.group(3)}; the "
                                                                             f"files a run reads that changed: {files}")
        for ctx in replacements:
            what = f"{ctx['by']} replaces {ctx['replaced']}"
            fixed = re.search(r"defect fixed, erratum (\S+) \(\S+ at (\w+)\)", operator.get(ctx["replaced"], ""))
            self.expect(not ctx["stopped"] or (fixed is not None and fixed.group(1) in self.head_errata.get(
                fixed.group(2), set())), "stop", f"{what} although its arm's same-cause exclusions reached its seed "
                                                 "target, without a committed complete erratum")
            if ctx["replaced"] in operator:
                continue
            self.expect(ctx["cause"] is not None and not ctx["aux"] and not ctx["continuation"], "breaker",
                        f"{what} automatically: not an excluded run of its arm's seeds")
            self.expect(ctx["policy"] or ctx["same"] < S.MAX_SAME_CAUSE_EXCLUSIONS, "breaker",
                        f"{what} automatically after {ctx['same']} exclusions with cause {ctx['cause']!r}")
            self.expect(not ctx["policy"] or ctx["chain"] < S.MAX_SAME_CAUSE_EXCLUSIONS, "breaker",
                        f"{what} automatically after {ctx['chain']} successive replacements stopped by the policy")
            self.expect(not ctx["waiting"], "breaker", f"{what} automatically while {ctx['waiting']} wait")
            self.expect(not stale, "stale code", f"{what} automatically by a scheduler whose loaded {stale} changed")

    def _check_rows(self, inst: Scheduler) -> None:
        status = {r["run_id"]: r["status"] for r in inst.rows()}
        live = Counter(run_id for run_id in self.live())
        for run_id, n in live.items():
            self.expect(status.get(run_id) in S.ACTIVE and n == 1, "duplicate",
                        f"{run_id} is {status.get(run_id)} with {n} live launcher(s)")
        for r in inst.rows():
            run = RunSpec.from_json(r["spec"])
            self.expect((r["run_id"], r["arm_id"], r["seed"]) == (run.run_id, run.arm_id, run.seed), "row",
                        f"{r['run_id']}: its row's arm and seed differ from its spec's")
            # a pending restart keeps the commit its interrupted attempt ran on, whatever start never trained since
            queued = self.o_restart_commit.get((r["run_id"], r["attempt"]))
            if r["status"] == "pending" and r["attempt"] > 1 and queued and re.fullmatch("[0-9a-f]{40}", queued):
                self.expect(r["launch_commit"] == queued, "restart commit", f"{r['run_id']} (attempt {r['attempt']}) "
                                                                            f"is pending on {r['launch_commit']}, "
                                                                            f"queued on {queued}")

    def _check_liveness(self, inst: Scheduler) -> None:
        with self.cli(status=True) as status:
            report = status.status_report()
        listed = {run_id for run_id, _ in report["decisions"]}
        texts = [text for _, text in report["decisions"]]
        reason = {run_id: why for why, runs in report["waiting"].items() for run_id in runs}
        last = inst._last_events()
        head = report["head"]
        for r in inst.rows():
            run_id, status = r["run_id"], r["status"]
            if status in FINAL or status in S.ACTIVE:
                continue
            if status == "excluded":
                self.expect(bool(r["replaced_by"]) or run_id in listed, "unlisted", f"{run_id} excluded, unreplaced")
                self.expect(bool(r["ledger_written"]) or any(f"resolve {run_id} retry-ledger" in t for t in texts),
                            "unlisted", f"{run_id}: its exclusion is not in the ledger and no retry-ledger is listed")
            elif status in ("interrupted", "blocked", "eval_failed", "ledger_failed"):
                self.expect(run_id in listed, "unlisted", f"{run_id} is {status}")
            elif status == "evaluated":
                self.expect(last.get(run_id, ("",))[0] != "ledger_waiting" or run_id in listed, "unlisted",
                            f"{run_id} evaluated, its ledger row waits")
            elif status == "trained":
                self.expect(reason.get(run_id) == "evaluation: ready" or run_id in listed, "unlisted",
                            f"{run_id} trained, waits for {reason.get(run_id)}")
            elif status == "pending":
                why = reason.get(run_id)
                held = why not in ("ready", "dependency_waiting", "dependency_blocked", *S.LAUNCH_GATES)
                self.expect(not held or run_id in listed, "unlisted", f"{run_id} pending, waits for {why}")
                if int(r["attempt"]) > 1 and r["launch_commit"] not in (None, head):
                    changed = self.non_neutral_between(r["launch_commit"], head)
                    self.expect(bool(changed) == (why == "restart_commit_mismatch") or why in (
                        "dependency_waiting", "dependency_blocked", "dependency_missing"), "restart hold",
                        f"{run_id} ({why}): files a run reads changed since {r['launch_commit']}: {changed}")
            else:
                self.expect(False, "unlisted", f"{run_id}: unexpected status {status}")

    def _check_ledgers(self, inst: Scheduler, stale: list[str]) -> None:
        from types import SimpleNamespace

        from pilot.ledger_writer import _representable
        from results.ledger_schema import load_ledger_as_rows

        recorded: list[tuple[Path, Any]] = [(path, row) for path in (self.paths.main, self.paths.pilot)
                                            if path.exists() for row in load_ledger_as_rows(path)]
        for side in sorted(self.paths.sidecar_dir.glob("*.json")):  # a run ledger schema v1 cannot represent
            record = json.loads(side.read_text(encoding="utf-8"))
            recorded.append((self.paths.sidecar_dir, SimpleNamespace(
                run_id=record["run_id"], completed=record["completed"], failure_cause=record.get("failure_cause"),
                notes=record.get("notes"))))
        count = Counter(row.run_id for _, row in recorded)
        self.expect(all(n == 1 for n in count.values()), "ledger", f"recorded twice: {count.most_common(2)}")
        new = set(count) - self.o_ledger
        self.expect(not (new and stale), "stale code", f"rows {sorted(new)} written by a scheduler whose loaded "
                                                       f"{stale} changed")
        self.o_ledger = set(count)
        state = {r["run_id"]: r for r in inst.rows()}
        for path, row in recorded:
            r = state.get(row.run_id)
            if r is None:
                self.expect(False, "ledger", f"{row.run_id} is in {path.name} but not queued")
                continue
            run = RunSpec.from_json(r["spec"])
            ok = (r["status"] == "ledgered" and row.completed) or (
                r["status"] == "excluded" and r["ledger_written"] and not row.completed
                and row.failure_cause == r["failure_cause"])
            where = (self.paths.sidecar_dir if not _representable(run) else self.paths.pilot if run.pilot
                     else self.paths.main)
            self.expect(ok and path == where, "ledger",
                        f"{row.run_id} is {r['status']} ({r['failure_cause']}); its row in {path.name}: completed="
                        f"{row.completed}, cause {row.failure_cause}")
            notes = (row.notes or "").split("; ")
            attempts = [n for n in notes if n.startswith("attempt=")]
            restarted = f"attempt={r['attempt']} (restarted from scratch with the same seed after an interruption)"
            self.expect(attempts == ([restarted] if r["attempt"] > 1 else []), "ledger",
                        f"{row.run_id} (attempt {r['attempt']}): attempt notes {attempts}")
            note = (manifest.SURPLUS_NOTE if r["surplus"] else manifest.replacement_note(r["replaces"])
                    if r["replaces"] else None)
            self.expect(note is None or note in notes, "ledger", f"{row.run_id}: no note {note!r} in {notes}")
        for run_id, r in state.items():
            should = r["status"] == "ledgered" or (r["status"] == "excluded" and r["ledger_written"]
                                                   and RunSpec.from_json(r["spec"]).group not in
                                                   manifest.CONTINUATION_GROUPS)
            self.expect(not should or run_id in count, "ledger", f"{run_id} is {r['status']} without its ledger row")

    def close(self) -> None:
        """Kill every launcher child of every scheduler of the scenario, and any other launcher of its data root."""
        for inst in self.instances:
            for proc in inst._procs.values():
                if proc.poll() is None:
                    with suppress(OSError):
                        os.killpg(proc.pid, signal.SIGKILL)  # each run starts a session of its own
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=30)
            inst.db.close()
        needle = str(self.tmp).encode()
        for entry in Path("/proc").iterdir():
            with suppress(OSError, ValueError):
                cmdline = (entry / "cmdline").read_bytes()
                if needle in cmdline and FAKE.name.encode() in cmdline:
                    os.kill(int(entry.name), signal.SIGKILL)


# -- decisions and the drain -------------------------------------------------------------------------------------------


def named_actions(text: str) -> list[tuple[str, str, bool]]:
    """(run, action, with --defect-fixed) of every command a decision names; `set-policy restart` as ("", ...)."""
    acts = [(m.group(1), m.group(2), bool(m.group(3))) for m in COMMAND.finditer(text)
            if not m.group(1).isupper()]  # RUN, PARENT, DEPENDENT: placeholders of a generic text
    fixed = {run for run, action, defect in acts if action == "replace" and defect}  # a stop rule governs the run
    acts = [a for a in acts if not (a[1] == "replace" and not a[2] and a[0] in fixed)]
    if "`schedule set-policy restart`" in text:
        acts.append(("", "set-policy", False))
    return acts


def queued_by(text: str) -> str | None:
    """The design (a DESIGNS label) that queues the missing dependency a "queue it (`schedule add ...`)" decision names,
    or None (no such decision, or no design here queues it)."""
    m = re.match(r"dependency (.+) not queued on this data root: queue it \(`schedule add", text)
    if m is None:
        return None
    missing = set(m.group(1).split(", "))
    return next((label for label, build in DESIGNS.items() if missing & {s.run_id for s in build()}), None)


def perform(w: World, act: tuple[str, str, bool], text: str) -> bool:
    run_id, action, defect = act
    if action == "set-policy":
        return w.op("set-policy", None, "restart", expect_ok=f"listed: {text[:200]}")
    if action == "replace" and defect:
        erratum = w.valid_erratum(commit_if_none=True)
        return w.op("replace", run_id, erratum, expect_ok=f"listed, erratum {erratum} committed: {text[:200]}")
    conditional = (action == "unblock" and "once its dependencies are fine again" in text) or (
        action in ("retry-ledger", "reevaluate") and "fix the cause" in text)
    return w.op(action, run_id, expect_ok="" if conditional else f"listed: {text[:200]}")


def quiet(w: World, passes: int = 80) -> None:
    for _ in range(passes):
        before = w.snapshot()
        w.pass_(1)
        if w.snapshot() == before:
            if not w.live():
                return
            w.release()  # a run that drew 'hang' started after the drain began
    w.expect(False, "no quiescence", f"the scheduler still changes runs after {passes} passes")


def drain(w: World) -> list[tuple[str, str]]:
    """Carry out the decisions `schedule status` lists (every outcome succeeds now) until none names an action left to
    take; returns the runs then left in a status that is not final, with their status (an excluded run that was
    replaced counts as final)."""
    w.steps.append(("drain",))
    w.draw = None
    for _ in range(80):
        quiet(w)
        with w.cli(status=True) as inst:
            decisions = inst.status_report()["decisions"]
            rows = {r["run_id"]: dict(r) for r in inst.rows()}
        acted = False
        for run_id, text in decisions:
            if "restart_commit_mismatch" in text:  # "raise it with the group": here the group reverts HEAD's files
                row = rows[run_id]
                w.revert_files(row["launch_commit"], w.non_neutral_between(row["launch_commit"], w.head))
            elif text.startswith("evaluated, but"):  # the ledger waits for the code the scheduler loaded
                w.restart_scheduler()
            elif (label := queued_by(text)) is not None:  # "queue it (`schedule add ...`)": the design of the run
                w.add(label)
            else:
                acts = named_actions(text)
                if not acts:
                    continue
                accepted = any(perform(w, act, text) for act in acts)  # stops at the first accepted
                w.expect(accepted, "refused listed action", f"{run_id}: every action of {text!r} was refused")
            acted = True
            break
        if not acted:
            return [(r, row["status"]) for r, row in rows.items()
                    if row["status"] not in FINAL and not (row["status"] == "excluded" and row["replaced_by"])]
    w.expect(False, "drain", "the decisions were still not carried out after 80 rounds")
    return []


# -- random scenarios ---------------------------------------------------------------------------------------------


TARGETS = {"restart": ("interrupted",), "replace": ("excluded", "blocked"), "unblock": ("blocked",),
           "requeue": ("pending", "blocked"), "reevaluate": ("eval_failed", "ledger_failed"),
           "retry-ledger": ("ledger_failed", "excluded"), "add-auxiliary": ("pending",)}


def guided_op(w: World, rng: random.Random) -> None:
    """A decision `schedule status` lists, carried out as it says (sometimes with an erratum that is not valid)."""
    with w.cli(status=True) as inst:
        decisions = inst.status_report()["decisions"]
    if not decisions:
        w.pass_(1)
        return
    _, text = rng.choice(decisions)
    acts = named_actions(text)
    if not acts:
        return
    act = acts[0] if rng.random() < 0.6 else rng.choice(acts)
    if act[1] == "replace" and act[2] and rng.random() < 0.3:
        w.op("replace", act[0], rng.choice(["E99"] + [i for i, ok in w.errata if not ok]))  # may well be refused
    else:
        perform(w, act, text)


def random_op(w: World, rng: random.Random) -> None:
    rows = w.rows()
    action = rng.choice(["restart", "replace", "replace", "replace --defect-fixed", "unblock", "requeue", "requeue",
                         "reevaluate", "retry-ledger", "add-auxiliary", "set-policy", "set-policy", "add-surplus"])
    meant = [r for r in rows if r["status"] in TARGETS.get(action.split()[0], ())]
    row = rng.choice(meant) if meant and rng.random() < 0.8 else rng.choice(rows)
    if action == "set-policy":
        w.op("set-policy", None, rng.choice(["hold", "restart", "exclude"]))
    elif action == "add-surplus":
        w.op("add-surplus", None, rng.choice([1, 2]))
    elif action == "replace --defect-fixed":
        w.op("replace", row["run_id"], w.valid_erratum(commit_if_none=rng.random() < 0.5) or "E99")
    else:
        w.op(action, row["run_id"])


@contextmanager
def world(env, monkeypatch, **kw) -> Iterator[World]:
    w = None
    try:
        w = World(env, monkeypatch, **kw)
        yield w
    finally:
        if w is not None:
            w.close()


def random_scenario(env, monkeypatch, seed: int, n_steps: int) -> Counter:
    """One seeded scenario (module docstring), its drain, the check of what the drain leaves (invariant 1: an excluded
    continuation or auxiliary run, or a pending run a launch gate holds, e.g. the stand-in pilot run that a random
    `requeue` rebuilt as the design's pilot run, which determinism_missing holds in registered mode), and the events
    it produced."""
    rng = random.Random(seed)
    family = rng.choice(["pilot", "pilot", "warm", "studyb", "studyb"])
    mode = "registered" if family != "studyb" and rng.random() < 0.35 else "smoke"
    policy = rng.choice(["hold", "restart", "exclude"] if mode == "smoke" else ["restart", "hold"])
    weights = PROFILES[rng.choice(sorted(PROFILES))]

    def draw(row: Any) -> str:
        return rng.choices(list(weights), weights=list(weights.values()))[0]

    with world(env, monkeypatch, mode=mode, policy=policy, max_concurrent=rng.choice([1, 2, 3]), draw=draw) as w:
        parts = FAMILIES[family]
        w.add(parts[0])
        if family == "studyb" and rng.random() < 0.7:  # continuations queued with their parents (Part 3.3)
            w.add("fewshot")
        for _ in range(n_steps):
            r = rng.random()
            if r < 0.30:
                w.pass_(rng.randint(1, 3))
            elif r < 0.39:
                kind = rng.choice(["doc", "analysis", "record", "training", "training", "sched_code", "erratum"])
                w.commit(kind, rng.random() < 0.8, rng.randint(0, 3))
            elif r < 0.45 and w.live():
                w.release()
            elif r < 0.48:
                w.restart_scheduler()
            elif r < 0.53:
                w.add(rng.choice(parts))
            elif r < 0.75:
                guided_op(w, rng)
            else:
                random_op(w, rng)
        left = drain(w)
        with w.cli(status=True) as inst:  # invariant 1 at the end: only runs the scheduler has no action for are left
            reason = {run_id: why for why, runs in inst.status_report()["waiting"].items() for run_id in runs}
            groups = {run_id: inst.spec(run_id).group for run_id, _ in left}
        w.expect(all((status == "excluded" and (run_id in w.o_aux or groups[run_id] in manifest.CONTINUATION_GROUPS))
                     or (status == "pending" and reason.get(run_id) in S.LAUNCH_GATES) for run_id, status in left),
                 "drain end", f"left without a scheduler action: {[(r, s, reason.get(r)) for r, s in left]}")
        return w.events


# One seed for each (design, mode, policy) a scenario draws: the pilot arm in registered mode under 'hold' (2) and
# 'restart' (15), in smoke mode under 'hold' (3), 'restart' (21) and 'exclude' (14); the main N = 0 arm with its
# warm-started runs in registered mode under 'hold' (47) and 'restart' (13), in smoke mode under 'hold' (23),
# 'restart' (7) and 'exclude' (80); the Study B arm with its continuations (smoke mode) under 'hold' (6), 'restart' (5)
# and 'exclude' (11)
FAST_SEEDS = (2, 15, 3, 21, 14, 47, 13, 23, 7, 80, 6, 5, 11)


@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_random_scenarios_keep_the_scheduler_invariants(env, monkeypatch, seed) -> None:
    """Every invariant of the module docstring holds after every step of a seeded random scenario and its drain."""
    events = random_scenario(env, monkeypatch, seed, 30)
    assert events["train_started"] > 0


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(1000, 1060))
def test_a_wider_sweep_keeps_the_scheduler_invariants(env, monkeypatch, seed) -> None:
    """The same with longer scenarios over more seeds (`pytest -m slow`)."""
    random_scenario(env, monkeypatch, seed, 45)


# -- directed scenarios: each path the invariants are about, reached on purpose ---------------------------------------


def test_the_stop_at_the_seed_target_holds_on_every_path(env, monkeypatch) -> None:
    """Q-exclusion-breaker: two crashes pause the pilot arm and the operator replaces; the third crash reaches the
    pilot's seed target (3): no replacement by the scheduler, and `replace` is refused without an erratum, with an id
    the log lacks and with an incomplete log (analysis.records.load_errata refuses it), then accepted with a complete
    one; a later exclusion with another cause waits for a fixed defect too, and the drain resumes it."""
    p = {s: f"{PILOT_BASE}-s{s}" for s in (0, 5, 6, 7, 8)}
    with world(env, monkeypatch, mode="smoke", policy="hold", max_concurrent=1) as w:
        w.add("pilot")
        w.assigned.update({(p[0], 1): "crash", (p[5], 1): "crash", (p[6], 1): "crash", (p[7], 1): "nonfinite"})
        quiet(w)
        assert w.op("replace", p[5])  # paused below the seed target: the operator replaces
        quiet(w)
        assert not w.op("replace", p[6]) and not w.op("replace", p[6], "E1")
        w.commit("erratum", complete=False)
        assert not w.op("replace", p[6], "E1")
        assert w.op("replace", p[6], w.valid_erratum(commit_if_none=True))
        quiet(w)
        assert [r["replaced_by"] for r in w.rows() if r["run_id"] == p[7]] == [None]  # another cause: it waits too
        assert drain(w) == []
        assert {r["run_id"]: r["replaced_by"] for r in w.rows() if r["replaced_by"]} == {
            p[0]: p[5], p[5]: p[6], p[6]: p[7], p[7]: p[8]}


def test_a_run_past_the_restart_cap_is_excluded_by_set_policy_restart(env, monkeypatch) -> None:
    """Q-interrupted-run: under 'hold' a run killed (SIGKILL) three times while watched, restarted by the operator in
    between, is listed with `set-policy restart` only (`resolve RUN restart` refuses it); `set-policy restart`
    excludes it 'incomplete' and replaces it, and restarts a run stopped three times by SIGTERM (machine origin)."""
    s0, s1 = f"{BASE}-s0", f"{BASE}-s1"
    with world(env, monkeypatch, mode="smoke", policy="hold", max_concurrent=2) as w:
        w.add("base")
        w.assigned.update({**{(s0, k): "interrupt" for k in (1, 2, 3)}, **{(s1, k): "sigterm" for k in (1, 2, 3)}})
        quiet(w)
        for _ in range(2):
            assert w.op("restart", s0) and w.op("restart", s1)
            quiet(w)
        assert not w.op("restart", s0)  # past the cap
        with w.cli(status=True) as inst:
            decisions = dict(inst.status_report()["decisions"])
        assert "`schedule set-policy restart` excludes it" in decisions[s0] and f"resolve {s0}" not in decisions[s0]
        assert f"`schedule resolve {s1} restart`" in decisions[s1]
        assert w.op("set-policy", None, "restart")
        assert drain(w) == []
        state = {r["run_id"]: (r["status"], r["attempt"], r["failure_cause"]) for r in w.rows()}
        assert state[s0] == ("excluded", 3, "incomplete") and state[s1] == ("ledgered", 4, None)
        assert state[f"{BASE}-s5"] == ("ledgered", 1, None)


def test_a_restart_waits_while_a_file_a_run_reads_differs_from_its_attempts_commit(env, monkeypatch) -> None:
    """Q-interrupted-run, Since the decision (registered mode): after commits of documentation, analysis code, a record
    and the scheduler's own code a held run restarts at HEAD (the running scheduler, whose loaded code changed, writes
    its row only once restarted: `ledger_waiting`, listed); after a commit of training code a restart waits
    (restart_commit_mismatch, the file named, no scheduler action) until HEAD gets the attempt's file back."""
    p0, p1 = f"{PILOT_BASE}-s0", f"{PILOT_BASE}-s1"
    with world(env, monkeypatch, mode="registered", policy="hold", max_concurrent=1) as w:
        w.add("pilot")
        w.assigned.update({(p0, 1): "sigterm", (p1, 1): "sigterm"})
        quiet(w)
        for kind in ("doc", "analysis", "record", "sched_code"):
            w.commit(kind)
        assert w.op("restart", p0)
        quiet(w)
        w.commit("training")
        assert w.op("restart", p1)
        quiet(w)
        with w.cli(status=True) as inst:
            report = inst.status_report()
        decisions = dict(report["decisions"])
        assert decisions[p0].startswith("evaluated, but the ledger is not written while code this scheduler loaded")
        assert report["waiting"]["restart_commit_mismatch"] == [p1] and "changes envs/onset.py," in decisions[p1]
        assert drain(w) == []
        assert {r["run_id"]: (r["status"], r["attempt"]) for r in w.rows()} == {
            p0: ("ledgered", 2), p1: ("ledgered", 2), f"{PILOT_BASE}-s2": ("ledgered", 1)}


def test_a_replaced_study_b_parent_hands_its_continuations_to_its_replacement(env, monkeypatch) -> None:
    """Part 3.3 and Q-continuations: the few-shot continuations of a Study B parent excluded and replaced before they
    were queued are superseded on arrival and its replacement's are queued in their place (``_add_sql``); an excluded
    continuation is left to the group, with no scheduler action."""
    cont = manifest.study_b_fewshot([studyb_parent(1)])[0].run_id
    with world(env, monkeypatch, mode="smoke", policy="restart", max_concurrent=2) as w:
        w.add("studyb")
        w.assigned.update({("T-B-Moderate-s0", 1): "crash", (cont, 1): "crash"})
        quiet(w)
        w.add("fewshot")
        assert drain(w) == [(cont, "excluded")]
        status = Counter(r["status"] for r in w.rows())
        assert status == {"superseded": 4, "continued": 7, "excluded": 2, "ledgered": 2}


def test_a_warm_started_run_follows_its_n0_runs_exclusion(env, monkeypatch) -> None:
    """Q-warm-start: the warm-started run of seed 0, whose N = 0 run crashed, is blocked and replaced by the operator;
    its replacement depends on the N = 0 run of seed 5, which crashes too (the breaker leaves it unreplaced), so it is
    blocked and replaced in turn; the next replacement's N = 0 seed was never queued: `schedule status` names
    `add-auxiliary`, the auxiliary N = 0 run is queued and trained, and the N = 0 arm's own replacement then takes
    the next unused seed (Q-seed-collision)."""
    b, warm = (lambda s: f"{BASE}-s{s}"), (lambda s: f"{WARM}-s{s}")
    with world(env, monkeypatch, mode="smoke", policy="hold", max_concurrent=1) as w:
        w.add("base")
        w.add("warm")
        w.assigned.update({(b(0), 1): "crash", (b(5), 1): "crash"})
        quiet(w)
        assert w.op("replace", warm(0))
        quiet(w)
        assert w.op("replace", warm(5))
        quiet(w)
        with w.cli(status=True) as inst:
            decision = dict(inst.status_report()["decisions"])[warm(6)]
        assert f"`schedule resolve {warm(6)} add-auxiliary`" in decision
        assert w.op("add-auxiliary", warm(6))
        assert drain(w) == []
        state = {r["run_id"]: (r["status"], r["replaced_by"]) for r in w.rows()}
        assert state[warm(6)] == ("ledgered", None) and state[b(6)] == ("ledgered", None)
        assert state[b(5)] == ("excluded", b(7)) and w.events[S.AUXILIARY_EVENT] == 1


def test_the_unconstrained_run_is_recorded_in_the_sidecar_on_every_path(env, monkeypatch) -> None:
    """Q-ledger-v2: the pilot's unconstrained PPO run has no row in ledger schema v1; its sidecar record is its ledger
    record on every path (an exclusion with its cause, a cap exclusion after three SIGKILLs, a replacement, a
    completed run), never written twice, under the same breaker and seed rules as a ledger row's run."""
    u = {s: f"T-B-unconstrained-s{s}" for s in (0, 1, 2, 5, 6, 7)}
    with world(env, monkeypatch, mode="smoke", policy="restart", max_concurrent=2) as w:
        w.add("sidecar")
        w.assigned.update({(u[0], 1): "crash", (u[5], 1): "nonfinite", **{(u[1], k): "interrupt" for k in (1, 2, 3)},
                           (u[2], 1): "segv"})
        quiet(w)
        assert drain(w) == []
        state = {r["run_id"]: (r["status"], r["failure_cause"], r["ledger_written"]) for r in w.rows()}
        assert state[u[0]] == ("excluded", "crash", 1) and state[u[1]] == ("excluded", "incomplete", 1)
        assert state[u[2]] == ("excluded", "crash", 1) and state[u[5]] == ("excluded", "non_finite_multiplier", 1)
        assert not w.paths.main.exists() and not w.paths.pilot.exists()
        assert len(list(w.paths.sidecar_dir.glob("*.json"))) == len(state)


# -- seeded property checks of the classes round 3 fixed ---------------------------------------------------------------


def busy_scenario(env, monkeypatch, seed: int, n_steps: int = 24) -> Counter:
    """Warm-started runs and their N = 0 arm queued in either order, or the arm left for the decision to queue it
    (HANDOVER.md task 31: a warm-started run waits for its N = 0 run, even one queued later), and, at a random step,
    runs that hang until released (DESIGNS "hog"), on one slot; N = 0 runs crash often: the decisions `schedule status`
    lists are taken while the slot is busy, and the after-pass oracle (invariant 9) checks that every run whose
    dependency is excluded is blocked at once."""
    rng = random.Random(seed)

    def draw(row: Any) -> str:  # N = 0 runs crash often; the hog runs hang, keeping the slot busy
        if row["arm_id"] == BASE:
            return rng.choices(["crash", "nonfinite", "success"], weights=[5, 2, 3])[0]
        return "hang" if row["arm_id"] == f"{BASE}-hog" else rng.choice(["success", "success", "crash"])

    order = rng.choice([("base", "warm"), ("warm", "base"), ("warm",)])
    mode = rng.choice(["smoke", "registered"])
    with world(env, monkeypatch, mode=mode, policy="hold", max_concurrent=1, draw=draw) as w:
        for label in order:
            w.add(label)
        for _ in range(n_steps):
            r = rng.random()
            if r < 0.06:
                w.add("hog")  # queued after the replacements so far, before those to come
            elif r < 0.4:
                w.pass_(1)
            elif r < 0.75:
                guided_op(w, rng)
            elif r < 0.85 and w.live():
                w.release()
            elif r < 0.92:
                w.commit(rng.choice(["doc", "record", "sched_code"]), pick=rng.randint(0, 3))
            else:
                w.restart_scheduler()
        left = drain(w)  # an excluded auxiliary run is never repeated or replaced (Q-warm-start): no action remains
        assert all(status == "excluded" and run_id in w.o_aux for run_id, status in left), left
        return w.events


@pytest.mark.parametrize("seed", (26, 31, 36))
def test_busy_slots_and_either_queue_order_leave_every_decision_listed_and_accepted(env, monkeypatch, seed) -> None:
    """Invariants 1 and 9 on one busy slot. Seed 26 queues the warm-started runs alone (smoke mode): a warm-started run
    of a registered seed is told to queue its N = 0 arm (`schedule add --design main`, which the drain does), never
    `add-auxiliary` (Q-warm-start). Seed 31 queues the N = 0 arm first (registered mode) and seed 36 the warm-started
    runs first (smoke mode); both take decisions, and leave runs blocked, while a run that hangs holds the slot. Every
    decision listed is accepted, and every run ends final but an excluded auxiliary run."""
    events = busy_scenario(env, monkeypatch, seed)
    assert events["train_started"] > 0


@pytest.mark.parametrize("seed", (1, 5))
def test_a_dependent_of_an_excluded_run_is_blocked_while_every_slot_is_busy(env, monkeypatch, seed) -> None:
    """Invariant 9 on the paths that queue a run after its dependency's exclusion, while runs that hang hold every slot
    (seed 1: one slot, smoke mode; seed 5: two slots, registered mode): `schedule add` of the warm-started runs after
    the N = 0 run of seed 0 crashed, and the replacement `resolve RUN replace` queues for the blocked warm-started run,
    whose N = 0 run of seed 5 was excluded too (Q-warm-start). Each is blocked by the next pass, its decision listed
    and accepted while the slots stay busy."""
    rng = random.Random(seed)
    k = rng.choice([1, 2])
    with world(env, monkeypatch, mode=rng.choice(["smoke", "registered"]), policy="hold", max_concurrent=k) as w:
        w.add("base")
        w.assigned.update({(f"{BASE}-s0", 1): "crash", (f"{BASE}-s5", 1): rng.choice(["crash", "nonfinite"])})
        quiet(w)
        w.assigned.update({(f"{BASE}-hog-s{i}", 1): "hang" for i in range(3)})
        w.add("hog")
        w.pass_(1)  # the hog runs take every slot
        w.add("warm")  # queued after the exclusion of the N = 0 run of seed 0
        w.pass_(rng.randint(1, 2))
        assert [r["status"] for r in w.rows() if r["run_id"] == f"{WARM}-s0"] == ["blocked"]
        assert len([r for r in w.rows() if r["status"] == "training"]) == k  # every slot is still busy
        assert w.op("replace", f"{WARM}-s0", expect_ok="listed for a blocked warm-started run")
        w.pass_(rng.randint(1, 2))  # its replacement depends on the excluded N = 0 run of seed 5
        assert [r["status"] for r in w.rows() if r["run_id"] == f"{WARM}-s5"] == ["blocked"]
        assert w.op("replace", f"{WARM}-s5", expect_ok="listed for a blocked warm-started run")
        left = drain(w)
        assert all(status == "excluded" and run_id in w.o_aux for run_id, status in left), left


def ledger_wait_scenario(env, monkeypatch, seed: int) -> list[str]:
    """Registered pilot runs whose ledger rows wait while HEAD changes code the running scheduler loaded (here its own
    code, pilot/scheduler.py), once and then again, with commits of other files between: after every pass the reason
    `schedule status` shows for an evaluated run is the one the scheduler waits for now (invariant 9), and a scheduler
    left with nothing but such rows does not count them as work it can do (``_launchable_left``); the drain restarts the
    scheduler, which writes them. Returns the runs that waited."""
    rng = random.Random(seed)
    outcomes = ["success", "success", "success", "crash", "evalfail"]
    with world(env, monkeypatch, mode="registered", policy="restart", max_concurrent=rng.choice([1, 2, 3]),
               draw=lambda row: rng.choice(outcomes)) as w:
        w.add("pilot")
        w.commit("sched_code")  # every ledger row of the running scheduler waits from now on
        for _ in range(12):
            r = rng.random()
            if r < 0.55:
                w.pass_(1)
            elif r < 0.85:
                w.commit(rng.choice(["sched_code", "doc", "record", "analysis"]), pick=rng.randint(0, 3))
            else:
                guided_op(w, rng)
        quiet(w)
        waiting = [r["run_id"] for r in w.rows() if r["status"] == "evaluated"]
        w.expect(not waiting or not w.sched._launchable_left(), "idle",
                 f"{waiting} wait for a restart of the scheduler, which still counts them as work left")
        assert drain(w) == []
        return waiting


@pytest.mark.parametrize("seed", (2,))
def test_a_waiting_ledger_row_shows_the_reason_of_now_and_leaves_the_scheduler_idle(env, monkeypatch, seed) -> None:
    """Invariant 9 and the idle rule on rows that wait for a restart of the scheduler (``_ledger_code_problem``)."""
    assert ledger_wait_scenario(env, monkeypatch, seed)


@pytest.mark.parametrize("seed", (1, 3))
def test_a_restart_that_never_trains_keeps_the_commit_it_was_queued_on(env, monkeypatch, seed) -> None:
    """Q-interrupted-run: a restart is queued on the commit its interrupted attempt ran on, and a start that never
    trains (the launcher refuses it, fails before its claim, or finds its plug-in missing), at a HEAD that moved since
    in files no run reads only, leaves it there. Seeded steps (interruptions, restarts, commits of documentation,
    analysis code or training code, scheduler restarts, passes); after each one the launch commit of every pending
    restart is the commit of its last 'restart' event, and `schedule status` holds it (restart_commit_mismatch, naming
    that commit) exactly while HEAD differs from it in the training code."""
    make, set_scenarios, _, tmp = env
    rng = random.Random(seed)
    repo = tmp / "repo"
    head = clean_git_repo(repo)
    monkeypatch.setenv("FAKE_COMMIT", head)
    cfg = {"allow_dirty": False, "allow_pending": True, "repo_root": repo, "require_allocation_for_pilot": False,
           "on_interrupt": "hold"}
    sched = make(**cfg)
    runs = [f"{BASE}-s{s}" for s in (0, 1)]
    sched.add([spec(s) for s in (0, 1)])
    set_scenarios(**{run: "sigterm" for run in runs})
    sched.run(once=True)  # records the flags `schedule status` judges the data root by
    n = 0

    def commit(rel: str) -> None:
        nonlocal n, head
        n += 1
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"change = {n}\n", encoding="utf-8")  # never the stand-in's own code.py
        git(repo, "add", "--", rel)
        git(repo, "-c", "user.email=t@example.org", "-c", "user.name=t", "commit", "-qm", "c")
        head = git(repo, "rev-parse", "HEAD")
        monkeypatch.setenv("FAKE_COMMIT", head)

    def check() -> None:
        with_status = make(**cfg)
        try:
            decisions = dict(with_status.status_report()["decisions"])
            for r in with_status.rows():
                if r["status"] != "pending" or r["attempt"] == 1:
                    continue
                restart = with_status.db.execute("SELECT detail FROM events WHERE run_id = ? AND event = 'restart' "
                                                 "ORDER BY id DESC LIMIT 1", (r["run_id"],)).fetchone()["detail"]
                found = re.search(r"same seed and commit \((\w+)\)", restart)
                assert found is not None, restart
                queued = found.group(1)
                assert r["launch_commit"] == queued, (r["run_id"], r["attempt"], r["launch_commit"], queued)
                changed = "code.py" in git(repo, "diff", "--name-only", queued, head).splitlines()
                held = decisions.get(r["run_id"], "")
                assert ("restart_commit_mismatch" in held) == changed, (r["run_id"], held, changed)
                assert not changed or f"the interrupted attempt ran on {queued}, and HEAD {head}" in held
        finally:
            with_status.db.close()

    for _ in range(30):
        r = rng.random()
        if r < 0.35:
            set_scenarios(**{run: rng.choice(["sigterm", "sigterm", "refused", "noclaim", "unavailable", "success"])
                             for run in runs})
            sched.step()
            for proc in list(sched._procs.values()):
                proc.wait(timeout=120)
        elif r < 0.6:
            interrupted = [row["run_id"] for row in sched.rows("interrupted")]
            if interrupted:
                sched.resolve(rng.choice(interrupted), "restart")
        elif r < 0.85:
            commit(rng.choice(["NOTES.md", "docs/notes.md", "analysis/fix.py", "NOTES.md", "code.py"]))
        else:
            for proc in list(sched._procs.values()):
                proc.wait(timeout=120)
            sched.db.close()
            sched = make(**cfg)  # a new scheduler process: the refusals it remembered are tried again
            sched.run(once=True)
            for proc in list(sched._procs.values()):
                proc.wait(timeout=120)
        check()
    for proc in list(sched._procs.values()):
        proc.wait(timeout=120)
    sched.db.close()


@pytest.mark.parametrize("seed", (1, 2))
def test_a_state_restored_from_a_backup_is_judged_as_the_scheduler_settles_it(env, seed) -> None:
    """HANDOVER.md section 10 (Backups): the state is restored from a backup taken at a random pass, while the runs'
    directories and the ledgers are newer and one launcher still runs (runs outlive the scheduler). `schedule status`
    shows every pending run a ledger or the sidecar records as already_in_ledger, never run_dir_holds_output (whose
    remedy deletes output); no run_dir_holds_output event says to remove output a live launcher of the run uses; no run
    is launched twice; the scheduler settles every recorded run as the ledger records it."""
    import shutil
    import sqlite3

    from pilot.ledger_writer import recorded_anywhere

    make, set_scenarios, paths, tmp = env
    rng = random.Random(seed)
    specs = [spec(s) for s in range(4)]
    hog = specs[rng.randrange(1, 4)]  # hangs, launched after the earliest backup
    set_scenarios(**{**{s.run_id: rng.choice(["success", "success", "crash"]) for s in specs}, hog.run_id: "hang"})
    sched = make(max_concurrent=1)
    sched.add(specs)
    backups: list[Path] = []

    def backup() -> None:
        target = tmp / f"backup{len(backups)}.sqlite"
        with sqlite3.connect(target) as copy:
            sched.db.backup(copy)
        backups.append(target)

    backup()
    for _ in range(60):
        sched.step()
        for run_id, proc in list(sched._procs.items()):
            if run_id != hog.run_id:
                proc.wait(timeout=120)
        if rng.random() < 0.3:
            backup()
        if sched.row(hog.run_id)["status"] == "training" and not sched.rows("pending") and not sched.rows("trained") \
                and not sched.rows("evaluating"):
            break
    assert sched.row(hog.run_id)["status"] == "training"
    procs = sched._procs
    sched.db.close()
    state = sched.cfg.state_path
    # the restored state, older than the ledger and the directories: for an odd seed the backup taken when the runs were
    # queued (the hanging run's launcher is not in it), for an even one a later backup
    shutil.copyfile(backups[0] if seed % 2 else rng.choice(backups[1:] or backups), state)

    def live_launcher(run_id: str) -> bool:
        return any(p.poll() is None for r, p in procs.items() if r == run_id)

    others: list[Scheduler] = []
    try:
        restored = make(max_concurrent=1)
        others.append(restored)
        top = restored.db.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]  # the backup's last event
        report = restored.status_report()
        reasons = {run: why for why, runs in report["waiting"].items() for run in runs}
        for row in restored.rows("pending"):
            recorded = recorded_anywhere(restored.spec(row["run_id"]), paths)
            assert (reasons[row["run_id"]] == "already_in_ledger") == recorded, (row["run_id"], reasons)
        hog_pending = restored.row(hog.run_id)["status"] == "pending"
        assert not seed % 2 or ("already_in_ledger" in report["waiting"] and hog_pending)  # the paths under test
        restored.run(once=True)
        for _ in range(5):
            restored.step()
        since = [e for e in restored.events(limit=1000) if e["id"] > top]
        for ev in since:
            if ev["event"] == "run_dir_holds_output" and live_launcher(ev["run_id"]):
                assert "nothing in it is removed while that process runs" in ev["detail"], ev["detail"]
        started = [e["run_id"] for e in since if e["event"] == "train_starting"]
        assert hog.run_id not in started  # its launcher still runs: never a second one
        assert not hog_pending or any(e["event"] == "run_dir_holds_output" and e["run_id"] == hog.run_id for e in since)
        (tmp / "release").write_text("go", encoding="utf-8")
        procs[hog.run_id].wait(timeout=120)
        restored.step()
        if restored.row(hog.run_id)["status"] == "pending":  # held: its directory holds what the launcher wrote
            assert restored._output_in(hog.run_id)
            run_dir = restored.cfg.run_dir(hog.run_id)
            for path in run_dir.iterdir():  # the operator removes the output by hand, as the event now says
                if path.name != "spec.json":
                    shutil.rmtree(path) if path.is_dir() else path.unlink()
        restored.run(max_passes=200)
        for row in restored.rows():
            assert row["status"] in ("ledgered", "excluded"), (row["run_id"], row["status"])
            assert recorded_anywhere(restored.spec(row["run_id"]), paths)
        rows = [json.loads(p.read_text())["run_id"] for p in paths.sidecar_dir.glob("*.json")] if \
            paths.sidecar_dir.exists() else []
        from results.ledger_schema import load_ledger_as_rows

        ids = [r.run_id for r in load_ledger_as_rows(paths.main)] + rows
        assert sorted(ids) == sorted(set(ids))  # every run recorded once
    finally:
        (tmp / "release").write_text("go", encoding="utf-8")
        for proc in [*procs.values(), *(p for other in others for p in other._procs.values())]:
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=60)
        for other in others:
            other.db.close()


@pytest.mark.parametrize("seed", (1, 2))
def test_status_judges_the_search_gate_as_the_running_scheduler_does(tmp_path, monkeypatch, seed) -> None:
    """The search_record_missing gate of a Study B run, judged by `schedule status` (a process of its own, which loads
    the checker HEAD holds) and by the running scheduler (which loaded the checker once), after seeded commits of the
    checker and of a complete or incomplete record and restarts of the scheduler: after every pass both find the gate,
    or neither, and when the scheduler's loaded checker is not HEAD's, the status names the restart (Limits)."""
    from test_integration_sched import Repo, fake_search_module, record, study_b_run

    rng = random.Random(seed)
    repo = Repo(tmp_path / "repo")
    checker = "studyb/search/__init__.py"
    repo.commit({checker: "# checker v0\n", **record()})
    decision = f"{S.SEARCH_RECORD_DIR}/decision.json"  # the stand-in record's decision (test_integration_sched.record)
    run = study_b_run(pilot=True)
    from pilot.ledger_writer import LedgerPaths

    cfg = {"data_root": tmp_path / "data", "repo_root": repo.root, "allow_dirty": False, "allow_pending": False,
           "require_allocation_for_pilot": False, "poll_seconds": 0.05,
           "ledger_paths": LedgerPaths(main=tmp_path / "ledger.parquet", pilot=tmp_path / "pilot.parquet",
                                       sidecar_dir=tmp_path / "sidecar"),
           "command_builder": lambda stage, spec_path, run_dir: [sys.executable, str(FAKE), stage, str(spec_path),
                                                                 str(run_dir)]}

    def loaded() -> Any:  # a process imports the checker, as it is on disk now
        module = fake_search_module()
        module.__file__ = str(repo.root / checker)
        monkeypatch.setitem(sys.modules, S.SEARCH_MODULE, module)
        return module

    def serving_scheduler() -> tuple[Scheduler, Any]:
        module = loaded()
        sched = Scheduler(SchedulerConfig(**cfg))
        sched.run(once=True)  # no determinism report: the run stays pending, and no launcher starts
        return sched, module

    sched, module = serving_scheduler()
    sched.add([run])
    for n in range(1, 13):
        r = rng.random()
        if r < 0.4:
            repo.commit({checker: f"# checker v{n}\n"})
        elif r < 0.7:  # a complete or incomplete record (its "n" makes every commit a change)
            repo.commit({decision: json.dumps({"outcome": "none", "complete": rng.random() < 0.7, "n": n})})
        elif r < 0.85:
            sched.db.close()
            sched, module = serving_scheduler()
        monkeypatch.setitem(sys.modules, S.SEARCH_MODULE, module)  # the running scheduler's own code
        sched.step()
        theirs = gate_of(sched, run)
        loaded()  # the status process loads HEAD's checker
        status = Scheduler(SchedulerConfig(**cfg))
        try:
            ours = {g["gate"]: g["reason"] for g in status.status_report()["gates"]}.get("search_record_missing")
        finally:
            status.db.close()
        assert (ours is None) == (theirs is None), (n, ours, theirs)
        if theirs is not None and theirs.startswith("the record's checker is not committed as loaded"):
            assert ours is not None and ours.startswith("the record's checker the running scheduler loaded") \
                and "restart the scheduler" in ours, ours
    sched.db.close()


def gate_of(sched: Scheduler, run: RunSpec) -> str | None:
    """The search_record_missing reason with which ``sched`` holds ``run`` now (None: released)."""
    sched._refresh_git()
    return dict(sched.launch_gates(run)).get("search_record_missing")


@pytest.mark.parametrize("seed", range(6))
def test_every_refusal_for_a_blocked_fewshot_continuation_says_what_its_status_says(env, seed) -> None:
    """A blocked few-shot continuation is repeated by its parent's `replace` (Part 3.3; Q-continuations), which needs a
    fixed defect once the parent's arm has as many exclusions with one cause as its seed target (5 here; Table 9.1,
    Q-exclusion-breaker). Over seeded exclusions of the arm, `schedule status`, the refusals of `replace` and `unblock`
    for the continuation and the parent's own plain `replace` agree on whether `--defect-fixed` is needed."""
    from pilot import manifest

    make, _, _, _ = env
    rng = random.Random(seed)
    first = manifest.study_b((0,))[4]
    parents = [first, *(first.with_seed(s) for s in range(5, 5 + rng.randint(0, 6)))]
    causes = [rng.choice(["crash", "crash", "crash", "non_finite_multiplier", "oom"]) for _ in parents]
    cont = manifest.study_b_fewshot([parents[-1]])[0].run_id
    sched = make()
    sched.add([*parents, *manifest.study_b_fewshot([parents[-1]])])
    with sched.db:
        for parent, cause in zip(parents, causes, strict=True):
            sched.db.execute("UPDATE runs SET status = 'excluded', failure_cause = ? WHERE run_id = ?",
                             (cause, parent.run_id))
        sched.db.execute("UPDATE runs SET status = 'blocked' WHERE run_id = ?", (cont,))
    stopped = max(Counter(causes).values()) >= 5  # the oracle's own count against the seed target
    texts = [dict(sched.status_report()["decisions"])[cont]]
    for action in ("replace", "unblock"):
        with pytest.raises(SchedulerError) as refused:
            sched.resolve(cont, action)
        texts.append(str(refused.value))
    assert [("--defect-fixed ERRATUM_ID" in text) for text in texts] == [stopped] * 3, (causes, texts)
    try:
        sched.resolve(parents[-1].run_id, "replace")
        accepted = True
    except SchedulerError:
        accepted = False
    assert accepted == (not stopped)
