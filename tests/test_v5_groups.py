"""Synthetic v5 proposal billing, source identity and two independent tournament decisions."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from rsi_paired.coevolution_workflow import CoevolutionBatch
from rsi_paired.v5_groups import mechanism_winner, memory_selection, meta_memory_winner, proposal_group
from rsi_paired.workflow import ContractError, _Journal, digest


def hypothesis(index):
    return dict(evidence_ids=["pre.diagnosis"], change=f"change {index}", expected_behavior=f"result {index}")


class Proposer:
    def __init__(self, sources, alternate=None):
        self.sources = sources
        self.alternate = alternate
        self.calls = []
        self.plan_failures = 0
        self.bad_alternates = 0

    def plan_group(self, policy, parent, packet, seed, previous=None, error=None):
        self.calls.append(("plan", seed))
        if self.plan_failures:
            self.plan_failures -= 1
            raise ContractError("Invalid plan", draft="truncated")
        return dict(hypotheses=[hypothesis(i) for i in range(len(self.sources))],
                    alternative=hypothesis(3) if self.alternate is not None else None,
                    source=self.sources[0] if self.sources else None,
                    retain_reason="" if self.sources else "No supported hypothesis",
                    loaded_evolver_hash=digest(policy), public_hash=digest(packet))

    def propose_hypothesis(self, policy, parent, packet, seed, previous, error, index, hyp, duplicate=None):
        self.calls.append(("alternate" if duplicate else "source", seed))
        source = self.alternate if duplicate else self.sources[index]
        if duplicate and self.bad_alternates:
            self.bad_alternates -= 1
            source = "invalid"
        return dict(source=source, loaded_evolver_hash=digest(policy), public_hash=digest(packet))

    def check(self, source):
        if source == "invalid":
            raise ContractError("bad syntax")


def group(tmp_path, api, prefix="P", protocol=None):
    ctx = SimpleNamespace(j=_Journal(tmp_path, api, 2), api=api, seed=42, original="parent",
                          mother_hash="mother", ledger=[], memory={}, group_summaries={}, group_inputs={}, protocol=protocol)
    records = proposal_group(ctx, prefix, {}, {"evidence_ids": ["pre.diagnosis"]}, "primary")
    return records, ctx.group_summaries[prefix]


@pytest.mark.parametrize("codes,count", [([], 0), (["a"], 1), (["a", "a"], 1), (["a", "a", "b"], 2),
                                         (["parent"] * 3, 0)])
def test_proposals_only_for_declared_hypotheses(tmp_path, codes, count):
    api = Proposer(codes)
    records, summary = group(tmp_path, api)
    assert len(api.calls) == max(1, len(codes))
    assert len(records) == len(codes)
    assert summary["status"] == ("submitted" if codes else "retained")
    assert summary["retry"] is None and summary["final"]["unique_new"] == count
    assert not (tmp_path / "slots/P3.json").exists() or len(codes) == 3
    assert group(tmp_path, api) == (records, summary)
    assert len(api.calls) == max(1, len(codes))


@pytest.mark.parametrize("failed_plans,valid", [(5, True), (6, False)])
def test_v51_shared_five_attempt_boundary(tmp_path, failed_plans, valid):
    from rsi_paired.panel import V51_FORMAL

    api = Proposer(["new"])
    api.plan_failures = failed_plans
    rows, summary = group(tmp_path, api, protocol=V51_FORMAL)
    assert len(api.calls) == 6
    if valid:
        assert rows["P1"]["valid"] and rows["P1"]["syntax_repairs"] == 5
    else:
        assert rows == {} and summary["status"] == "invalid_plan"


def test_collision_replacement_does_not_reset_slot_repair_budget(tmp_path):
    api = Proposer(["parent"], alternate="improved")
    api.plan_failures = 2
    api.bad_alternates = 2
    records, summary = group(tmp_path, api)
    assert not records["P1"]["valid"]
    assert [kind for kind, _ in api.calls] == ["plan"] * 3 + ["alternate"] * 2
    assert records["P1"]["syntax_repairs"] == 3
    assert summary["initial"]["parent_copies"] == ["P1"]
    assert summary["final"]["invalid"] == ["P1"]
    assert (tmp_path / "groups/P/initial.json").is_file()
    assert group(tmp_path, api) == (records, summary)
    assert len(api.calls) == 5


def test_duplicate_retry_only_once(tmp_path):
    api = Proposer(["a", "a", "a"], alternate="a")
    records, summary = group(tmp_path, api)
    assert summary["retry"]["slot"] == "P2" and summary["retry"]["still_duplicate"]
    assert len(api.calls) == 4
    assert summary["initial"] == summary["final"]
    assert summary["final"]["sibling_copies"] == {"P2": "P1", "P3": "P1"}


def row(source, scores):
    if scores is None:
        return {"source": source, "success_count": None}
    return dict(source=source, success_count=sum(scores),
                evaluation=[{"task_id": str(i), "score": s} for i, s in enumerate(scores)])


def test_memory_prefers_new_at_equal_total_with_different_items():
    records = {"parent": row("base", [0, 1]), "P1": row("base", [0, 1]),
               "P2": row("second", [1, 0]), "P3": row("third", [1, 0])}
    best = mechanism_winner(records, ["P1", "P2", "P3"], ["parent"])
    assert best == "P2"
    assert memory_selection(records, best, ["parent"])["reason"] == "tie_prefer_new"


def test_registered_memory_tie_preference_retains_parent():
    records = {"parent": row("base", [0, 1]), "P1": row("candidate", [1, 0])}
    batch = SimpleNamespace(v5_enabled=True, retain_parent_on_memory_tie=True, strict_selection=False)
    assert CoevolutionBatch._primary_winner(batch, records) == "parent"
    meta = {"parent": records["parent"], "retained": row("candidate", [0, 1]), "N1": row("new", [1, 0])}
    assert meta_memory_winner(meta, retain_parent_on_tie=True) == "parent"
    meta["N1"] = row("new", [1, 1])
    assert meta_memory_winner(meta, retain_parent_on_tie=True) == "N1"


@pytest.mark.parametrize("status,old_source,old_scores,new_scores,adopt,reason", [
    ("submitted", "old", [0, 1], [1, 0], True, "tie_prefer_new"),
    ("submitted", "old", [0, 0], [1, 0], True, "new_higher"),
    ("submitted", "old", [0, 1], [0, 0], False, "old_higher"),
    ("submitted", None, None, [1, 0], False, "no_comparison"),
    ("retained", None, None, [1, 1], True, "tie_prefer_new"),
    ("invalid_plan", None, None, [1, 1], False, "no_comparison"),
])
def test_policy_tie_independent_of_high_scoring_parent(status, old_source, old_scores, new_scores, adopt, reason):
    common = row("parent", [1, 1])
    meta = {"parent": common, "retained": deepcopy(common), "N1": row("new", new_scores)}
    if old_source is not None:
        meta["O1"] = row(old_source, old_scores)
    ctx = SimpleNamespace(strict_selection=False, group_summaries={"O": {"status": status}, "N": {"status": "submitted"}})
    old, new, changed, result = CoevolutionBatch._v5_pair(ctx, meta)
    assert changed is adopt and result["role_selection_reason"] == reason
    assert old == "parent" and new == ("N1" if sum(new_scores) == 2 else "parent")


@pytest.mark.parametrize("parent,retained,old,new,expected", [
    (55, 56, None, 59, "N1"),
    (55, 56, 59, None, "O1"),
    (55, 55, 55, 55, "O1"),
    (55, 55, 53, 54, "retained"),
    (56, 55, 53, 54, "parent"),
])
def test_global_memory_ranking(parent, retained, old, new, expected):
    # Simulate a JSON reader that sorted N before O. Registered order still wins a tie.
    records = {name: dict(source=name, success_count=count)
               for name, count in [("N1", new), ("O1", old), ("parent", parent), ("retained", retained)]}
    assert meta_memory_winner(records) == expected


def test_zero_and_duplicate_groups_through_round_entrypoint(tmp_path):
    from rsi_paired.audit import audit_run
    from rsi_paired.panel import MIXED_FAMILIES, V5_SMOKE
    from rsi_paired.workflow import InfrastructurePending, run_batch
    from rsi_paired.runner import initial_state
    from tests.test_coevolution_workflow import ArmFixture
    from tests.test_rsi_workflow import state

    def execute(run_root, adapter):
        start = dict(state(), arm="D", reviewer=initial_state("D")["reviewer"])
        panels = {phase: [dict(id=f"{phase}-{f}", group_id=f"{phase}-{f}", family=f) for f in MIXED_FAMILIES]
                  for phase in ("learning", "primary", "meta")}
        return run_batch(run_root / "batch", adapter=adapter, state=start, panels=panels, protocol=V5_SMOKE)

    class Round(ArmFixture):
        v5_enabled = True

        def __init__(self):
            super().__init__("D", ["reviewer", "evolver"])
            self.generations = []
            self.reflections = []
            self.stop_once = False

        def learn(self, mechanism, memory, task, seed):
            bank, row = super().learn(mechanism, memory, task, seed)
            return bank, dict(row, family=task["family"])

        def evaluate(self, source, memory, tasks, seeds):
            return [dict(row, family=t["family"]) for t, row in
                    zip(tasks, super().evaluate(source, memory, tasks, seeds))]

        def plan_group(self, policy, parent, packet, seed, **repair):
            prefix = self.job.parent.parent.name
            if self.stop_once and prefix == "N":
                self.stop_once = False
                raise OSError("intentional infrastructure interruption")
            self.generations.append(("plan", prefix))
            count = 3 if prefix == "P" else 0
            return dict(hypotheses=[hypothesis(i) for i in range(count)], alternative=None,
                        retain_reason="" if count else "No actionable difference", source=parent if count else None,
                        public_hash=digest(packet), loaded_evolver_hash=digest(policy))

        def propose_hypothesis(self, policy, parent, packet, seed, previous, error, index, hypothesis, duplicate=None):
            self.generations.append(("source", index))
            return dict(source=parent, loaded_evolver_hash=digest(policy), public_hash=digest(packet))

        def reflect_duplicate(self, role, policy, facts, prior_error):
            self.reflections.append((role, facts["phase"]))
            return dict(reason="All proposed changes copied the deployed program.",
                        evidence_ids=[facts["required_group_citation"], "pre.diagnosis"],
                        next_strategy="Map a precise observed delivery to one concrete edit.", strategy_action="revise")

        def revise_component(self, role, policy, packet, *, decision=None):
            if role == "evolver":
                assert decision["should_update"]
            return super().revise_component(role, policy, packet)

    adapter = Round()
    result = execute(tmp_path, adapter)
    event = result["history"][-1]
    assert not event["adopted"] and event["role_selection_reason"] == "no_comparison"
    assert event["old_offspring_count"] is None and event["new_offspring_count"] is None
    assert result["mechanism"] == "original"
    assert adapter.generations == [("plan", "P"), ("source", 1), ("source", 2), ("plan", "O"), ("plan", "N")]
    assert adapter.evals == [("primary", "original"), ("meta", "original")]
    assert adapter.reflections == [("reviewer", "primary"), ("evolver", "primary")]
    assert event["proposal_groups"]["P"]["final"]["unique_new"] == 0
    assert event["proposal_groups"]["N"]["status"] == "retained"
    totals = json.loads((tmp_path / "batch/primary_execution.json").read_text())
    assert totals == dict(physical_panels=1, native_task_instances=6, unique_new_scored=0,
                          evaluated_as={name: "parent" for name in ("parent", "P1", "P2", "P3")}, rejected={})
    assert event["memory_selection"]["meta"]["reason"] == "retain_baseline"
    assert execute(tmp_path, adapter) == result and len(adapter.evals) == 2
    report = audit_run(tmp_path)
    assert report["status"] == "verified_workflow_only", report["findings"]

    class SeparateMemoryRound(Round):
        def plan_group(self, policy, parent, packet, seed, **repair):
            prefix = self.job.parent.parent.name
            if prefix == "P":
                return super().plan_group(policy, parent, packet, seed, **repair)
            code = "old-bad" if prefix == "O" else "effective"
            return dict(hypotheses=[hypothesis(0)], source=code, alternative=None, retain_reason="",
                        public_hash=digest(packet), loaded_evolver_hash=digest(policy))

        def propose_hypothesis(self, policy, parent, packet, seed, previous, error, index, hypothesis, duplicate=None):
            if previous == "old-bad":
                return dict(source="old-bad", public_hash=digest(packet), loaded_evolver_hash=digest(policy))
            return super().propose_hypothesis(policy, parent, packet, seed, previous, error, index, hypothesis, duplicate)

    separate = SeparateMemoryRound()
    separate.scores.update(original=3, effective=5)
    independent_dir = tmp_path / "independent"
    result = execute(independent_dir, separate)
    event = result["history"][-1]
    assert not event["adopted"] and event["role_selection_reason"] == "no_comparison"
    assert event["old_offspring_count"] is None and event["new_offspring_count"] == 5
    assert result["mechanism"] == "effective" and result["evolver"]["propose"] == "old"
    assert event["selected"] == event["memory_selection"]["meta"]["selected"] == "N1"
    assert execute(independent_dir, separate) == result
    audited = audit_run(independent_dir)
    assert audited["status"] == "verified_workflow_only", audited["findings"]

    retain = SeparateMemoryRound()
    retain.retain_parent_on_memory_tie = True
    retain.scores.update(original=5, effective=5)
    retain_dir = tmp_path / "retain_parent"
    tied = execute(retain_dir, retain)
    assert tied["mechanism"] == "original" and tied["history"][-1]["selected"] == "retained"
    assert json.loads((retain_dir / "batch/registration.json").read_text())["selection_rule"] == "v5.4_strict_improvement"
    audit = audit_run(retain_dir)
    assert audit["status"] == "verified_workflow_only", audit["findings"]

    partial_dir = tmp_path / "partial"
    interrupted = Round()
    interrupted.stop_once = True
    with pytest.raises(InfrastructurePending):
        execute(partial_dir, interrupted)
    assert audit_run(partial_dir)["status"] != "audit_failed", audit_run(partial_dir)["findings"]
    path = partial_dir / "batch/groups/P/summary.json"
    false_counts = json.loads(path.read_text())
    false_counts["final"]["unique_new"] = 2
    path.write_text(json.dumps(false_counts))
    forged = audit_run(partial_dir)
    assert forged["status"] == "audit_failed"
    assert any("duplicate counts" in reason for reason in forged["findings"])
