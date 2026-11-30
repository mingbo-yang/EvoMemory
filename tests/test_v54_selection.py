"""Exercise both deployment decisions through a complete synthetic paired round."""
import json

import pytest

from rsi_paired.audit import audit_run
from rsi_paired.v5_groups import STRICT_SELECTION_RULE, meta_memory_winner
from rsi_paired.workflow import digest
from tests.test_v52_empty_primary import PrimaryFixture, run
from tests.test_v5_groups import hypothesis


class PairedRound(PrimaryFixture):
    def __init__(self, scores):
        super().__init__("primary", revise=True)
        self.scores = dict(original=3, primary=4, **scores)
        self.parent_calls = []

    def plan_group(self, policy, parent, packet, seed, **kwargs):
        prefix = self.job.parent.parent.name
        self.parent_calls.append((prefix, parent))
        planned = [hypothesis(i) for i in range(1 if prefix == "P" else 3)]
        return dict(hypotheses=planned, source="primary" if prefix == "P" else prefix + "1",
                    alternative=None, retain_reason="", public_hash=digest(packet), loaded_evolver_hash=digest(policy))

    def propose_hypothesis(self, policy, parent, packet, seed, previous, error, index, hypothesis, duplicate=None):
        name = self.job.parents[2].name
        self.parent_calls.append((name, parent))
        return dict(source=name, public_hash=digest(packet), loaded_evolver_hash=digest(policy))


@pytest.mark.parametrize("scores,selected,adopted,reason", [
    (dict(O2=4, N3=4), "retained", False, "tie_retain_old"),
    (dict(O2=5, N3=5), "O2", False, "tie_retain_old"),
    (dict(O2=6, N3=5), "O2", False, "old_higher"),
    (dict(O2=5, N3=6), "N3", True, "new_higher"),
    (dict(O2=2, N3=3), "retained", True, "new_higher"),
])
def test_independent_role_and_memory_deployment(tmp_path, scores, selected, adopted, reason):
    adapter = PairedRound(scores)
    result = run(tmp_path, adapter)
    event = result["history"][-1]
    assert event["primary_best"] == "P1"
    assert {source for _, source in adapter.parent_calls} == {"original"}
    assert {slot for slot, _ in adapter.parent_calls} == {"P", "O", "N", "O2", "O3", "N2", "N3"}
    assert event["selected"] == selected
    assert event["memory_selection"]["meta"]["baseline"] == "retained"
    assert event["adopted"] is adopted and event["role_selection_reason"] == reason
    assert (event["old_offspring_best"], event["new_offspring_best"]) == ("O2", "N3")
    assert event["role_score_delta"] == scores["N3"] - scores["O2"]
    versions = event["optimizer_versions"]
    for role in ("reviewer", "evolver"):
        assert versions["proposed"][role] != versions["starting"][role]
        assert versions["deployed"][role] == versions["proposed" if adopted else "starting"][role]
    report = audit_run(tmp_path)
    assert report["status"] == "verified_workflow_only", report["findings"]


def test_fresh_primary_tie_and_legacy_replay(tmp_path):
    def adapter():
        proposal = PrimaryFixture("fresh")
        proposal.scores["fresh"] = proposal.scores["original"]
        return proposal

    current = tmp_path / "current"
    result = run(current, adapter())
    assert result["history"][-1]["selected"] == "parent"
    registration = json.loads((current / "batch/registration.json").read_text())
    assert registration.pop("selection_rule") == STRICT_SELECTION_RULE
    # The historical schema lacked this rule; both original v5.3 variants can be audited.
    for legacy_tie_flag, expected in [(False, "P1"), (True, "parent")]:
        legacy = tmp_path / ("historical_parent" if legacy_tie_flag else "historical_new")
        (legacy / "batch").mkdir(parents=True)
        historical = dict(registration)
        if legacy_tie_flag:
            historical["retain_parent_on_memory_tie"] = True
        (legacy / "batch/registration.json").write_text(json.dumps(historical))
        original = adapter()
        original.retain_parent_on_memory_tie = legacy_tie_flag
        assert run(legacy, original)["history"][-1]["selected"] == expected
        report = audit_run(legacy)
        assert report["status"] == "verified_workflow_only", report["findings"]


def test_retained_incumbent_wins_tie_with_distinct_original_and_offspring():
    records = {name: {"source": name, "success_count": 4} for name in ("parent", "retained", "O1", "N1")}
    assert meta_memory_winner(records, strict=True) == "retained"
    records["parent"]["success_count"] = 5
    assert meta_memory_winner(records, strict=True) == "parent"
