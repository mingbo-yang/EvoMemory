"""Synthetic evidence binding tests, independent of native archives and services."""
import json
from copy import deepcopy

import pytest

from rsi_paired.reviewer_evidence import build_reviewer_evidence, load_diagnosis_view
from rsi_paired.roles import _displayed_hash
from rsi_paired.workflow import digest


def record(task, score, text):
    transition = dict(step=7, action={"text": text}, feedback={"text": "synthetic response"},
                      delivery={"request_hash": digest(task), "excerpt": {"text": "synthetic delivery", "start": 8}})
    episode = digest(["receipt", task])
    archive = {"episode_hash": episode, "transitions": [transition]}
    row = dict(task_id=task, family="heat", episode_hash=episode, score=score, evidence={"review_witness": archive})
    wire = dict(episode_hash=episode, transition_index=0, transition=transition, archived_witness_hash=digest(archive))
    return row, wire


def test_audit_binds_claim_to_filtered_original_views_and_common_scores(tmp_path):
    irrelevant, _ = record("prior-other-program", 0, "different action")
    failure, first = record("eligible-failure", 0, "first action")
    success, second = record("eligible-success", 1, "second action")
    ledger = [irrelevant, failure, success]
    view = dict(evidence_layout="mixed_families_v1", evidence={"mixed.family_outcomes": {
        "learning": {"heat": {"tasks": 2, "successes": 1}}}},
        episode_witnesses={"learning.heat/0/0": first, "learning.heat/1/0": second})
    claim = dict(observation="learning.heat/1/0 was received; compare learning.heat/9/0.",
                 judgment="insufficient_evidence", evidence_ids=["learning.heat"])
    diagnosis = dict(evidence_hash=_displayed_hash(view), reviewer_policy_hash=digest("reviewer"), findings=[claim])
    path = tmp_path / "requests" / "fake_request"
    path.mkdir(parents=True)
    (path / "intent.json").write_text(json.dumps(dict(role="diagnose", policy_hash=diagnosis["reviewer_policy_hash"],
        request={"messages": [{"role": "user", "content": json.dumps(view)}]})))
    (path / "response.json").write_text("{}")
    assert load_diagnosis_view(tmp_path, diagnosis) == view
    with pytest.raises(ValueError, match="bind the original"):
        load_diagnosis_view(tmp_path, dict(diagnosis, evidence_hash=digest("wrong")))
    shared = dict(pre=dict(diagnosis=diagnosis), review={"findings": []},
                  evidence_ids=["pre.diagnosis", "post.review"], retained="P2")
    parent = dict(source="baseline", source_hash=digest("baseline"), valid=True,
                  success_count=1, evaluation=[failure, success], eval_key="base-ev")
    changed = dict(source="modified", source_hash=digest("modified"), valid=True, eval_key="other-ev",
                   success_count=1, evaluation=[dict(failure, score=1), dict(success, score=0)])
    primary = dict(parent=parent, P1=deepcopy(parent), P2=changed,
                   P3=dict(source=None, source_hash=None, valid=False, success_count=None, error="a failure"))
    evidence = build_reviewer_evidence(shared, ledger, primary, [], diagnosis_view=view)
    saved = evidence["claims"][0]
    assert saved["observation"] == claim["observation"]
    assert saved["named_witnesses_not_displayed"] == ["learning.heat/9/0"]
    assert saved["witness_refs"] == ["learning.heat/1/0"]
    assert "prior-other-program" not in json.dumps(evidence)
    assert {row["score"] for row in evidence["witnesses"].values()} == {0, 1}
    assert evidence["witnesses"]["learning.heat/1/0"]["action"]["text"] == "second action"
    assert evidence["witnesses"]["learning.heat/1/0"]["actor_delivery"]["request_hash"] == digest("eligible-success")
    assert evidence["primary"]["P1"]["same_source_as_parent"] and evidence["primary"]["P1"]["same_evaluation_as_parent"]
    assert evidence["primary"]["P2"]["paired_family_outcomes"]["heat"] == dict(
        tasks=2, successes=1, parent_successes=1, gained=1, lost=1)
    assert evidence["primary"]["P3"]["tasks"] is None and evidence["primary"]["P3"]["same_source_as_parent"] is None
    with pytest.raises(ValueError, match="different diagnostic evidence window"):
        build_reviewer_evidence(shared, ledger, primary, diagnosis_view=dict(view, evidence_layout="wrong"))
    corrupted = deepcopy(ledger)
    corrupted[2]["evidence"]["review_witness"]["transitions"].clear()
    with pytest.raises(ValueError, match="sealed learning witness"):
        build_reviewer_evidence(shared, corrupted, primary, diagnosis_view=view)
