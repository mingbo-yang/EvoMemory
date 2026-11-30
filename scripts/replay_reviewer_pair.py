"""Evaluate an autonomous Reviewer proposal from a sealed development replay on its registered fresh meta panel."""
import argparse
from collections import Counter
import os
import json
from pathlib import Path

from scripts.replay_reviewer import configure, read, verify_checkpoint


def source_records(stage, plan):
    from evomem.common import file_hash
    from rsi_paired.workflow import _published_records, digest

    model, code = stage.parents[1].name, stage.parent.name + stage.name.removeprefix("evolution-")
    key = model + "/" + code
    archive = stage / "batch"
    start, ledger, shared = verify_checkpoint(stage)
    reg = read(archive / "registration.json")
    resolved = read(archive / "resolved_panels.json")
    mother = read(archive / "parent_snapshot.json")
    seal = read(stage / "complete.json")
    meta = resolved["panels"]["meta"]
    if (seal["state_hash"] != plan["original_state_hash"][key]
            or seal["resolved_panels_hash"] != file_hash(archive / "resolved_panels.json")
            or mother["configuration_hash"] != digest(reg)
            or mother["resolved_panels_hash"] != digest(resolved)
            or mother["framework"] != start["mechanism"]
            or plan["meta_panel_hash"][key] != digest(meta) or len(meta) != 60
            or sorted(Counter(t["family"] for t in meta).values()) != [10] * 6
            or any(e["source"] != "fresh" for e in resolved["sampling"]["meta"]["entries"])):
        raise ValueError("Historical checkpoint or meta task panel differs from its test plan")
    original = read(archive / "primary_results.json")
    # The live workflow publishes controls first; compaction shares records in this order.
    primary = {slot: original[slot] for slot in ("parent", "P1", "P2", "P3")}
    gates = {e["task_id"]: e["source"] for s in resolved["sampling"].values() for e in s["entries"]}
    raw = dict(phase="post_primary", pre=read(archive / "H_pre.json"),
               primary=_published_records(primary, gates), retained=shared["retained"], review=shared["review"],
               evidence_ids=["pre.diagnosis", "post.review", "primary.selection", *["primary." + slot for slot in primary]])
    return model, code, start, ledger, shared, reg, resolved, mother, primary, raw, gates


def verify_priority(plan, model, code, replay, stage, shared):
    from rsi_paired.workflow import digest
    if replay.name != "audit" or replay.parent.name != code or replay.parent.parent.name != model:
        raise ValueError("Expected a registered audit replay checkpoint")
    for earlier in plan["paired_checkpoint_priority_per_model"][model]:
        if earlier == code:
            break
        prior = read(replay.parent.parent / earlier / "audit/decision.json")
        if prior["should_update"] is not False:
            raise ValueError("An earlier checkpoint is eligible under the registered selection order")
    else:
        raise ValueError("Unregistered paired checkpoint")
    registration = read(replay / "replay.json")
    if (registration["variant"] != "audit" or registration["source_stage"] != str(stage)
            or registration["source_receipt"] != read(stage / "complete.json")
            or registration["shared_hash"] != digest(shared)):
        raise ValueError("Registered autonomous decision belongs to a different stage")
    choice = read(replay / "decision.json")
    if choice["should_update"] is not True or choice["target_components"] != ["diagnose"]:
        raise ValueError("This checkpoint produced no autonomous Reviewer revision request")
    return choice, registration


def decision_receipt(replay, registration, evidence, choice):
    """Bind the revision trigger to the actual resident model's sealed reply."""
    from rsi_paired.coevolution_roles import validate_assessments
    from rsi_paired.roles import _evidence_ids, decode_role_response
    from rsi_paired.workflow import digest
    for path in (replay / "roles/requests").glob("*/intent*.json"):
        intent = read(path)
        if (intent["role"] != "reviewer_decide" or intent["policy_hash"] != registration["reviewer_hash"]
                or intent["model_fingerprint"] != registration["model_fingerprint"]
                or intent["public_hash"] != digest(evidence)):
            continue
        wire = intent["request"]
        body = json.loads(wire["messages"][-1]["content"])
        response_path = path.parent / "response.json"
        if body.get("public_evidence") != evidence or not response_path.exists():
            continue
        response = read(response_path)
        raw = decode_role_response(response, wire["model"])
        raw["assessments"] = validate_assessments(raw.get("assessments"), evidence)
        raw["evidence_ids"] = _evidence_ids(raw["evidence_ids"], evidence["evidence_ids"])
        if raw == choice:
            return dict(request_key=path.parent.name, response_hash=digest(response))
    raise ValueError("Decision is not bound to the autonomous Reviewer's recorded response")


def evaluate_pair(batch, raw, original_shared, primary, choice, evidence):
    from rsi_paired.workflow import ContractError, ReviewOutputError, digest
    from rsi_paired.coevolution_workflow import policy_versions
    # The historical initial diagnosis lives in the read-only source, not in this
    # new role journal. Recreate public packing, then bind the independently
    # checked source evidence before entering the native revision pipeline.
    shared = batch._packet("H_shared_source", raw)
    if shared != original_shared:
        raise ValueError("Reconstructed historical public gate differs from the sealed message")
    batch.j.seal("H_shared", shared)
    batch.reviewer_self_evidence = evidence
    batch.j.seal("reviewer_self_evidence", evidence)
    decision = {"arm": "B", "component_decisions": {"reviewer": choice}}
    try:
        revised = batch.j.job("revision", [digest(batch.old), digest(shared), digest(choice)],
                              lambda: batch._revision(shared, decision))
    except ContractError as exc:
        return dict(status="invalid_self_revision", reason=str(exc))
    if revised["evolver"] != batch.old or revised["reviewer"] == batch.reviewer:
        raise ValueError("Paired contrast must change only the Reviewer's diagnosis strategy")
    try:
        branches = batch._paired_proposals(revised, shared, raw, primary)
    except ReviewOutputError as exc:
        return dict(status="invalid_paired_diagnosis", reason=str(exc))
    arms = {}
    for label, policy, packet in branches:
        for i in range(3):
            name = f"{label}{i+1}"
            arms[name] = batch._slot(name, i, policy, packet, "meta_old" if label == "O" else "meta_new")
    batch.j.seal("paired_seal", {name: digest(candidate) for name, candidate in arms.items()})
    retained = shared["retained"]
    rows = {name: dict(valid=True, source=primary[slot]["source"], source_hash=primary[slot]["source_hash"])
            for name, slot in (("retained", retained), ("parent", "parent"))}
    rows.update(arms)
    batch._evaluate(rows, "meta")
    review = batch._review("meta", rows, retained=(retained, primary[retained]))
    _, _, wins, comparison = batch._select_pair(rows)
    scores = {name: dict(successes=row["success_count"], valid=row["valid"], source_hash=row["source_hash"],
                         error=row.get("error"), evaluation_key=row.get("eval_key"))
              for name, row in rows.items()}
    delta = comparison["paired_optimizer_family_outcomes"]
    totals = {key: sum(f[key] for f in delta.values()) for key in ("tasks", "gained", "lost")} if delta else None
    return dict(status="paired_complete", strict_win=wins, comparison=comparison, paired_counts=totals,
                fixed_meta_review_hash=digest(review),
                scores=scores, old_policy_versions=policy_versions(batch.state),
                proposed_policy_versions=policy_versions(revised))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "plan", "replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    stage, planfile, replay, out = (getattr(args, k).resolve() for k in ("stage", "plan", "replay", "out"))
    if out.is_relative_to(stage.parents[2]) or out.is_relative_to(replay) or replay.is_relative_to(out):
        raise ValueError("Pair receipts must be isolated from the historical campaign and autonomous decision")
    cfg = configure(stage)
    original_runtime = read(stage / "runtime.json")
    os.environ["EVOMEMORY_ENABLE_OPTIONAL_MODELS"] = original_runtime["optional_models"]
    from evomem.common import file_hash
    from rsi_paired.coevolution_workflow import CoevolutionBatch
    from rsi_paired.panel import save_registration
    from rsi_paired.runner import open_stage
    from rsi_paired.workflow import _lock, digest
    plan = read(planfile)
    model, code, start, ledger, shared, reg, resolved, mother, primary, raw, gates = source_records(stage, plan)
    choice, registration = verify_priority(plan, model, code, replay, stage, shared)
    from rsi_paired.reviewer_evidence import build_reviewer_evidence, load_diagnosis_view
    evidence = build_reviewer_evidence(shared, ledger, primary, start["history"],
                                       diagnosis_view=load_diagnosis_view(stage / "roles", shared["pre"]["diagnosis"]))
    if evidence != read(replay / "reviewer_self_evidence.json"):
        raise ValueError("Sealed autonomous decision evidence differs from reconstructed checkpoint")
    wire_receipt = decision_receipt(replay, registration, evidence, choice)
    manifest = read(stage.parents[2] / "panel.json")
    tasks = reg["learning_history_tasks"] + [t for k in ("learning", "primary", "meta") for t in reg["panels"][k]]
    binding = dict(test_plan_hash=digest(plan), source_stage=str(stage), source_complete=read(stage / "complete.json"),
                   source_replay_hash=digest(registration), decision_receipt=wire_receipt, source_shared_hash=digest(shared),
                   decision_hash=digest(choice), self_evidence_hash=digest(evidence), meta_panel_hash=digest(resolved["panels"]["meta"]),
                   original_arm=start["arm"], test_arm="B", deployment=False, replay_script_hash=file_hash(__file__))
    with _lock(out):
        save_registration(out / "pair-input.json", binding)
        if (out / "pair-result.json").is_file():
            result = read(out / "pair-result.json")
            if result["binding_hash"] != digest(binding):
                raise ValueError("Sealed result belongs to another replay")
            print(out / "pair-result.json", flush=True)
            return
        with open_stage(out, cfg, manifest, tasks, learning_archive=stage.parent / "learning", arm="B") as adapter:
            live = read(out / "runtime.json")
            fields = ("native_fingerprint", "capability_fingerprint", "model_config_hash", "checkpoint_hash", "model_identity")
            if any(live[k] != original_runtime[k] for k in fields):
                raise ValueError("Replay's evaluator, capabilities or resident model differs from source")
            batch = CoevolutionBatch(out / "batch", dict(start, arm="B"), reg["panels"], adapter, reg["seed"], False,
                                     reg["budget"], reg["learning_history_tasks"], reg["protocol"])
            batch.memory, batch.ledger, batch.mother_hash = mother["memory"], ledger, digest(mother)
            batch.panels, batch.sampling, batch.gate_sources = resolved["panels"], resolved["sampling"], gates
            batch.j.seal("parent_snapshot", mother)
            batch.j.seal("resolved_panels", resolved)
            result = evaluate_pair(batch, raw, shared, primary, choice, evidence)
        save_registration(out / "pair-result.json", dict(result, binding_hash=digest(binding), deployed=False))
    print(out / "pair-result.json", flush=True)


if __name__ == "__main__":
    main()
