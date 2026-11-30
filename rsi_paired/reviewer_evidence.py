"""Construct a bounded, source-bound record for the Reviewer's own deliberation."""

import json
import re
from difflib import unified_diff
from pathlib import Path

from .roles import _displayed_hash, _safe_diff_line, storage_repair_feedback
from .workflow import digest


# Whole native transitions stay together. Prefer one named example per claim before
# a second example for that claim. Keep a successful and a failed episode if present.
_MAX_WITNESSES = 10
_TRANSITION = re.compile(r"\b(?:learning|primary)\.[\w]+/\d+/\d+\b")


def load_diagnosis_view(roles_root, diagnosis):
    """Retrieve the sealed user message actually displayed for the initial diagnosis."""
    fingerprint = diagnosis["evidence_hash"]
    for filename in sorted((Path(roles_root) / "requests").glob("*/intent*.json")):
        if not (filename.parent / "response.json").is_file():
            continue
        intent = json.loads(filename.read_text())
        if intent["role"] == "diagnose" and intent["policy_hash"] == diagnosis.get("reviewer_policy_hash"):
            body = json.loads(intent["request"]["messages"][-1]["content"])
            if _displayed_hash(body) == fingerprint:
                return body
    raise ValueError("Could not bind the original Reviewer diagnosis to its displayed evidence")


def _primary_rows(records):
    from .coevolution_roles import paired_family_outcomes

    parent = records["parent"]
    source = parent["source"]
    result = {}
    for slot, record in records.items():
        candidate = record.get("source")
        source_hash = digest(candidate) if candidate is not None else None
        if record.get("source_hash", source_hash) != source_hash:
            raise ValueError("Candidate source differs from its sealed digest")
        evaluation = record.get("evaluation")
        key = record.get("eval_key")
        entry = dict(valid=record.get("valid"), source_hash=source_hash, evaluation_key=key,
                     same_source_as_parent=candidate == source if candidate is not None else None,
                     same_evaluation_as_parent=key == parent.get("eval_key") if key is not None else None,
                     successes=record.get("success_count"), tasks=len(evaluation) if evaluation is not None else None)
        if evaluation is not None and all(row.get("family") for row in evaluation):
            entry["paired_family_outcomes"] = paired_family_outcomes(parent["evaluation"], evaluation)
        if "resource_repair" in record:
            entry["resource_repair"] = storage_repair_feedback(record["resource_repair"])
        if record.get("error"):
            entry["check_error"] = str(record["error"])[:400]
        if candidate is not None and candidate != source:
            lines = [s for s in unified_diff(source.splitlines(), candidate.splitlines(), n=0)
                     if s.startswith(("+", "-")) and not s.startswith(("+++", "---"))]
            # Show only the same safe public code fragments used in Evolution Memory.
            fragments = [s for line in lines if (s := _safe_diff_line(line))]
            entry["code_change"] = dict(changed_lines=len(lines), sanitized_excerpt=[s[:200] for s in fragments[:8]],
                                        full_diff_hash=digest(lines))
        result[slot] = entry
    return result


def _witness_excerpt(original, episode):
    archived = episode.get("evidence", {}).get("review_witness")
    if archived is None:
        raise ValueError("Original displayed witness lacks its archived learning row")
    position = original.get("transition_index")
    if position is None:
        if original != archived:
            raise ValueError("Displayed witness does not match its archived episode")
        # Legacy views may identify an entire episode rather than a single transition.
        transition = next(iter(original.get("transitions", [])), {})
    else:
        if (digest(archived) != original["archived_witness_hash"]
                or archived["transitions"][position] != original["transition"]):
            raise ValueError("Displayed transition differs from its sealed learning witness")
        transition = original["transition"]

    delivery = transition.get("delivery")
    # Only the 'excerpt' inside verified delivery came from the actual Actor request.
    # Keep hook-return evidence separate where that raw excerpt was visible.
    item = dict(episode_hash=episode["episode_hash"], task_id=episode["task_id"], family=episode.get("family"),
                score=episode["score"], step=transition.get("step"), action=transition.get("action"),
                feedback=transition.get("feedback"), archived_witness_hash=digest(archived))
    if delivery is not None:
        item["actor_delivery"] = {k: delivery[k] for k in ("request_hash", "packed_hash", "packed_entries", "excerpt")
                                  if k in delivery}
        raw = delivery.get("raw") or {}
        if raw.get("changed_in_packing"):
            item["hook_return_before_packing"] = {k: raw[k] for k in ("hash", "excerpt", "excerpt_status") if k in raw}
    return item


def _claim_witnesses(claims, view, ledger):
    shown = view.get("episode_witnesses", {})
    if not shown:
        return {}
    episodes = {row["episode_hash"]: row for row in ledger}
    candidates = {}
    for reference, witness in shown.items():
        row = episodes.get(witness.get("episode_hash"))
        if row is None:
            raise ValueError("Displayed learning witness has no matching ledger episode")
        candidates[reference] = row
    selected = {}

    def add(ref):
        if ref not in selected and len(selected) < _MAX_WITNESSES:
            selected[ref] = _witness_excerpt(shown[ref], candidates[ref])

    named = []
    for claim in claims:
        cites = list(dict.fromkeys(_TRANSITION.findall(claim["observation"])))
        claim["named_witnesses_not_displayed"] = [ref for ref in cites if ref not in shown]
        refs = [ref for ref in cites if ref in shown]
        named.append(refs)
        if refs:
            add(refs[0])
    for score in (0, 1):
        if any(item["score"] == score for item in selected.values()):
            continue
        ref = next((ref for ref, row in candidates.items() if row["score"] == score), None)
        if ref is not None:
            add(ref)
    for refs in named:
        for ref in refs:
            add(ref)
    # Cover the remaining families before returning extra examples from one family.
    families = sorted({row.get("family", "") for row in candidates.values()})
    for family in families:
        if any(item["family"] == family for item in selected.values()):
            continue
        add(next(ref for ref, row in candidates.items() if row.get("family") == family))
    for claim, refs in zip(claims, named, strict=True):
        claim["witness_refs"] = [ref for ref in refs if ref in selected]
        claim["sampled_context_refs"] = [
            ref for ref in selected if ref not in refs and ref.partition("/")[0] in claim["evidence_ids"]
        ][:2]
    return selected


def _recent_assessments(history):
    # Only the same role's already registered observations from completed rounds.
    # Legacy rounds have no separate claim assessments; never synthesize them.
    notes = []
    for i in range(max(0, len(history) - 3), len(history)):
        event = history[i]
        previous = ((event.get("decision") or {}).get("component_decisions") or {}).get("reviewer") or {}
        checks = []
        for row in previous.get("assessments", []):
            text = row["rationale"]
            checks.append(dict(claim_id=row["claim_id"], judgment=row["judgment"],
                               rationale_excerpt=text[:220], omitted_chars=max(0, len(text) - 220)))
        if checks:
            notes.append(dict(round=i + 1, public_context_hash=event["public_context_hash"], assessments=checks))
    return notes


def build_reviewer_evidence(shared, ledger, primary, history=(), *, diagnosis_view=None):
    """Evidence for a pre-primary diagnosis, followed by independently sourced outcomes.

    `ledger` is the cumulative learning ledger AFTER this round's learning. Family
    witness indices are relative to the original filtered diagnostic window. Resolve
    them via the sealed diagnosis message, never by indexing a current-round slice.
    """
    pre = shared["pre"]["diagnosis"]
    if diagnosis_view is not None and _displayed_hash(diagnosis_view) != pre["evidence_hash"]:
        raise ValueError("Self-audit is using a different diagnostic evidence window")
    claims = [dict(id=f"c{index}", judgment=row["judgment"], observation=row["observation"],
                   evidence_ids=list(row["evidence_ids"]), witness_refs=[], sampled_context_refs=[])
              for index, row in enumerate(pre["findings"], 1)]
    view = diagnosis_view or {}
    witnesses = _claim_witnesses(claims, view, ledger)
    original_counts = view.get("evidence", {}).get("mixed.family_outcomes", {}).get("learning")
    result = dict(round=len(history) + 1, evidence_ids=list(shared["evidence_ids"]),
                diagnosis_evidence_hash=pre.get("evidence_hash"), original_window_available=diagnosis_view is not None,
                diagnostic_window_family_counts=original_counts,
                current_learning_family_counts=shared["pre"].get("mixed.family_outcomes", {}).get("learning"),
                claims=claims, witnesses=witnesses,
                witness_coverage=dict(in_original_message=len(view.get("episode_witnesses", {})),
                                      shown_in_self_audit=len(witnesses)),
                primary=_primary_rows(primary),
                post_review=dict(source="fixed_post_primary_review", findings=shared["review"]["findings"]),
                recent_self_assessments=_recent_assessments(history), retained=shared["retained"])
    if "status" in shared["review"]:
        result["post_review"] = {"status": shared["review"]["status"], "findings": []}
        result["primary_execution"] = shared["primary_execution"]
    if "development_evidence" in shared:
        result["development_evidence"] = shared["development_evidence"]
        result["diagnostic_checked_facts"] = pre["checked_facts"]
    if "family_storage" in shared["pre"]:
        result["family_storage"] = shared["pre"]["family_storage"]
    if "inquiry" in shared:
        result["inquiry"] = {**shared["pre"]["inquiry"], **shared["inquiry"]}
    if "proposal_groups" in shared:
        result["proposal_groups"] = shared["proposal_groups"]
    return result
