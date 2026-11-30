"""Reconstruct the independent natural decisions and paired policy commitments."""
import hashlib
import json
import re
from pathlib import Path

from . import v5_roles, v5_self_role
from .v5_self_role import ROLE_OUTPUT_CONTRACT
from .panel import V5_PROTOCOLS, STORAGE_EVOLUTION_PROTOCOLS
from .coevolution_workflow import ARM_COMPONENTS, TARGETS, policy_versions, previous_result
from .roles import _displayed_hash, _review_findings, decode_role_response
from .workflow import ContractError, _review_records, canonical, digest


def _verify_rejected_role_output(audit, job, role, model, body, raw, outcome):
    """A paid correction requires a reproducible defect in the sealed physical response."""
    from .coevolution_roles import CoevolutionRolesMixin, seal_role_decision
    from .roles import _format
    from .v5_role_facts import validate_response

    def count_prompt(text):
        tokenizer = getattr(audit, 'role_replay_tokenizer', None)
        if tokenizer is None:
            from phase1_codegen.tokenization import Tokenizer
            identity = json.loads((audit.root / 'runtime.json').read_bytes())['model_identity']
            tokenizer = Tokenizer(identity['reported_checkpoint'], model_name=identity['model_name'])
            audit.role_replay_tokenizer = tokenizer
        return tokenizer.count(text)

    packet = body['public_evidence']
    component = 'reviewer' if role.startswith('reviewer_') else 'evolver'
    try:
        value = decode_role_response(raw, model)
        validate_response(role, body, value, _format(role, body)['json_schema']['schema'])
        if role.endswith('decide'):
            seal_role_decision(component, packet, value, host_target=True)
        else:
            CoevolutionRolesMixin.admit_revision(component, body['current_strategy'], packet, value,
                                                 True, count_prompt)
    except ContractError as exc:
        expected = {'ok': False, 'error': str(exc), 'draft': exc.draft}
        audit.check(outcome == expected, 'Sealed role rejection differs from physical replay: ' + job)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        audit.check(False, f'Cannot replay the sealed role rejection: {job}: {exc}')
    else:
        audit.check(False, 'Valid physical role output was marked failed: ' + job)


def _ordered_citation_enums(node, path=()):
    """Only generated citation enums can inherit the insertion order of a public mapping."""
    if isinstance(node, dict):
        return {k: _ordered_citation_enums(v, (*path, k)) for k, v in node.items()}
    if isinstance(node, list):
        if (path[-4:] in (("properties", "evidence_ids", "items", "enum"),
                          ("properties", "fact_ids", "items", "enum"))
                and all(isinstance(item, str) for item in node)):
            return sorted(node)
        return [_ordered_citation_enums(item, (*path, "[]")) for item in node]
    return node


def _wire(audit, job, role, receipt, *, seed=None, verify_refusal=False):
    if not audit.real or receipt is None:
        return None
    matched = []
    for key, requests in audit.intents.items():
        first = requests[0]
        if first["role"] != role:
            continue
        binding = {k: first[k] for k in ("role", "model_fingerprint", "policy_hash", "request")}
        if digest(dict(binding, job=f"batch/jobs/{job}/private")) == key:
            matched.append((key, first))
    if not audit.check(len(matched) == 1, f"Unbound component model request: {job}"):
        return None
    key, item = matched[0]
    if seed is not None:
        audit.check(item["request"].get("seed") == seed, f"Wrong physical model request seed: {job}")
    raw = json.loads((audit.root / "roles/requests" / key / "response.json").read_text())
    try:
        answer = decode_role_response(raw, item["request"]["model"])
    except ContractError:
        answer = None
    body = json.loads(item["request"]["messages"][-1]["content"])
    if v5_self_role.applies(role, body):
        runtime = json.loads((audit.root / "runtime.json").read_bytes())
        budget = runtime.get("self_role_output_budget")
        context = runtime.get("context_tokens")
        role_limit = runtime.get("role_limits", {}).get(role)
        measured = (raw.get("usage") or {}).get("prompt_tokens")
        for send in audit.intents[key]:
            prompt = send.get("local_prompt_tokens")
            maximum = send["request"].get("max_tokens")
            valid_counts = (type(context) is int and type(prompt) is int and prompt > 0
                            and isinstance(role_limit, list) and len(role_limit) == 2 and type(role_limit[1]) is int)
            expected = None
            if valid_counts:
                try:
                    expected = v5_self_role.output_allowance(role, context, prompt, role_limit[1],
                                                             correction=bool(body.get("prior_format_error")))
                except ContractError:
                    pass
            audit.check(budget == v5_self_role.WINDOW_POLICY and type(maximum) is int and maximum == expected
                        and send.get("job") == f"batch/jobs/{job}/private"
                        and (measured is None or measured == prompt),
                        "Self-role output allocation differs from the registered context or physical usage: " + job)
    if getattr(audit, "development_facts", False) and role in {
            "diagnose", "reviewer_decide", "decide", "reviewer_revise", "revise"}:
        from .roles import _format
        from .v5_role_facts import VERSION, validate_response
        public = body.get("public_evidence")
        expected_hash = digest(public) if public is not None else None
        for send in audit.intents[key]:
            binding = {k: send[k] for k in ("role", "model_fingerprint", "policy_hash", "request")}
            audit.check(digest(dict(binding, job=f"batch/jobs/{job}/private")) == key
                        and send.get("public_hash") == expected_hash,
                        "Physical role attempt differs from the bound request or packet: " + job)
        facts = body.get("public_evidence", body.get("evidence", {})).get("development_evidence")
        if audit.check(isinstance(facts, dict) and facts.get("version") == VERSION,
                       "Missing scoped facts on physical request: " + job):
            expected = _format(role, body)
            actual = item["request"].get("response_format")
            audit.check(canonical(_ordered_citation_enums(actual)) == canonical(_ordered_citation_enums(expected)),
                        "Physical role schema differs from the local fact contract: " + job)
            if receipt["ok"]:
                try:
                    validate_response(role, body, answer, expected["json_schema"]["schema"])
                except ContractError as exc:
                    audit.check(False, f"Accepted role output violates its scoped schema: {job}: {exc}")
    if job.startswith('storage_repairs/'):
        expected_job = f'batch/jobs/{job}/private'
        expected_public = digest(body['public_evidence'])
        audit.check(all(send.get('job') == expected_job and send.get('public_hash') == expected_public
                        for send in audit.intents[key]),
                    'Storage correction lacks the original job or public packet on its physical wire')
    if verify_refusal and not receipt['ok']:
        _verify_rejected_role_output(audit, job, role, item['request']['model'], body, raw, receipt)
    return body, answer, item["policy_hash"]


def _self_role_wire(audit, job, role, receipt, binding, expected_body):
    """Check the effective logical result against both the first and any charged correction."""

    def read_wire(path, result, body):
        if result is not None and result.get("error_kind") == "role_input":
            target = f"batch/jobs/{path}/private"
            audit.check(not any(send.get("job") == target for attempts in audit.intents.values() for send in attempts),
                        "Role input recorded as unsent has a physical request: " + path)
            return None
        wire = _wire(audit, path, role, result, verify_refusal=body.get('role_output_contract') == ROLE_OUTPUT_CONTRACT)
        if wire:
            audit.check(wire[0] == body and wire[2] == binding[0], "Wrong role request inputs: " + path)
        return wire

    if getattr(audit, "role_output_contract", None) != ROLE_OUTPUT_CONTRACT:
        return read_wire(job, receipt, expected_body)
    expected_body = dict(expected_body, role_output_contract=ROLE_OUTPUT_CONTRACT)
    first = "role_outputs/" + job
    audit._job_binding(first, binding)
    outcome = audit.outcome(first)
    if not audit.check(outcome is not None, "Missing initial role output: " + job):
        return None
    wire = read_wire(first, outcome, expected_body)
    kind, component = job.split("/")
    repair = f"role_corrections/{component}/{kind}"
    previous_decision_repair = audit.outcome(f"role_corrections/{component}/self_decisions")
    eligible = (not outcome["ok"] and outcome.get("error_kind") != "role_input"
                and (kind == "self_decisions" or previous_decision_repair is None))
    corrected = audit.outcome(repair)
    audit.check((corrected is not None) == eligible, "Wrong allocation of role correction: " + job)
    if corrected is not None and eligible:
        reason = v5_self_role.correction_reason(outcome["error"])
        audit._job_binding(repair, [job, binding, digest(outcome), reason])
        wire = read_wire(repair, corrected, dict(expected_body, prior_format_error=reason))
        outcome = corrected
    audit.check(receipt == outcome, "Effective role output differs from its sealed attempt: " + job)
    return wire


def _diagnostic_learning(audit, ledger):
    """Resolve the executing program independently of the model's displayed source."""
    current = {row['episode_hash']: binding['source'] for (job, _), (binding, row, *_) in audit.native_rows.items()
               if job.startswith('learning/') and row['status'] == 'completed'}
    verified = []
    for row in ledger:
        key = row['episode_hash']
        source = current.get(key)
        if source is None:
            if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{64}', key):
                raise ValueError('Invalid archived diagnostic learning episode reference')
            relative = Path('learning') / (key + '.json')
            path = audit.root / 'native' / relative
            if not path.is_file():
                path = audit.root.parent / relative
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != key:
                raise ValueError('Diagnostic learning archive does not match its committed hash')
            ep = json.loads(raw)
            if (ep['phase'] != 'learning' or ep['environment'] != 'alfworld' or ep['error']
                    or not ep['native_reward_verified'] or not ep['memory_hook']['committed']
                    or any(ep[k] != row[k] for k in ('phase', 'task_id', 'family', 'score'))):
                raise ValueError('Diagnostic learning record differs from its native episode')
            source = ep['program_hash']
        verified.append(dict(row, program_hash=source))
    return verified


def _diagnosis_facts(base, records=None, review=None):
    from .roles import _score_view
    from .coevolution_roles import _learning_counts
    from .v5_role_facts import build_facts

    evidence = dict(base)
    if records is not None:
        evidence.update({f'primary.{slot}': _score_view(row) for slot, row in records.items()})
        if review is not None:
            evidence['fixed.primary_review'] = review
    learning = [row for key, row in evidence.items() if key.startswith('learning.')]
    panels = {'learning': _learning_counts(learning)}
    panels.update({key: _learning_counts(row['evaluation']) for key, row in evidence.items()
                   if key.startswith('primary.') and 'evaluation' in row})
    phase = 'primary_diagnosis' if records is None else 'paired_diagnosis'
    facts = build_facts(phase, digest(evidence), panels, learning)
    return facts, digest(dict(evidence, development_evidence=facts))


def _diagnosis(audit, name, observation, policy, outcome, expected_facts=None):
    audit._job_binding(name, [observation, digest(policy)])
    wire = _wire(audit, name, "diagnose", outcome)
    if wire:
        body, decoded, h = wire
        audit.check(h == digest(policy), f"Wrong Reviewer policy on wire: {name}")
        if expected_facts is not None:
            facts, source_hash = expected_facts
            audit.check(digest(body['evidence'].get('development_evidence')) == digest(facts)
                        and body.get('evidence_source_hash') == source_hash
                        and (not outcome["ok"] or outcome["value"].get("raw_evidence_hash") == source_hash),
                        "Diagnostic fact table differs from executing-program receipts: " + name)
        if outcome["ok"]:
            findings = _review_findings(decoded, body["evidence"])
            result = outcome["value"]
            audit.check(result.get("checked_facts") == findings.get("checked_facts")
                        and result["findings"] == findings["findings"] and result["evidence_hash"] == _displayed_hash(body),
                        f"Diagnosis differs from cited model output: {name}")
        return body.get("evidence_source_hash", digest(body["evidence"]))


def _audit_reflections(audit, start, state, shared, reviewer_view, components):
    event = state["history"][-1]
    groups = event.get("proposal_groups", {})
    recorded = event.get("duplicate_reflections", {})
    expected_phases = {"primary", *({"meta"} if any(k in groups for k in ("O", "N")) else set())}
    audit.check(set(recorded) == expected_phases, "Missing or extra duplicate reflection stage")
    for phase in sorted(expected_phases):
        prefixes = ("P",) if phase == "primary" else ("O", "N")
        subset = {k: groups[k] for k in prefixes if k in groups}
        branches = {}
        if phase == "meta":
            for prefix, label in (("O", "old"), ("N", "new")):
                packet = audit.load("H_meta_" + label + ".json")
                if prefix in subset and packet:
                    branches["meta.diagnosis." + prefix] = packet["pre"]["diagnosis"]
        reasons, facts = v5_roles.reflection_evidence(
            phase, subset, start["history"], shared, audit.load(phase + "_results.json"),
            event.get("meta_review") if phase == "meta" else None, reviewer_view, branches)
        receipt = audit.load("duplicate_reflections/" + phase + ".json")
        if not audit.check(receipt is not None and receipt == recorded.get(phase),
                           "Duplicate reflection stage differs from committed record: " + phase):
            continue
        audit.check(receipt["reasons"] == reasons and receipt["facts_hash"] == digest(facts),
                    "Duplicate reflection trigger or evidence differs from source groups")
        expected_roles = set(components) if reasons else set()
        existing = {p.name for p in (audit.batch / "jobs/duplicate_reflections" / phase).glob("*")}
        audit.check(set(receipt["roles"]) == expected_roles == existing, "Missing or unexpected mandatory reflection")
        for role in expected_roles & receipt["roles"].keys():
            policy = (start if phase == "primary" else state)[role]
            saved = receipt["roles"][role]
            stem = f"duplicate_reflections/{phase}/{role}"
            previous = None
            dirs = sorted((audit.batch / "jobs" / stem).iterdir(), key=lambda p: int(p.name))
            for n, directory in enumerate(dirs):
                job = f"{stem}/{n}"
                audit.check(directory.name == str(n), "Nonconsecutive reflection correction")
                audit._job_binding(job, [digest(policy), digest(facts), previous])
                rec = audit.outcome(job)
                if rec is None:
                    audit.check(False, "Unresolved mandatory role reflection")
                    continue
                wire = _wire(audit, job, role + "_reflect", rec)
                if wire:
                    body, answer, h = wire
                    wanted = dict(public_evidence=facts, current_strategy=policy)
                    if previous:
                        wanted["prior_format_error"] = previous
                    audit.check(body == wanted and h == digest(policy), "Reflection policy or wire facts changed")
                if rec["ok"]:
                    checked = v5_roles.validate_reflection(rec["value"], facts)
                    audit.check(n == len(dirs)-1 and saved == dict(job=job, response=checked, policy_hash=digest(policy)),
                                "Successful mandatory reflection differs from its sealed role result")
                    if wire:
                        audit.check(v5_roles.validate_reflection(answer, facts) == checked,
                                    "Reflection differs from model response")
                else:
                    previous = rec["error"]
                    audit.check(n < len(dirs)-1, "Missing corrected mandatory reflection")
            audit.check(bool(dirs), "Missing durable mandatory reflection job")
    return recorded.get("primary")


def verify_components(audit, start, mother, state, aggregate, revision, shared):
    arm = start["arm"]
    components = ARM_COMPONENTS[arm]
    event = state["history"][-1]
    audit.check(state["arm"] == event["arm"] == arm and not event["forced_pair"], "Changed or forced experimental arm")
    if audit.real:
        runtime = json.loads((audit.root / "runtime.json").read_text())
        audit.check(runtime["arm"] == arm, "Runtime differs from registered arm")
    prior = previous_result(start["history"]) if start["history"] else None
    for packet in (audit.load("H_pre.json"), shared):
        displayed = packet.get("pre", packet)
        if audit.load("registration.json")["protocol"] in STORAGE_EVOLUTION_PROTOCOLS:
            audit.check(displayed.get("family_storage") == v5_roles.family_storage_evidence(mother["memory"])
                        and "pre.family_storage" in packet["evidence_ids"],
                        "Public family capacity differs from sealed storage")
        audit.check(displayed.get("prior_optimizer_result") == prior and
                    (("pre.prior_optimizer_result" in packet["evidence_ids"]) == (prior is not None)),
                    "Previous optimizer evidence differs from the preceding committed event")
    if audit.real and runtime.get("inquiry_mode"):
        from . import v5_inquiry
        ledger = state["ledger"]
        size = len(audit.load("registration.json")["panels"]["learning"])
        mode = runtime["inquiry_mode"]
        expected = v5_inquiry.learning_cases(ledger[-size:], mother["memory"]) if "evidence" in mode else {}
        updated = {}
        if "recheck" in mode:
            expected[v5_inquiry.STREAK_ID] = v5_inquiry.recheck_receipt(start["history"], ledger, size)
            updated[v5_inquiry.STREAK_ID] = v5_inquiry.recheck_receipt(
                start["history"], ledger, size, event["proposal_groups"]["P"])
        public_pre = audit.load("H_pre.json")
        audit.check(public_pre.get("inquiry") == shared["pre"].get("inquiry") == expected
                    and shared.get("inquiry") == updated
                    and set(expected) <= set(public_pre["evidence_ids"]) & set(shared["evidence_ids"]),
                    "Shared inquiry differs from the sealed native evidence or plan history")
    pre = audit.outcome("pre_review")
    diagnostic_base = None
    if getattr(audit, 'development_facts', False):
        from . import v5_inquiry
        from .roles import Roles
        ledger = _diagnostic_learning(audit, state["ledger"])
        diagnostic_base = Roles._diagnosis_evidence(mother["framework"], mother["memory"], ledger)
        mode = runtime.get("inquiry_mode", ())
        size = len(audit.load("registration.json")["panels"]["learning"])
        if "evidence" in mode:
            diagnostic_base.update(v5_inquiry.learning_cases(ledger[-size:], mother["memory"]))
        if "recheck" in mode:
            diagnostic_base[v5_inquiry.STREAK_ID] = v5_inquiry.recheck_receipt(start["history"], ledger, size)
    _diagnosis(audit, "pre_review", digest(mother), start["reviewer"], pre,
               _diagnosis_facts(diagnostic_base) if diagnostic_base is not None else None)
    audit.check(pre and pre["ok"] and audit.load("H_pre.json")["diagnosis"] == pre["value"]
                and shared["pre"]["diagnosis"] == pre["value"], "Primary and old branch must use the deployed diagnosis")
    jobroot = audit.batch / "jobs"
    decision_dirs = {p.name for p in (jobroot/"self_decisions").glob("*")}
    audit.check(decision_dirs == set(components), "Arm requested the wrong component decisions")
    reviewer_evidence = audit.load("reviewer_self_evidence.json")
    reflection_view = reviewer_evidence
    if audit.real and "reviewer_evidence" in runtime.get("software", {}):
        audit.check((reviewer_evidence is not None) == ("reviewer" in components),
                    "Reviewer self-audit evidence missing or requested in the wrong arm")
    if reviewer_evidence is not None and audit.real:
        from .reviewer_evidence import build_reviewer_evidence, load_diagnosis_view
        view = load_diagnosis_view(audit.root / "roles", pre["value"])
        expected = build_reviewer_evidence(shared, state["ledger"], audit.load("primary_results.json"),
                                           start["history"], diagnosis_view=view)
        audit.check(expected == reviewer_evidence, "Reviewer self-audit facts differ from the sealed source")
        # The live reflection lists witness IDs in the builder's order. The
        # on-disk JSON sorts the witness mapping keys but preserves that list.
        reflection_view = expected

    v5 = audit.load("registration.json")["protocol"] in V5_PROTOCOLS
    primary_reflection = _audit_reflections(audit, start, state, shared, reflection_view, components) if v5 else None
    decisions = {}
    for role in components:
        job = "self_decisions/" + role
        rec = audit.outcome(job)
        packet = reviewer_evidence if role == "reviewer" and reviewer_evidence is not None else shared
        packet = v5_roles.decision_packet(packet, primary_reflection, role)
        audit._job_binding(job, [digest(start[role]), digest(packet)])
        decisions[role] = rec["value"] if rec and rec["ok"] else None
        host_target = getattr(audit, 'role_output_contract', None) == ROLE_OUTPUT_CONTRACT
        body = {"current_strategy": start[role], "public_evidence": packet}
        wire = _self_role_wire(audit, job, "reviewer_decide" if role == "reviewer" else "decide",
                               rec, [digest(start[role]), digest(packet)], body)
        if wire:
            _, decoded, _ = wire
            if rec["ok"]:
                from .coevolution_roles import seal_role_decision
                try:
                    sealed = seal_role_decision(role, packet, decoded, host_target=host_target)
                except ContractError as exc:
                    audit.check(False, f"Invalid sealed self-decision: {role}: {exc}")
                else:
                    audit.check(sealed == rec["value"], f"Model and self-decision differ: {role}")
    triggers = [r for r, value in decisions.items() if value and value["should_update"]]
    if aggregate:
        audit.check(aggregate["component_decisions"] == decisions and aggregate["arm"] == arm
                    and aggregate["target_components"] == [TARGETS[r] for r in triggers]
                    and aggregate["should_update"] == bool(triggers), "Combined trigger differs from role decisions")
    else:
        audit.check(any(value is None for value in decisions.values()), "Valid role decision discarded")
    changed = {r: start[r] for r in TARGETS}
    revised_dirs = {p.name for p in (jobroot/"self_revisions").glob("*")}
    if revision:
        audit.check(revised_dirs == set(triggers), "Unrequested or missing component revision")
    else:
        audit.check(not revised_dirs or event["status"] == "meta_incomplete", "Untracked component revisions")
    for role in revised_dirs & set(TARGETS):
        job = "self_revisions/" + role
        rec = audit.outcome(job)
        detailed = role == "reviewer" and reviewer_evidence is not None
        packet = reviewer_evidence if detailed else shared
        packet = v5_roles.decision_packet(packet, primary_reflection, role)
        request = [digest(start[role]), digest(packet)]
        expected_body = {"current_strategy": start[role], "public_evidence": packet}
        if detailed or (role == "evolver" and v5):
            request.append(digest(decisions[role]))
            expected_body["self_decision"] = decisions[role]
        audit._job_binding(job, request)
        wire = _self_role_wire(audit, job, "reviewer_revise" if role == "reviewer" else "revise",
                               rec, request, expected_body)
        if wire:
            _, decoded, _ = wire
            if rec["ok"]:
                value = rec["value"]
                actual = {"prompt": value["prompt"]} if role == "reviewer" else value["propose"]
                if "development_evidence" in packet:
                    from .v5_role_facts import revision_payload
                    current = start[role] if audit.role_output_contract == ROLE_OUTPUT_CONTRACT else None
                    decoded = revision_payload(role, decoded, current=current)
                audit.check(decoded == actual, f"Model and revised policy differ: {role}")
        if rec and rec["ok"]:
            changed[role] = rec["value"]
            audit.check(changed[role] != start[role], f"Unchanged revision: {role}")
    if getattr(audit, "role_output_contract", None) is not None:
        eligible = {f"self_decisions/{r}" for r in components} | {f"self_revisions/{r}" for r in revised_dirs}
        first_jobs = {p.parent.relative_to(jobroot / "role_outputs").as_posix()
                      for p in (jobroot / "role_outputs").rglob("result.json")}
        audit.check(first_jobs == eligible, "Unregistered or missing original self-role outputs")
        repairs = {p.parent.relative_to(jobroot / "role_corrections").as_posix()
                   for p in (jobroot / "role_corrections").rglob("result.json")}
        permitted = {"/".join(reversed(path.split("/"))) for path in eligible}
        audit.check(repairs <= permitted and len(repairs) == len({p.split("/")[0] for p in repairs}),
                    "Unregistered self-role correction or multiple corrections for one role")
    if revision and revision["ok"]:
        audit.check(revision["value"] == changed, "Paired revision differs from its component receipts")
    bindings = audit.load("paired_diagnoses.json")
    if event["status"] == "paired_complete":
        audit.check(bindings is not None, "Missing paired diagnostic bindings")
    if bindings or event["status"] == "invalid_paired_diagnosis":
        primary = audit.load("primary_results.json")
        entries = audit.report.get("panel_sampling", {}).get("primary", {}).get("entries", [])
        records = _review_records(primary, entries, "primary", digest(mother), mother["learning_cutoff"])
        obs = [digest(mother), digest(records), digest(shared["review"])]
        expected_paired_facts = None
        if diagnostic_base is not None:
            from .v5_groups import PRIMARY_SKIP_REASON
            reviewed = None if shared["review"].get("status") == PRIMARY_SKIP_REASON else shared["review"]
            expected_paired_facts = _diagnosis_facts(diagnostic_base, records, reviewed)
        same = start["reviewer"] == changed["reviewer"]
        seen, rejected = [], False
        for label, policies, filename in (("O", start, "H_meta_old.json"), ("N", changed, "H_meta_new.json")):
            job = "paired_diagnoses/O" if label == "O" or same else "paired_diagnoses/N"
            outcome = audit.outcome(job)
            if not outcome:
                break
            raw_hash = _diagnosis(audit, job, obs, policies["reviewer"], outcome, expected_paired_facts)
            if not outcome["ok"]:
                rejected = outcome.get("error_kind") == "review_output"
                break
            diagnosis = outcome["value"]
            # Witness indexing on the wire references full raw receipts by hash.
            # Compare both representations across arms in their own namespaces.
            seen.append((raw_hash, diagnosis["raw_evidence_hash"], diagnosis.get("evidence_hash")))
            packet = audit.load(filename)
            audit.check(packet and packet["pre"]["diagnosis"] == diagnosis and packet["diagnosis_phase"] == "post_primary"
                        and all(packet[k] == shared[k] for k in ("retained", "review", "evidence_ids"))
                        and packet["pre"]["history"] == shared["pre"]["history"], "Paired branch lost its own diagnostic findings")
            if bindings:
                audit.check(bindings["observation"] == obs and bindings["branches"][label] == dict(
                    reviewer_hash=digest(policies["reviewer"]), evolver_hash=digest(policies["evolver"]),
                    diagnosis_job=job, diagnosis_hash=digest(diagnosis), packet_hash=digest(packet)),
                    "Wrong paired optimizer receipt: " + label)
        if event["status"] == "paired_complete":
            audit.check(len(seen) == 2 and seen[0] == seen[1], "Paired Reviewers did not receive the same raw observations")
        if event["status"] == "invalid_paired_diagnosis":
            audit.check(rejected, "Rejected paired diagnosis lacks its format rejection")
    expected = changed if event.get("adopted") else start
    audit.check(all(state[r] == expected[r] for r in TARGETS)
                and event["selected_reviewer_hash"] == digest(state["reviewer"])
                and event["selected_optimizer_hash"] == digest({r: state[r] for r in TARGETS}),
                "Deployed policies differ from independent revisions and paired scores")
    proposed = policy_versions(changed) if revision and revision["ok"] else None
    audit.check(event["optimizer_versions"] == dict(starting=policy_versions(start), proposed=proposed,
                                                    deployed=policy_versions(state)),
                "Incorrect policy version history for the next round")
    audit.report["self_decision"] = dict(arm=arm, eligible_roles=list(components), triggered_roles=triggers)
