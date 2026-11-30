"""Independent Reviewer/Evolver self-revision layered on the native paired tournament."""
from copy import deepcopy

from . import v5_inquiry, v5_roles, v5_self_role
from .panel import STORAGE_EVOLUTION_PROTOCOLS
from .workflow import ContractError, RoleInputError, _Batch, _check_policy, _choose, _read, _review_records, digest


ARM_COMPONENTS = {"A": (), "B": ("reviewer",), "C": ("evolver",), "D": ("reviewer", "evolver")}
TARGETS = {"reviewer": "diagnose", "evolver": "propose"}


def check_state(state, adapter, force_pair):
    arm = state.get("arm")
    if arm not in ARM_COMPONENTS or getattr(adapter, "arm", arm) != arm:
        raise ValueError("The registered arm must match the deployed arm")
    if force_pair:
        raise ValueError("Co-evolution uses independent natural triggers only")
    if not isinstance(state.get("reviewer"), dict):
        raise ValueError("Missing deployed Reviewer policy")


def policy_versions(policies):
    return {role: digest(policies[role]) for role in TARGETS}


def previous_result(history):
    """The only previous optimizer receipt exposed alongside mechanism experiences."""
    event = history[-1]
    result = dict(round=len(history), arm=event["arm"], event_hash=digest(event), status=event["status"],
                policies=event["optimizer_versions"], adopted=event.get("adopted", False),
                old_offspring_count=event.get("old_offspring_count"), new_offspring_count=event.get("new_offspring_count"))
    if "duplicate_reflections" in event:
        result["duplicate_reflections"] = {
            phase: {role: {key: item["response"][key] for key in ("strategy_action", "next_strategy")}
                    for role, item in receipt["roles"].items()}
            for phase, receipt in event["duplicate_reflections"].items() if receipt["roles"]}
    return result


class CoevolutionBatch(_Batch):
    def __init__(self, *args):
        super().__init__(*args)
        self.j.seal("starting_state", self.state)
        self.reviewer = self.state["reviewer"]
        self.arm = self.state["arm"]
        self.reviewer_self_evidence = None
        self.duplicate_reflections = {}

    def _packet(self, name, packet):
        history = self.state["history"]
        if self.protocol in STORAGE_EVOLUTION_PROTOCOLS:
            if name == "H_pre":
                packet = dict(packet, family_storage=v5_roles.family_storage_evidence(self.memory))
            packet = dict(packet, evidence_ids=[*packet["evidence_ids"], "pre.family_storage"])
        if name == "H_pre" and history:
            packet = dict(packet, prior_optimizer_result=previous_result(history),
                          evidence_ids=[*packet["evidence_ids"], "pre.prior_optimizer_result"])
        elif packet.get("pre", {}).get("prior_optimizer_result") is not None:
            packet = dict(packet, evidence_ids=[*packet["evidence_ids"], "pre.prior_optimizer_result"])
        if getattr(self.api, "v5_enabled", False) and name != "H_pre":
            packet = dict(packet, proposal_groups={"P": self.group_summaries["P"]},
                          evidence_ids=[*packet["evidence_ids"], "primary.proposal_groups"])
        if getattr(self.api, 'inquiry_mode', ()):
            if name == "H_pre":
                inquiry = self.api.inquiry_evidence(self.ledger, history, self.memory)
                packet = dict(packet, inquiry=inquiry, evidence_ids=[*packet["evidence_ids"], *inquiry])
            else:
                inquiry = deepcopy(packet["pre"]["inquiry"])
                if "recheck" in self.api.inquiry_mode:
                    inquiry[v5_inquiry.STREAK_ID] = v5_inquiry.recheck_receipt(
                        history, self.ledger, self.api.inquiry_round_size, self.group_summaries["P"])
                # The cases are already in pre. Keep just the updated recheck receipt here.
                packet = dict(packet, inquiry={k: v for k, v in inquiry.items() if k == v5_inquiry.STREAK_ID},
                              evidence_ids=[*packet["evidence_ids"], *inquiry])
        shared = super()._packet(name, packet)
        if (name == "H_shared" and "reviewer" in ARM_COMPONENTS[self.arm]
                and getattr(self.api, "reviewer_self_audit", False)):
            from .reviewer_evidence import build_reviewer_evidence, load_diagnosis_view
            original_view = load_diagnosis_view(self.api.root, shared["pre"]["diagnosis"])
            primary = _read(self.j.root / "primary_results.json")
            self.reviewer_self_evidence = build_reviewer_evidence(
                shared, self.ledger, primary, history, diagnosis_view=original_view)
            self.j.seal("reviewer_self_evidence", self.reviewer_self_evidence)
        if name == "H_shared" and getattr(self.api, "v5_enabled", False):
            self._reflect_groups("primary", {"P": self.group_summaries["P"]}, self.state)
        return shared

    def _reflect_groups(self, phase, groups, policies, review=None):
        shared = _read(self.j.root / "H_shared.json")
        records = self.j.root / (phase + "_results.json")
        diagnoses = {}
        if phase == "meta":
            for prefix, label in (("O", "old"), ("N", "new")):
                packet = self.j.root / ("H_meta_" + label + ".json")
                if prefix in groups and packet.exists():
                    diagnoses["meta.diagnosis." + prefix] = _read(packet)["pre"]["diagnosis"]
        reasons, facts = v5_roles.reflection_evidence(
            phase, groups, self.state["history"], shared, _read(records) if records.exists() else None,
            review, self.reviewer_self_evidence, diagnoses)
        self.duplicate_reflections[phase] = v5_roles.collect_reflections(
            self.j, phase, ARM_COMPONENTS[self.arm], policies, facts, reasons)

    def _role_packet(self, role, shared):
        base = self.reviewer_self_evidence if role == "reviewer" and self.reviewer_self_evidence is not None else shared
        return v5_roles.decision_packet(base, self.duplicate_reflections.get("primary"), role)

    def _run_diagnosis(self, name, policy):
        return self.j.job(name, [self.mother_hash, digest(policy)], lambda: self.api.diagnose_with_policy(
            deepcopy(policy), self.original, deepcopy(self.memory), deepcopy(self.ledger), deepcopy(self.state["history"])))

    def _diagnosis(self):
        return self._run_diagnosis("pre_review", self.reviewer)

    def _propose(self, index, policy, packet, seed, previous, error):
        return self.api.propose_slot(deepcopy(policy), self.original, deepcopy(packet), seed, previous, error, index)

    def _role_job(self, kind, role, binding, callback):
        """Journal the effective result, first model output and any single shared correction separately."""
        job = f"{kind}/{role}"
        if getattr(self.api, "role_output_contract", None) != v5_self_role.ROLE_OUTPUT_CONTRACT:
            return self.j.job(job, binding, lambda: callback(None))

        def execute(error):
            try:
                return callback(error)
            except ContractError as exc:
                if getattr(self.api, "role_response_received", True) is False:
                    raise RoleInputError(str(exc), draft=exc.draft) from exc
                raise

        def run():
            first = "role_outputs/" + job
            try:
                return self.j.job(first, binding, lambda: execute(None))
            except RoleInputError:
                raise
            except ContractError as exc:
                if (kind == "self_revisions"
                        and (self.j.root / "jobs/role_corrections" / role / "self_decisions").exists()):
                    raise
                failure = _read(self.j.root / "jobs" / first / "result.json")["outcome"]
                reason = v5_self_role.correction_reason(str(exc))
                repair_binding = [job, binding, digest(failure), reason]
                return self.j.job(f"role_corrections/{role}/{kind}", repair_binding, lambda: execute(reason))

        return self.j.job(job, binding, run)

    def _decision(self, shared, attempt, prior_error):
        decisions = {}
        for role in ARM_COMPONENTS[self.arm]:
            policy = self.state[role]
            packet = self._role_packet(role, shared)
            def decide(error):
                kwargs = {"prior_error": error} if error is not None else {}
                value = self.api.decide_component(role, deepcopy(policy), deepcopy(packet), **kwargs)
                if not isinstance(value, dict) or type(value.get("should_update")) is not bool:
                    raise ContractError("Invalid component self-decision")
                targets = [TARGETS[role]] if value["should_update"] else []
                ids = value.get("evidence_ids")
                if (value.get("target_components") != targets or not isinstance(ids, list) or not ids
                        or not all(isinstance(i, str) and i in shared["evidence_ids"] for i in ids)
                        or not all(isinstance(value.get(k), str) and value[k].strip() for k in ("reason", "expected_effect"))):
                    raise ContractError("Unbound component self-decision")
                return value
            try:
                decisions[role] = self._role_job("self_decisions", role, [digest(policy), digest(packet)], decide)
            except ContractError:
                decisions[role] = None
        if any(value is None for value in decisions.values()):
            raise ContractError("An eligible role did not return a valid self-decision")
        targets = [role for role, value in decisions.items() if value and value["should_update"]]
        evidence_ids = sorted({i for value in decisions.values() if value for i in value["evidence_ids"]})
        return dict(should_update=bool(targets), reason="Independent registered role decisions",
                    expected_effect="Compare requested revisions under the paired gate",
                    target_components=[TARGETS[role] for role in targets], evidence_ids=evidence_ids or ["primary.selection"],
                    component_decisions=decisions, arm=self.arm)

    def _revision(self, shared, decision):
        updated = {role: self.state[role] for role in TARGETS}
        rejected = []
        for role in ARM_COMPONENTS[self.arm]:
            choice = decision["component_decisions"][role]
            if not choice or not choice["should_update"]:
                continue
            current = self.state[role]
            audited = role == "reviewer" and self.reviewer_self_evidence is not None
            packet = self._role_packet(role, shared)
            bind_choice = audited or (role == "evolver" and getattr(self.api, "v5_enabled", False))
            binding = [digest(current), digest(packet)]
            if bind_choice:
                binding.append(digest(choice))
            def revise(error):
                extra = {"decision": deepcopy(choice)} if bind_choice else {}
                if error is not None:
                    extra["prior_error"] = error
                result = self.api.revise_component(role, deepcopy(current), deepcopy(packet), **extra)
                if role == "evolver":
                    _check_policy(current, result)
                else:
                    from .coevolution_roles import validate_reviewer
                    validate_reviewer(result)
                    if result == current:
                        raise ContractError("Reviewer revision returned the same strategy")
                return result
            try:
                updated[role] = self._role_job("self_revisions", role, binding, revise)
            except ContractError:
                rejected.append(role)
        if rejected:
            raise ContractError("Rejected joint policy revision: " + ", ".join(rejected))
        return updated

    def _paired_proposals(self, new, shared, raw_shared, primary):
        # Each optimizer starts with the identical frozen parent, learning ledger
        # and scored primary records. No old Reviewer output substitutes for a
        # newly proposed diagnostic policy. The fixed post-review is public to both.
        entries = self.sampling.get("primary", {}).get("entries", [])
        records = _review_records(primary, entries, "primary", self.mother_hash, len(self.ledger))
        from .v5_groups import PRIMARY_SKIP_REASON
        primary_review = raw_shared["review"]
        observation = [self.mother_hash, digest(records), digest(primary_review)]
        if primary_review.get("status") == PRIMARY_SKIP_REASON:
            primary_review = None
        plans = (("O", self.reviewer, self.old), ("N", new["reviewer"], new["evolver"]))
        diagnoses, packets, bindings = {}, [], {}
        common_evidence = None
        for label, reviewer, evolver in plans:
            key = digest(reviewer)
            if key not in diagnoses:
                job = "paired_diagnoses/" + label
                diagnosis = self.j.job(job, [observation, key], lambda: self.api.diagnose_post_primary(
                    deepcopy(reviewer), self.original, deepcopy(self.memory), deepcopy(self.ledger),
                    deepcopy(self.state["history"]), deepcopy(records), primary_review=deepcopy(primary_review)))
                diagnoses[key] = (job, diagnosis)
            job, diagnosis = diagnoses[key]
            evidence = (diagnosis.get("raw_evidence_hash"), diagnosis.get("evidence_hash"))
            if not isinstance(evidence[0], str) or (common_evidence is not None and evidence != common_evidence):
                raise ValueError("Paired Reviewer diagnoses must use identical recorded evidence")
            common_evidence = evidence
            raw = deepcopy(raw_shared)
            raw["pre"]["diagnosis"] = diagnosis
            raw["diagnosis_phase"] = "post_primary"
            packet = self._packet("H_meta_old" if label == "O" else "H_meta_new", raw)
            bindings[label] = dict(reviewer_hash=key, evolver_hash=digest(evolver), diagnosis_job=job,
                                   diagnosis_hash=digest(diagnosis), packet_hash=digest(packet))
            packets.append((label, evolver, packet))
        self.j.seal("paired_diagnoses", dict(observation=observation, branches=bindings))
        return packets

    def _proposal_group(self, prefix, policy, packet, phase):
        if self.v5_enabled:
            from .v5_groups import proposal_group
            return proposal_group(self, prefix, policy, packet, phase)
        return super()._proposal_group(prefix, policy, packet, phase)

    def _primary_winner(self, primary):
        if self.v5_enabled:
            from .v5_groups import mechanism_winner
            return mechanism_winner(primary, [key for key in primary if key != "parent"], ["parent"],
                                    retain_parent_on_tie=self.retain_parent_on_memory_tie, strict=self.strict_selection)
        return super()._primary_winner(primary)

    def _select_pair(self, meta):
        if self.v5_enabled:
            return self._v5_pair(meta)

        old, new, _, _ = super()._select_pair(meta)
        scores = {}
        for label, prefix in (("old", "O"), ("new", "N")):
            names = [f"{prefix}{i}" for i in (1, 2, 3) if meta[f"{prefix}{i}"].get("success_count") is not None]
            best = _choose(names, meta) if names else None
            scores[label + "_offspring_best"] = best
            scores[label + "_offspring_count"] = meta[best]["success_count"] if best else None
        left, right = scores["old_offspring_count"], scores["new_offspring_count"]
        changed = left is not None and right is not None and right > left
        from .panel import COEVOLUTION_MIXED_10X60_PROTOCOL
        if self.protocol == COEVOLUTION_MIXED_10X60_PROTOCOL:
            from .coevolution_roles import paired_family_outcomes
            scores["paired_optimizer_family_outcomes"] = None
            if left is not None and right is not None:
                scores["paired_optimizer_family_outcomes"] = paired_family_outcomes(
                    meta[scores["old_offspring_best"]]["evaluation"], meta[scores["new_offspring_best"]]["evaluation"])
        return old, new, changed, scores

    def _v5_pair(self, meta):
        from .v5_groups import mechanism_winner
        from .coevolution_roles import paired_family_outcomes

        branch_winners = []
        scores = {}
        for label, prefix in (("old", "O"), ("new", "N")):
            slots = sorted(key for key in meta if key.startswith(prefix))
            valid = [key for key in slots if meta[key].get("success_count") is not None]
            branch_winners.append(mechanism_winner(meta, slots, ["parent", "retained"], strict=self.strict_selection))
            best = _choose(valid, meta) if valid else None
            if not self.strict_selection and self.group_summaries[prefix]["status"] == "retained":
                best = "parent"
            scores[label + "_offspring_best"] = best
            scores[label + "_offspring_count"] = meta[best]["success_count"] if best is not None else None
        left, right = scores["old_offspring_count"], scores["new_offspring_count"]
        comparable = left is not None and right is not None
        delta = right - left if comparable else None
        changed = comparable and (delta > 0 or (delta == 0 and not self.strict_selection))
        scores["role_score_delta"] = delta
        tie_reason = "tie_retain_old" if self.strict_selection else "tie_prefer_new"
        scores["role_selection_reason"] = ("no_comparison" if delta is None else tie_reason if delta == 0
                                          else "new_higher" if delta > 0 else "old_higher")
        scores["paired_optimizer_family_outcomes"] = None
        if comparable:
            old = meta[scores["old_offspring_best"]]["evaluation"]
            new = meta[scores["new_offspring_best"]]["evaluation"]
            if all("family" in row for row in old + new):
                scores["paired_optimizer_family_outcomes"] = paired_family_outcomes(old, new)
        return *branch_winners, changed, scores

    def _commit_new(self, new, changed):
        if changed:
            self.reviewer = new["reviewer"]
        return new["evolver"] if changed else self.old

    def _commit(self, name, winner, evolver, status, event):
        # Commit both policy versions in the same sealed receipt as the mechanism.
        deployed = {"reviewer": self.reviewer, "evolver": evolver}
        if getattr(self.api, "v5_enabled", False):
            groups = {k: group for k, group in self.group_summaries.items() if k in ("O", "N")}
            if groups:
                self._reflect_groups("meta", groups, deployed, event.get("meta_review"))
            event = dict(event, proposal_groups=deepcopy(self.group_summaries),
                         duplicate_reflections=deepcopy(self.duplicate_reflections))
        revision_path = self.j.root / "jobs/revision/result.json"
        revision = _read(revision_path)["outcome"] if revision_path.is_file() else None
        proposed = policy_versions(revision["value"]) if revision and revision["ok"] else None
        versions = dict(starting=policy_versions(self.state), proposed=proposed, deployed=policy_versions(deployed))
        self.state["reviewer"] = self.reviewer
        event = dict(event, selected_reviewer_hash=digest(self.reviewer), arm=self.arm,
                     selected_optimizer_hash=digest(deployed), optimizer_versions=versions)
        return super()._commit(name, winner, evolver, status, event)
