"""Variable proposal groups and score-based selection for the v5 tournament."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .panel import STORAGE_EVOLUTION_PROTOCOLS, V51_REPAIR_LIMIT
from .terminal_write import check_terminal_write
from .workflow import ContractError, REPAIRS, SLOTS, _choose, _draft_seed, _seed, digest


def candidate_repair_limit(protocol):
    return V51_REPAIR_LIMIT if protocol in STORAGE_EVOLUTION_PROTOCOLS else REPAIRS


def source_groups(rows, parent_source):
    """Classify exact source identity before any replay, probe, or scoring."""
    unique, parent_copies, sibling_copies, invalid = {}, [], {}, []
    for slot, row in rows.items():
        source = row["source"]
        if not row["valid"]:
            invalid.append(slot)
        elif source == parent_source:
            parent_copies.append(slot)
        elif source in unique:
            sibling_copies[slot] = unique[source]
        else:
            unique[source] = slot
    return dict(submitted=len(rows), unique_new=len(unique), parent_copies=parent_copies,
                sibling_copies=sibling_copies, invalid=invalid)


PRIMARY_SKIP_REASON = "skipped_no_new_mechanism"
STRICT_SELECTION_RULE = "v5.4_strict_improvement"


def has_new_mechanism(records):
    parent = records["parent"]["source"]
    return any(row["valid"] and row["source"] != parent for row in records.values())


def execution_summary(records, tasks, *, skipped=False):
    """Count billed native panels separately from distinct proposals before the budget probe."""
    common = [k for k in ("parent", "retained") if k in records]
    baselines = {records[k]["source"] for k in common}
    panel_slots, evaluated_as, rejected = {}, {}, {}
    new_scored = set()
    proposals = [prefix + str(i) for prefix in ("P", "O", "N") for i in range(1, SLOTS + 1)
                 if prefix + str(i) in records]
    for name in [*common, *proposals]:
        row = records[name]
        if row.get("success_count") is None:
            if not skipped or not row["valid"]:
                rejected[name] = row.get("error")
            continue
        key = row["eval_key"]
        evaluated_as[name] = panel_slots.setdefault(key, name)
        if row["source"] not in baselines:
            new_scored.add(row["source"])
    return dict(physical_panels=len(panel_slots), native_task_instances=len(panel_slots) * len(tasks),
                unique_new_scored=len(new_scored), evaluated_as=evaluated_as, rejected=rejected,
                **({"status": PRIMARY_SKIP_REASON} if skipped else {}))


def mechanism_winner(records, slots, baselines, *, retain_parent_on_tie=False, strict=False):
    """Rank by score and break ties using the registered memory preference."""
    baseline_sources = {records[name]["source"] for name in baselines}
    priority = [name for name in slots if records[name].get("source") not in baseline_sources]
    seen = set()
    # Baselines are supplied as S_t, A_keep. In v5.4 A_keep is the incumbent
    # at the meta stage, even when it is an alias for the original S_t.
    common = []
    for name in (reversed(baselines) if strict else baselines):
        if records[name]["source"] not in seen:
            common.append(name)
            seen.add(records[name]["source"])
    order = [*common, *priority] if strict or retain_parent_on_tie else [*priority, *reversed(common)]
    return _choose(order, records)


def meta_memory_winner(records, *, retain_parent_on_tie=False, strict=False):
    """Deploy the best observed memory, independently of an optimizer policy comparison."""
    slots = [name for prefix in ("O", "N") for index in range(1, SLOTS + 1)
             if (name := prefix + str(index)) in records]
    return mechanism_winner(records, slots, ["parent", "retained"],
                            retain_parent_on_tie=retain_parent_on_tie, strict=strict)


def memory_selection(records, chosen, baselines, *, skipped=False, retain_parent_on_tie=False, strict=False):
    if skipped:
        return dict(selected="parent", baseline="parent", score=None, baseline_score=None,
                    delta=None, reason=PRIMARY_SKIP_REASON)
    baseline = mechanism_winner(records, [], baselines, retain_parent_on_tie=retain_parent_on_tie, strict=strict)
    row, common = records[chosen], records[baseline]
    delta = row["success_count"] - common["success_count"]
    if row["source"] == common["source"]:
        reason = "retain_baseline"
    elif delta == 0:
        reason = "tie_prefer_new"
    else:
        reason = "new_higher"
    return dict(selected=chosen, baseline=baseline, score=row["success_count"],
                baseline_score=common["success_count"], delta=delta, reason=reason)


def proposal_group(batch, prefix, policy, packet, phase, *, slot_workers=1):
    """Bill each actual proposal, reuse the first source supplied by the plan,
    and allow at most one alternate on an exact-source collision.
    """
    branch = _Group(batch, prefix, policy, packet, phase)
    from .panel import STORAGE_EVOLUTION_PROTOCOLS
    if getattr(batch, "protocol", None) in STORAGE_EVOLUTION_PROTOCOLS:
        batch.group_inputs[prefix] = (policy, packet)
    plan, failures = branch.plan()
    rows = {}
    summary = dict(status="invalid_plan", plan_errors=len(failures), hypotheses=[], retain_reason=None, retry=None)
    if plan is not None:
        summary.update(status="submitted" if plan["hypotheses"] else "retained",
                       retain_reason=plan["retain_reason"], hypotheses=plan["hypotheses"])
        def run_slot(item):
            index, hypothesis = item
            name = prefix + str(index + 1)
            first = index == 0
            return name, branch.slot(
                name, index, hypothesis, seed_source=plan["source"] if first else None,
                spent=len(failures) if first else 0,
            )

        items = list(enumerate(plan["hypotheses"]))
        workers = min(slot_workers, len(items))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                rows = dict(executor.map(run_slot, items))
        else:
            rows = dict(map(run_slot, items))
    summary["initial"] = source_groups(rows, batch.original)
    batch.j.seal("groups/" + prefix + "/initial", rows)
    duplicates = set(summary["initial"]["parent_copies"]) | set(summary["initial"]["sibling_copies"])
    alternate = plan.get("alternative") if plan is not None else None
    if duplicates and alternate and alternate not in plan["hypotheses"]:
        name = next(slot for slot in rows if slot in duplicates)
        old = rows[name]
        index = old["slot_index"] - 1
        duplicate_of = summary["initial"]["sibling_copies"].get(name, "parent")
        reason = dict(slot=name, duplicate_of=duplicate_of, source_hash=old["source_hash"])
        rows[name] = branch.slot(name, index, alternate, duplicate=reason, spent=old["syntax_repairs"])
        source = rows[name]["source"]
        still_duplicate = source is not None and (
            source == batch.original or any(row["source"] == source for slot, row in rows.items() if slot != name))
        summary["retry"] = {**reason, "hypothesis": alternate, "still_duplicate": still_duplicate}
    summary["final"] = source_groups(rows, batch.original)
    for name, row in rows.items():
        batch.j.seal("slots/" + name, row)
    batch.j.seal("groups/" + prefix + "/summary", summary)
    batch.group_summaries[prefix] = summary
    return rows


class _Group:
    def __init__(self, batch, prefix, policy, packet, phase):
        self.batch, self.prefix, self.policy, self.packet, self.phase = batch, prefix, policy, packet, phase
        self.repair_limit = candidate_repair_limit(getattr(batch, 'protocol', None))
        self.policy_hash, self.public_hash = digest(policy), digest(packet)
        self.stream = "primary" if phase == "primary" else "paired"

    def check_binding(self, response):
        if (response.get("loaded_evolver_hash") != self.policy_hash
                or response.get("public_hash") != self.public_hash):
            raise ValueError("Proposal used a different Evolver or public evidence")

    def plan(self):
        batch = self.batch
        slot_seed = _seed(batch.seed, self.stream, 0)
        previous = error = None
        failures = []
        for n in range(self.repair_limit + 1):
            seed = _draft_seed(slot_seed, n)
            request = [self.policy_hash, self.public_hash, batch.mother_hash, seed, digest(previous), error]
            def call():
                value = batch.api.plan_group(deepcopy(self.policy), batch.original, deepcopy(self.packet),
                                             seed, previous=previous, error=error)
                self.check_binding(value)
                proposals = value.get("hypotheses")
                if not isinstance(proposals, list) or len(proposals) > SLOTS:
                    raise ContractError("A group must supply zero to three hypotheses")
                if proposals and (not isinstance(value.get("source"), str) or not value["source"].strip()):
                    raise ContractError("A nonempty plan requires its first source")
                if not proposals and (value.get("source") is not None or not value.get("retain_reason")):
                    raise ContractError("An empty plan must explicitly retain the parent")
                return value
            try:
                value = batch.j.job(f"plans/{self.prefix}/{n}", request, call)
            except ContractError as exc:
                previous, error = exc.draft, str(exc)
                failures.append(error)
            else:
                return value, failures
        return None, failures

    def slot(self, name, index, hypothesis, *, seed_source=None, duplicate=None, spent=0):
        batch = self.batch
        seed = _seed(batch.seed, self.stream, index)
        slot = dict(slot=name, phase=self.phase, slot_index=index + 1, seed=seed,
                    parent_snapshot_hash=batch.mother_hash, parent_framework_hash=digest(batch.original),
                    learning_cutoff=len(batch.ledger), source_memory_hash=digest(batch.memory),
                    requested_evolver_hash=self.policy_hash, proposal_context_hash=self.public_hash,
                    hypothesis=deepcopy(hypothesis), duplicate=duplicate)
        attempts = []
        previous = error = source = None
        run = "alternate" if duplicate is not None else "initial"
        round_seed = _seed(seed, "duplicate_retry") if duplicate is not None else seed
        for n in range(self.repair_limit - spent + 1):
            # The first source provided with a repaired plan has already been
            # generated using that repair's draw. Never charge it twice.
            draw = _draft_seed(round_seed, n + spent)
            req = dict(**slot, draft=n, draft_seed=draw, previous_hash=digest(previous), error=error)
            def generate():
                if n == 0 and seed_source is not None:
                    return dict(source=seed_source, loaded_evolver_hash=self.policy_hash,
                                public_hash=self.public_hash, from_plan=self.prefix)
                value = batch.api.propose_hypothesis(deepcopy(self.policy), batch.original, deepcopy(self.packet),
                                                     draw, previous, error, index, deepcopy(hypothesis),
                                                     duplicate=deepcopy(duplicate))
                self.check_binding(value)
                if not isinstance(value.get("source"), str) or not value["source"].strip():
                    raise ContractError("Candidate response did not contain source text")
                return value
            key = f"{name}/{run}/{n}"
            try:
                result = batch.j.job("proposals/" + key, req, generate)
                previous = result["source"]
                try:
                    def check():
                        result = batch.api.check(previous)
                        check_terminal_write(previous, hypothesis, self.packet)
                        return result
                    batch.j.job("checks/" + key, [digest(previous), batch.mother_hash], check)
                except ContractError as exc:
                    error = str(exc)
                else:
                    error = None
                    source = previous
            except ContractError as exc:
                previous, error = exc.draft, str(exc)
            attempts.append(dict(index=n, seed=draw, source=previous, error=error))
            if source is not None:
                break
        return dict(**slot, valid=source is not None, source=source, error=error, drafts=attempts,
                    loaded_evolver_hash=self.policy_hash, source_hash=digest(source) if source is not None else None,
                    syntax_repairs=spent + len(attempts) - 1)
