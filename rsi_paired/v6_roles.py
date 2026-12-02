"""Generate qualified v6 offspring and stage the surviving optimizer's next proposal."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

from . import v5_inquiry, v5_role_facts, v5_roles, v5_self_role, v6_experience
from .coevolution_roles import _learning_counts, _slot, validate_reviewer
from .coevolution_workflow import ARM_COMPONENTS, policy_versions
from .reviewer_evidence import _claim_witnesses, load_diagnosis_view
from .roles import _visible_row, storage_repair_feedback
from .v5_groups import proposal_group, source_groups
from .v5_preparation import prepare_unique
from .v51_resource_repair import repair_storage_candidates
from .v6_reflections import collect_round_reflections
from .workflow import ContractError, ReviewOutputError, _check_policy, _read, digest


PREFIXES = {'old': 'O', 'pending': 'N'}


def _concurrent(function, items, workers):
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            return list(pool.map(function, items))
    return list(map(function, items))


def _score_panel(mechanisms, parent=None):
    """Keep every measured family denominator and one actual native sample per mechanism."""
    tasks = None
    observations, counts, statuses, paired = {}, {}, {}, {}
    control = mechanisms.get(parent)
    for key, rows in mechanisms.items():
        order = [(row['task_id'], row['family']) for row in rows]
        if tasks is None:
            tasks = order
        elif order != tasks:
            raise ValueError('Round feedback contains unpaired native task orders')
        counts[key] = _learning_counts([r for r in rows if r['score'] is not None])
        statuses[key], paired[key] = {}, {}
        samples = []
        for index, row in enumerate(rows):
            family, status = row['family'], row['status']
            tally = statuses[key].setdefault(family, {})
            tally[status] = tally.get(status, 0) + 1
            delta = None
            if control is not None and row['score'] is not None and control[index]['score'] is not None:
                delta = row['score'] - control[index]['score']
                cell = paired[key].setdefault(family, dict(wins=0, losses=0, ties=0))
                cell['wins' if delta > 0 else 'losses' if delta < 0 else 'ties'] += 1
            evidence = row.get('evidence', {})
            transitions = evidence.get('review_witness', {}).get('transitions', [])
            if transitions or row.get('candidate_error'):
                samples.append(((bool(delta), status != 'completed', row['score'] == 0, index), row, transitions))
        if samples:
            _, row, transitions = max(samples, key=lambda sample: sample[0])
            item = {k: row[k] for k in ('task_id', 'family', 'score', 'episode_hash', 'candidate_error') if k in row}
            if transitions:
                transition = next((t for t in transitions if t.get('delivery')), transitions[0])
                item['transition'] = {k: transition[k] for k in ('step', 'action', 'feedback') if k in transition}
                delivery = transition.get('delivery', {})
                if delivery:
                    item['actor_delivery'] = {k: delivery[k] for k in ('request_hash', 'packed_entries', 'excerpt') if k in delivery}
            observations[key] = item
    return dict(task_count=len(tasks or []), ordered_tasks_hash=digest(tasks or []), family_scores=counts,
                statuses=statuses, paired_vs_parent=paired if control is not None else {}, observations=observations)


def _feedback_view(feedback):
    """The full per-task stream remains in feedback.json, bound by its digest."""
    names = {key: '/'.join(reg['labels']) for key, reg in feedback['mechanisms'].items()}
    if len(set(names.values())) != len(names):
        raise ValueError('Feedback assigns the same slot labels to different mechanisms')
    parent = names[feedback['shortlist']['parent']]
    return dict(feedback_hash=digest(feedback), mechanisms={name: feedback['mechanisms'][key] for key, name in names.items()},
                screen=_score_panel({names[k]: rows for k, rows in feedback['screen'].items()}, parent),
                confirm=_score_panel({names[k]: rows for k, rows in feedback['confirm'].items()}, parent),
                shortlist=feedback['shortlist'], decision=feedback['decision'],
                retained_branch=feedback['retained_branch'])


def _diagnostic_samples(rows, program_hash):
    # One witnessed failure and success for each family running this mother. Keep
    # the most recent within each class. A null bootstrap reward never enters the
    # binary mixed-review table; its exact failure is retained in deployed.outcomes.
    strata = {}
    for row in rows:
        if row['program_hash'] == program_hash and row['score'] in (0, 1):
            key = row['family'], row['score']
            witnessed = bool(row.get('evidence', {}).get('review_witness', {}).get('transitions'))
            if key not in strata or witnessed >= strata[key][0]:
                strata[key] = witnessed, row
    return [value[1] for key, value in sorted(strata.items())]


def _proposal_receipts(rows):
    receipts = {}
    for name, row in rows.items():
        item = {k: row[k] for k in ('hypothesis', 'valid', 'source_hash', 'syntax_repairs', 'duplicate', 'error')}
        if row.get('resource_repair'):
            item['resource_repair'] = storage_repair_feedback(row['resource_repair'])
        receipts[name] = item
    return receipts


class _Preparation:
    def __init__(self, native, api):
        self.native, self.api = native, api
        self.pool = getattr(api, 'candidate_pool', None)
        self.candidate_workers = api.candidate_workers if self.pool is not None else 1

    def prepare_isolated(self, stage, path, args):
        if self.pool is not None:
            return self.api.prepare_v6_isolated(stage, path, args)
        if stage == 'preparation':
            return self.native.prepare(*args, job=path)
        if stage == 'preflight':
            return self.native.preflight(*args, job=path)
        raise ValueError('Unknown qualification stage')


class V6Roles:
    def __init__(self, api, native=None):
        if native is None:
            from .v6_native import V6Native
            native = getattr(api.native, 'v6', None) or V6Native(api.native, api.native.learning_archive)
        self.api = api
        self.native = native

    def _diagnosis(self, journal, prefix, opening, reviewer, public):
        policy_hash = digest(reviewer)
        binding = [opening, policy_hash]
        def call(correction):
            return self.api._diagnose_policy(deepcopy(reviewer), deepcopy(public), correction=correction)
        try:
            return journal.job('diagnoses/' + prefix, binding, lambda: call(None))
        except ReviewOutputError as first:
            correction = dict(error=v5_self_role.correction_reason(str(first)), previous_response=first.draft)
        try:
            return journal.job('diagnosis_corrections/' + prefix, [binding, correction], lambda: call(correction))
        except ReviewOutputError as second:
            return dict(status='invalid_diagnosis', reviewer_policy_hash=policy_hash, findings=[],
                        evidence_hash=second.draft['displayed_evidence_hash'],
                        errors=[correction, dict(error=v5_self_role.correction_reason(str(second)),
                                                 previous_response=second.draft)])

    def generate_groups(self, journal, *, roles_by_branch, mother_source, mother_memory, evidence, seed, ledger):
        if set(roles_by_branch) not in ({'old'}, {'old', 'pending'}):
            raise ValueError('The incumbent proposes in every round, optionally paired with a pending role bundle')
        self.api.seed = seed
        mother_hash = digest([mother_source, mother_memory, ledger])
        batch = SimpleNamespace(j=journal, api=self.api, protocol=self.api.protocol, seed=seed, original=mother_source,
                                memory=mother_memory, ledger=ledger, mother_hash=mother_hash,
                                group_summaries={}, group_inputs={}, branch_storage_repair=True)
        verified = self.native.verified_learning_evidence(ledger)
        history = evidence['history']
        recent_history = [{k: event[k] for k in ('round', 'decision', 'confirmed_tasks', 'feedback_hash')
                           if k in event} for event in history[-4:]]
        public = self.api._diagnosis_evidence(mother_source, mother_memory, [])
        samples = _diagnostic_samples(verified, public['parent.memory']['program_hash'])
        sample_ids = {row['task_id'] for row in samples}
        for index, row in enumerate(verified):
            if row['task_id'] in sample_ids:
                public[f'learning.{index}'] = dict(_visible_row(row), program_hash=row['program_hash'])
        public['diagnostic_sampling'] = ('The learning examples below sample the current source. They retain one '
                                         'witnessed success and failure per family when available, preferring '
                                         'the most recent. deployed.outcomes summarizes the full published ledger.')
        public['deployed.history'] = recent_history
        # Include all published outcomes. Reward/rollback information remains visible
        # when a different deployed source produced the earlier trajectories.
        public['deployed.outcomes'] = _score_panel({'published': verified})
        inquiry = v5_inquiry.learning_cases(verified[-self.api.inquiry_round_size:], mother_memory)
        experiences = v6_experience.select(evidence.get('experience_rounds', []), history, mother_source,
                                           public['deployed.outcomes']['family_scores']['published'], self.api.tokens)
        inquiry.update(experiences)
        public.update(inquiry)
        inquiry['deployed.outcomes'] = public['deployed.outcomes']
        if evidence.get('feedback') is not None:
            inquiry['previous.round_feedback'] = _feedback_view(evidence['feedback'])
            public['previous.round_feedback'] = inquiry['previous.round_feedback']
        opening = dict(mother_hash=mother_hash, evidence_hash=digest(evidence), common_observation_hash=digest(public),
                       learning_cutoff=len(ledger), seed=seed)
        journal.seal('proposal_mother', opening)
        counts = public['deployed.outcomes']['family_scores']['published']
        facts = v5_role_facts.build_facts('round_open', opening, {'learning': counts}, verified)
        common = dict(phase='primary', parent_snapshot_hash=mother_hash, family_storage=v5_roles.family_storage_evidence(mother_memory),
                      history=recent_history, inquiry=inquiry, development_evidence=facts,
                      **{'mixed.family_outcomes': {'learning': counts}})
        # The compact table counts every scored outcome. Selected cases carry
        # source-bound observations. Both branches get exactly these same values.
        common['recent_learning'] = public['deployed.outcomes']
        common['evidence_ids'] = ['pre.diagnosis', 'pre.history', 'pre.recent_learning', 'pre.family_storage',
                                  'mixed.family_outcomes', *inquiry]
        branches, diagnoses, pending_groups = {}, {}, {}
        displayed = None
        for label, prefix in PREFIXES.items():
            if label not in roles_by_branch:
                continue
            bundle = roles_by_branch[label]
            reviewer, evolver = bundle['reviewer'], bundle['evolver']
            reviewer_hash = digest(reviewer)
            if reviewer_hash not in diagnoses:
                diagnosis = self._diagnosis(journal, prefix, opening, reviewer, public)
                if diagnosis['reviewer_policy_hash'] != reviewer_hash:
                    raise ValueError('Diagnosis did not load its registered Reviewer')
                view = load_diagnosis_view(self.api.root, diagnosis) if diagnosis['findings'] else {}
                claims = [dict(id=f'c{i}', judgment=row['judgment'], observation=row['observation'],
                               evidence_ids=row['evidence_ids'], witness_refs=[], sampled_context_refs=[])
                          for i, row in enumerate(diagnosis['findings'], 1)]
                witnesses = _claim_witnesses(claims, view, verified)
                diagnoses[reviewer_hash] = (diagnosis, claims, witnesses)
            diagnosis, claims, witnesses = diagnoses[reviewer_hash]
            if displayed is not None and diagnosis['evidence_hash'] != displayed:
                raise ValueError('Paired Reviewers saw different public evidence')
            displayed = diagnosis['evidence_hash']
            packet = dict(common, diagnosis=diagnosis)
            journal.seal('proposal_packets/' + prefix, packet)
            if diagnosis.get('status') == 'invalid_diagnosis':
                empty = source_groups({}, mother_source)
                summary = dict(status='invalid_diagnosis', hypotheses=[], retain_reason=None, retry=None,
                               initial=empty, final=empty)
                journal.seal('groups/' + prefix + '/summary', summary)
                batch.group_summaries[prefix] = summary
            else:
                pending_groups[label] = (prefix, evolver, packet)
            branches[label] = dict(policies=policy_versions(bundle), diagnosis=diagnosis, claims=claims,
                                   witnesses=witnesses, packet_hash=digest(packet))

        workers = getattr(self.api, 'candidate_workers', 1)
        slot_workers = max(1, workers // max(1, len(pending_groups)))

        def propose_group(label):
            prefix, evolver, packet = pending_groups[label]
            return label, proposal_group(batch, prefix, evolver, packet, 'meta', slot_workers=slot_workers)

        generated = dict(_concurrent(propose_group, list(pending_groups), workers))
        raw = {label: generated.get(label, {}) for label in branches}
        for label, branch in branches.items():
            branch['group'] = batch.group_summaries[PREFIXES[label]]
        records = {name: row for group in raw.values() for name, row in group.items()}
        prepared = {}
        adapter = _Preparation(self.native, self.api)
        def qualify(rows):
            prepare_unique(adapter, journal, prepared, rows, mother_source, mother_hash, mother_memory, ledger)
        qualify(records)
        repair_storage_candidates(batch, records, 'meta', qualify)
        groups = {}
        for label, slots in raw.items():
            results = {name: records[name] for name in slots}
            branches[label]['slots'] = _proposal_receipts(results)
            groups[label] = {name: dict(row, prepared_memory=prepared[digest(row['source'])] if row['valid'] else None)
                             for name, row in results.items()}
        previous_groups = (evidence.get('feedback') or {}).get('proposal_groups', {})
        journal.seal('v6_proposals', dict(**opening, branches=branches, previous_groups=previous_groups))
        return groups

    def reflect_only(self, journal, *, arm, retained_roles, feedback, seed):
        opened = _read(journal.root / 'v6_proposals.json')
        retained = opened['branches'][feedback['retained_branch']]
        if retained['policies'] != policy_versions(retained_roles):
            raise ValueError('Duplicate reflection requires the actual surviving role bundle')
        self.api.seed = seed
        groups = {label: branch['group'] for label, branch in opened['branches'].items()}
        reasons = v5_roles.duplicate_reasons(groups, opened['previous_groups'])
        facts = None
        if reasons:
            view = _feedback_view(feedback)
            observations = {'proposal_groups': groups, 'pre.diagnosis': retained['diagnosis'],
                            'screen': view['screen'], 'confirm': view['confirm']}
            pre = _read(journal.root / 'proposal_packets' / (PREFIXES[feedback['retained_branch']] + '.json'))
            facts = dict(phase='round_end', reasons=reasons, required_group_citation='proposal_groups',
                         evidence_ids=list(observations), observations=observations,
                         development_evidence=pre['development_evidence'])
        return collect_round_reflections(journal, ARM_COMPONENTS[arm], retained_roles, facts, reasons)

    def revise_roles(self, journal, *, arm, retained_roles, feedback, seed):
        eligible = ARM_COMPONENTS[arm]
        reflection = self.reflect_only(journal, arm=arm, retained_roles=retained_roles, feedback=feedback, seed=seed)
        output = dict(pending=None, decisions={}, revisions={}, duplicate_reflections=reflection)
        if reflection.get('status') == 'reflection_invalid':
            journal.seal('next_role_proposal', output)
            return output
        opened = _read(journal.root / 'v6_proposals.json')
        retained = opened['branches'][feedback['retained_branch']]
        if retained['policies'] != policy_versions(retained_roles):
            raise ValueError('Self-revision requires the actual surviving role bundle')
        self.api.seed = seed
        view = _feedback_view(feedback)
        receipts = {label: {k: row[k] for k in ('group', 'slots', 'policies', 'diagnosis')}
                    for label, row in opened['branches'].items()}
        packet = dict(**view, proposal_groups=receipts,
                      evidence_ids=['screen', 'confirm', 'decision', 'shortlist', 'proposal_groups', 'retained_branch'])
        counts = {phase + '.' + key: values for phase in ('screen', 'confirm')
                  for key, values in view[phase]['family_scores'].items()}
        packet['development_evidence'] = v5_role_facts.build_facts('round_end', digest(feedback), counts, [])
        pre = _read(journal.root / 'proposal_packets' / (PREFIXES[feedback['retained_branch']] + '.json'))
        packet['diagnosis'] = pre['diagnosis']
        packet['evidence_ids'].append('pre.diagnosis')
        journal.seal('role_feedback', packet)
        updated = deepcopy(retained_roles)

        def consider(role):
            current = retained_roles[role]
            role_packet = packet
            if role == 'reviewer' and retained['claims']:
                role_packet = dict(packet, claims=retained['claims'], witnesses=retained['witnesses'])
            role_packet = v5_roles.decision_packet(role_packet, reflection, role)
            binding = [seed, digest(current), digest(role_packet)]
            try:
                choice = v5_self_role.role_job(journal, self.api, 'self_decisions', role, binding,
                    lambda error: self.api.decide_component(role, deepcopy(current), deepcopy(role_packet), prior_error=error))
            except ContractError as exc:
                return role, dict(status='invalid', error=str(exc)), None, None
            if not choice['should_update']:
                return role, choice, None, None

            def revise(error):
                result = self.api.revise_component(role, deepcopy(current), deepcopy(role_packet),
                                                   decision=deepcopy(choice), prior_error=error)
                if role == 'reviewer':
                    validate_reviewer(result)
                    if result == current:
                        raise ContractError('Reviewer edit did not change the current policy')
                else:
                    _check_policy(current, result)
                    # Validate the exact, complete opening packet independently of
                    # the post-screening data and facts used to author the edit.
                    for index in range(3):
                        for repairing in (False, True):
                            self.api._admit_instruction(result, dict(pre, role_phase='propose',
                                                                     proposal_slot=_slot(index)), repairing)
                return result
            try:
                policy = v5_self_role.role_job(journal, self.api, 'self_revisions', role,
                                                      [*binding, digest(choice)], revise)
            except ContractError as exc:
                return role, choice, dict(status='invalid', error=str(exc)), None
            return role, choice, dict(status='proposed', policy_hash=digest(policy)), policy

        workers = getattr(self.api, 'candidate_workers', 1)
        for role, decision, revision, policy in _concurrent(consider, eligible, workers):
            output['decisions'][role] = decision
            if revision is not None:
                output['revisions'][role] = revision
            if policy is not None:
                updated[role] = policy
        # As in v5, a rejected decision/edit cannot be replaced with a different
        # partially requested joint bundle. Both roles may decide to retain.
        invalid = any(item.get('status') == 'invalid' for group in ('decisions', 'revisions') for item in output[group].values())
        if not invalid and updated != retained_roles:
            output['pending'] = updated
        journal.seal('next_role_proposal', output)
        return output
