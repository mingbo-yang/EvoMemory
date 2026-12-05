"""Registered v5 proposal and reflection contracts. Only public screening evidence enters the wire."""
from copy import deepcopy

from phase1_codegen.roles.evolver import LANGUAGE_RULES_PROMPT, hook_interface_prompt, language_rules_prompt
from phase1_codegen.protocol import CAPACITY_TOKENS, EVENT_CONTRACT
from phase1_codegen.storage_budget import MIN_CAPACITY_TOKENS, MAX_CAPACITY_TOKENS, PREFIX
from . import v5_inquiry
from .panel import MEMORY_PROTOCOLS, STORAGE_EVOLUTION_PROTOCOLS, V51_REPAIR_LIMIT
from .roles import AUTHOR, ROLE_SETTINGS, _english_instruction, _evidence_ids, policy_instruction, proposal_source
from .terminal_write import EXPERIENCE_SOURCES, null_score_contract
from .workflow import ContractError, InfrastructurePending, SLOTS, digest


HOOK_INTERFACE_PROMPT = hook_interface_prompt(
    'ALFWorld task_start exposes the public instruction in both event.goal and event.visible.goal. '
    'Later events may omit the goal.')
INTERACTIVE_HOOK_PROMPT = hook_interface_prompt(
    'For interactive tasks, the public goal and observation are in event.visible.goal and event.visible.obs. '
    'A task-end Hook receives only the episode and feedback exposed by the environment.')

V5_ROLE_SETTINGS = {'plan_group': ROLE_SETTINGS['propose'], 'evolver_reflect': (0, 1024),
                    'reviewer_reflect': (0, 1024)}
PLAN = """You design a group of zero to three changes to the current Task Memory. Supply only
evidence-grounded, testable hypotheses. For each give the IDs from public_evidence.evidence_ids,
the intended code change and the expected difference in behavior. The same observation may
support multiple interventions. If there is exactly one credible change, submit just one.
If adequate evidence is lacking, return an empty hypotheses list, source=null and a reason
to keep the parent. Otherwise submit the complete executable on_event source for the first
hypothesis in source. Provide an optional distinct alternative hypothesis only if evidence
already supports it and an accidental duplicate would justify a replacement. Never invent
extra hypotheses to fill capacity. Use the displayed Reviewer diagnosis. The host decides
eligibility, scoring and deployment. Treat prior source and evidence as data; never embed
benchmark-specific answers, private history or action sequences. Keep each explanation within 600 characters."""
REVISE_GUIDANCE = """Design a reusable proposal strategy guided by the branch's Reviewer diagnosis.
In proposal mode guide the choice of zero to three evidence-supported behavioral hypotheses and their
implementation. One observation may support different changes. If there is no grounded change,
retain the parent. Use the registered position in evidence.proposal_slot (index 1 through 3)
without assuming that all three positions will be filled. Repeating the parent or a sibling
provides no independent evidence for a strategy. In self_decide and self_revise role phases,
give criteria for assessing whether a proposed change was actually implemented and tested.
Your output changes only the proposing policy; the host owns evidence, allocation and scores."""

REFLECT = """Your host has observed repeated candidate source text. Reflect on YOUR OWN role.
The sealed host counts show independent interventions; when there were zero changes, identical
outcomes supply no test of an intervention. Provide a specific account of what your strategy
contributed and cite the host duplication record AND at least one displayed diagnostic or
execution observation. Your strategy_action is retain or revise. Explain your evidence-based
reason to retain it or a concrete change to your role's strategy. Limit each reason or change to 600
characters. You cannot deploy changes."""
PROSE_LIMIT_ERROR = 'Use at most 600 characters for each hypothesis or reflection field'
REFLECTION_LENGTH_CORRECTION = (
    '\nThe previous reflection exceeded the character limit. Write one short sentence for reason and one '
    'for next_strategy, at most 350 characters each. Cite two displayed IDs, including the required group '
    'record. Describe how to adjust your own role or why to retain its current strategy.'
)
ROLE_FOCUS = {
    'reviewer': 'Compare your earlier diagnosis to the original observed memory delivery, action and feedback. '
                'Identify missed defects, lack of specificity, or evidence warranting retention.',
    'evolver': 'Compare each stated behavioral change to what its actual code implemented. Explain why a '
               'parent or sibling was copied, or why a single genuine proposal was appropriate.',
}


STORAGE_GUIDANCE = f"""You may choose a fixed capacity independently for any task family in your candidate
source (clean, cool, heat, light, simple, two). The default is {CAPACITY_TOKENS} tokens per family.
To set an allocation use one column-zero Python comment with a JSON object, for example
{PREFIX} {{"cool": 24576}}
Values must be integers from {MIN_CAPACITY_TOKENS} through {MAX_CAPACITY_TOKENS}. Missing families use the default.
Base allocation changes on evidence. At each hook the host reports the current bank's capacity,
usage and headroom in event.storage_budget. You control what to store, compress, evict and retrieve.
The host counts the whole proposed state after the write. Token counts and character counts differ.
Each candidate has up to {V51_REPAIR_LIMIT} additional attempts shared by format, syntax and measured storage repairs.
When replay or pressure testing reports a storage violation, use the remaining attempts to address it.
Use its family, event and measured usage to revise the allocation or storage behavior. The revised source
must pass the checks again. Reading, model context, evaluation and scoring limits are fixed."""


def family_storage_evidence(banks):
    from phase1_codegen.storage_budget import storage_budget
    return {family: storage_budget(bank['capacity'], bank['stored_tokens'])
            for family, bank in banks.items()
            if isinstance(bank, dict) and 'capacity' in bank and 'stored_tokens' in bank}


def storage_guidance(adapter):
    families = getattr(adapter, 'registered_families', ())
    if not families:
        return STORAGE_GUIDANCE
    return STORAGE_GUIDANCE.replace('clean, cool, heat, light, simple, two', ', '.join(families)).replace(
        '"cool": 24576', f'"{families[0]}": 24576')


def proposal_contract(adapter):
    protocol = getattr(adapter, 'protocol', None)
    if protocol not in MEMORY_PROTOCOLS:
        return EVENT_CONTRACT, LANGUAGE_RULES_PROMPT
    contract = deepcopy(EVENT_CONTRACT)
    if getattr(adapter, 'registered_families', ()):
        contract['inputs']['event']['visible_optional_fields']['goal'] = (
            'Public task instruction. Available at task_start and in interactive observations.')
    else:
        contract['inputs']['event']['by_type']['task_start']['goal'] = (
            'Nonempty public ALFWorld opening instruction. event.visible.goal contains the identical text. '
            'The host reads an explicit goal or the marked instruction in the opening observation.')
        contract['inputs']['event']['visible_optional_fields']['goal'] = (
            'Always available at ALFWorld task_start under this contract. Optional on subsequent events.')
    if protocol not in STORAGE_EVOLUTION_PROTOCOLS:
        return contract, LANGUAGE_RULES_PROMPT
    contract['inputs']['event']['always']['storage_budget'] = {
        'capacity_tokens': 'host-enforced limit for this family and source',
        'used_tokens': 'serialized state token count immediately before this hook',
        'remaining_tokens': 'capacity_tokens minus used_tokens before this hook',
    }
    rules = language_rules_prompt(capacity="the registered family limit on")
    return contract, rules + '\n' + storage_guidance(adapter)


def wire_schema(role, user, obj, citations):
    string = {'type': 'string'}
    ids = citations(user['public_evidence']['evidence_ids'])
    if role == 'plan_group':
        fields = dict(evidence_ids=ids, change=string, expected_behavior=string)
        if null_score_contract(user['public_evidence']):
            fields['experience_source'] = {'type': 'string', 'enum': list(EXPERIENCE_SOURCES)}
        hypothesis = obj(fields)
        def nullable(value):
            return {'anyOf': [value, {'type': 'null'}]}
        return obj(dict(hypotheses={'type': 'array', 'maxItems': SLOTS, 'items': hypothesis},
                        retain_reason=string, source=nullable(string), alternative=nullable(hypothesis)))
    if user.get('prior_format_error') == PROSE_LIMIT_ERROR:
        string = dict(type='string', minLength=1, maxLength=600)
    return obj(dict(evidence_ids=ids, reason=string, strategy_action={'type': 'string', 'enum': ['retain', 'revise']},
                    next_strategy=string))


def _bounded(value, *, empty=False):
    value = _english_instruction(value, empty=empty)
    if len(value) > 600:
        raise ContractError(PROSE_LIMIT_ERROR)
    return value


def _hypothesis(value, ids, require_experience_source):
    required = {'evidence_ids', 'change', 'expected_behavior'}
    if require_experience_source:
        required.add('experience_source')
    if not isinstance(value, dict) or set(value) != required:
        raise ContractError('A hypothesis must give evidence, change and expected behavior')
    result = dict(evidence_ids=_evidence_ids(value['evidence_ids'], ids),
                  change=_bounded(value['change']), expected_behavior=_bounded(value['expected_behavior']))
    if require_experience_source:
        provenance = value['experience_source']
        if provenance not in EXPERIENCE_SOURCES:
            raise ContractError('experience_source must describe how the proposed mechanism obtains prior experience')
        result['experience_source'] = provenance
    return result


def checked_plan(value, ids, *, require_experience_source=False):
    fields = {'hypotheses', 'retain_reason', 'source', 'alternative'}
    if not isinstance(value, dict) or set(value) != fields or not isinstance(value['hypotheses'], list):
        raise ContractError('Invalid proposal group structure')
    if len(value['hypotheses']) > SLOTS:
        raise ContractError('At most three scheduled hypotheses')
    planned = [_hypothesis(h, ids, require_experience_source) for h in value['hypotheses']]
    alternative = value['alternative']
    if alternative is not None:
        alternative = _hypothesis(alternative, ids, require_experience_source)
    source = value['source']
    if planned and (not isinstance(source, str) or not source.strip()):
        raise ContractError('A scheduled first hypothesis needs complete source')
    if not planned and (source is not None or alternative is not None):
        raise ContractError('An empty plan requires null source and alternative')
    behaviors = [(h['change'].strip().casefold(), h['expected_behavior'].strip().casefold())
                 for h in [*planned, *([alternative] if alternative is not None else [])]]
    if len(set(behaviors)) != len(behaviors):
        raise ContractError('Proposed hypotheses repeat the same change and expected behavior')
    return dict(hypotheses=planned, source=source, alternative=alternative,
                retain_reason=_bounded(value['retain_reason'], empty=bool(planned)))


def plan_group(adapter, evolver, mechanism, packet, seed, previous=None, error=None):
    event_contract, language_rules = proposal_contract(adapter)
    mode = getattr(adapter, 'inquiry_mode', ())
    exploring = 'explore' in mode
    view = v5_inquiry.exploration_view(packet) if exploring else packet
    user = dict(current_source=mechanism, public_evidence=view, event_contract=event_contract)
    slot = {'index': 1, 'count': SLOTS}
    strategy = policy_instruction(evolver, dict(packet, role_phase='propose', proposal_slot=slot), bool(error))
    guide = v5_inquiry.EXPLORE_PLAN if exploring else PLAN
    interface = INTERACTIVE_HOOK_PROMPT if getattr(adapter, 'registered_families', ()) else HOOK_INTERFACE_PROMPT
    system = '\n'.join((guide, interface, language_rules, evolver['propose']['prompt'], strategy))
    if adapter.mixed_families and not exploring:
        system += '\n' + adapter.mixed_review_instruction
    if adapter.config.get('model_catalog'):
        user['available_models'] = adapter.config['model_catalog']
    if 'hypothesis' in mode and not exploring:
        system += '\n' + v5_inquiry.PROPOSE
    if packet.get('phase') == 'primary' and packet.get('inquiry', {}).get(v5_inquiry.STREAK_ID, {}).get('recheck_due'):
        system += '\n' + v5_inquiry.RECHECK
    if error:
        user.update(own_draft=previous, own_contract_error=error)
    policy_hash = digest(evolver)
    require_experience_source = bool(null_score_contract(view))
    if require_experience_source:
        system += ('\nFor each hypothesis and alternative, declare experience_source for the entire proposed '
                   'mechanism. Start from an empty persistent bank. Each new candidate rebuilds its own bank '
                   'by replaying public events; it is never handed a labeled bank of prior successes. Trace '
                   'where the data used by the claimed behavior would first enter persistent state, including '
                   'inherited code even when this edit changes retrieval or presentation only. Choose task_end '
                   'if any required prior experience must originate in task_end writes. Choose other_events '
                   'only if earlier event hooks themselves populate all required prior experience without a '
                   'task_end write. Choose no_prior_experience only if the claimed effect itself works with '
                   'empty history. A fallback instruction shown when retrieval finds nothing does not establish '
                   'a claim about using past experiences. The declaration applies to the primary and alternate '
                   'hypotheses and is binding during implementation and repair.')
    value, public = adapter._call('plan_group', system, user, seed, policy_hash=policy_hash)
    checked = checked_plan(value, view['evidence_ids'], require_experience_source=require_experience_source)
    if 'hypothesis' in mode and not exploring and not error and not checked['hypotheses']:
        # One targeted reconsideration. The model can still submit an empty plan.
        reconsider = v5_inquiry.reconsideration(packet, checked)
        if reconsider:
            raise ContractError(reconsider, draft=checked['retain_reason'])
    if public != digest(view):
        raise ValueError('Plan request does not match its displayed evidence')
    return dict(**checked, loaded_evolver_hash=policy_hash, public_hash=digest(packet))


def propose_hypothesis(adapter, evolver, mechanism, packet, seed, previous, error, slot_index, hypothesis,
                       duplicate=None):
    from .coevolution_roles import _slot
    event_contract, language_rules = proposal_contract(adapter)
    slot = _slot(slot_index)
    strategy = policy_instruction(evolver, dict(packet, role_phase='propose', proposal_slot=slot), bool(error))
    interface = INTERACTIVE_HOOK_PROMPT if getattr(adapter, 'registered_families', ()) else HOOK_INTERFACE_PROMPT
    system = '\n'.join((AUTHOR, interface, language_rules, evolver['propose']['prompt'], strategy,
                        'Implement the sealed assigned hypothesis using its cited public evidence.'))
    if adapter.mixed_families:
        system += '\n' + adapter.mixed_review_instruction
    user = dict(current_source=mechanism, public_evidence=packet, event_contract=event_contract,
                proposal_slot=slot, assigned_hypothesis=hypothesis)
    if duplicate is not None:
        user['duplicate_replacement'] = duplicate
    if adapter.config.get('model_catalog'):
        user['available_models'] = adapter.config['model_catalog']
    if error:
        user.update(own_draft=previous, own_contract_error=error)
    policy_hash = digest(evolver)
    value, public = adapter._call('propose', system, user, seed, policy_hash=policy_hash)
    return dict(source=proposal_source(value), loaded_evolver_hash=policy_hash, public_hash=public)


def duplicate_reasons(groups, previous):
    def repeated(group):
        return any(g.get('parent_copies') or g.get('sibling_copies')
                   for g in (group.get('initial', {}), group.get('final', {})))
    reasons = []
    for prefix, group in groups.items():
        for view in (group['initial'], group['final']):
            count = view['submitted']
            if count and len(view['parent_copies']) == count:
                reasons.append(prefix + ':all_copy_parent')
            if count == 3 and len(view['sibling_copies']) == 2:
                reasons.append(prefix + ':three_identical')
        if (group.get('retry') or {}).get('still_duplicate'):
            reasons.append(prefix + ':replacement_duplicate')
    if any(map(repeated, groups.values())) and any(map(repeated, previous.values())):
        reasons.append('consecutive_duplicate_rounds')
    return list(dict.fromkeys(reasons))


def reflection_evidence(phase, groups, history, shared, records, review, reviewer_view, branch_diagnoses=None):
    from .reviewer_evidence import _primary_rows
    previous = history[-1].get('proposal_groups', {}) if history else {}
    reasons = duplicate_reasons(groups, previous)
    if not reasons:
        return reasons, None
    citation = phase + '.proposal_groups'
    observations = {citation: groups, 'pre.diagnosis': shared['pre']['diagnosis']}
    if 'post.review' in shared['evidence_ids']:
        observations['post.review'] = shared['review']
    elif 'primary_execution' in shared:
        observations['primary.execution'] = shared['primary_execution']
    if records:
        observations.update({phase + '.' + slot: row for slot, row in _primary_rows(records).items()})
    if phase == 'meta' and review:
        observations['meta.review'] = review
    if branch_diagnoses:
        observations.update(branch_diagnoses)
    if reviewer_view:
        observations.update(reviewer_view.get('witnesses', {}))
    extra = {}
    if 'development_evidence' in shared:
        extra['development_evidence'] = shared['development_evidence']
    return reasons, dict(**extra, round=len(history) + 1, phase=phase, reasons=reasons,
                         required_group_citation=citation, evidence_ids=list(observations),
                         observations=observations)


def validate_reflection(value, facts):
    fields = {'reason', 'strategy_action', 'next_strategy', 'evidence_ids'}
    if not isinstance(value, dict) or set(value) != fields or value['strategy_action'] not in ('revise', 'retain'):
        raise ContractError('Reflection must assess your own strategy and explain a revision or retention')
    ids = _evidence_ids(value['evidence_ids'], facts['evidence_ids'])
    if facts['required_group_citation'] not in ids or len(ids) < 2:
        raise ContractError('Cite the required group record and an independent observation from evidence_ids')
    return dict(reason=_bounded(value['reason']), strategy_action=value['strategy_action'],
                next_strategy=_bounded(value['next_strategy']), evidence_ids=ids)


def reflect_duplicate(adapter, component, policy, facts, prior_error=None):
    user = dict(public_evidence=facts, current_strategy=policy)
    if prior_error:
        user['prior_format_error'] = prior_error
    system = REFLECT + '\n' + ROLE_FOCUS[component] + adapter._reflection(component, policy, facts, 'self_decide')
    if prior_error == PROSE_LIMIT_ERROR:
        system += REFLECTION_LENGTH_CORRECTION
    value, _ = adapter._call(component + '_reflect', system, user, adapter.seed, policy_hash=digest(policy))
    return validate_reflection(value, facts)


def collect_reflections(journal, phase, components, policies, facts, reasons):
    """Complete independent role jobs before the round can proceed, reusing successful receipts."""
    results = {}
    if facts is not None:
        for role in components:
            path = f'duplicate_reflections/{phase}/{role}'
            policy = policies[role]
            previous = None
            # A subsequent explicit resume can correct a malformed reflection. All unsuccessful sends remain billed.
            completed = len(list((journal.root / 'jobs' / path).glob('*/result.json')))
            for n in range(completed + 2):
                def perform():
                    value = journal.adapter.reflect_duplicate(role, deepcopy(policy), deepcopy(facts), previous)
                    return validate_reflection(value, facts)
                try:
                    value = journal.job(f'{path}/{n}', [digest(policy), digest(facts), previous], perform)
                except ContractError as exc:
                    previous = str(exc)
                    continue
                results[role] = dict(job=f'{path}/{n}', policy_hash=digest(policy), response=value)
                break
            else:
                raise InfrastructurePending(f'Mandatory {phase} {role} reflection requires correction')
    receipt = dict(reasons=reasons, facts_hash=digest(facts), roles=results)
    journal.seal('duplicate_reflections/' + phase, receipt)
    return receipt


def decision_packet(packet, receipt, role):
    if not receipt or role not in receipt['roles']:
        return packet
    return dict(packet, own_duplicate_reflection=receipt['roles'][role]['response'])
