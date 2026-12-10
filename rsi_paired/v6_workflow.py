"""Registered, two-gate evolution with promotion of a single native confirmation branch."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import v6_independent
from .panel import save_registration
from .v6_experience import round_experience
from .workflow import _Journal, _lock, _public_episode, _read, _seed, _validate_score, digest

IMPLEMENTATION_VERSION = 'evomemory-v6.1'

def _key(source, memory):
    return digest([source, memory])


def shortlist(parent, groups, scores, seed):
    """Select with a branch-neutral, preregistered tie order before opening confirmation."""
    def best(keys):
        return min(keys, key=lambda key: (-scores[key], digest([seed, 'tie', key]))) if keys else None

    winners = {name: best(keys) for name, keys in groups.items()}
    champion = best(set(winners.values()) - {None})
    challenger = champion if champion and scores[champion] >= scores[parent] else None
    compare = bool(winners.get('old') and winners.get('pending'))
    required = [parent]
    if challenger:
        required.append(challenger)
    if compare:
        required.extend(winners.values())
    return dict(parent=parent, challenger=challenger, champions=winners, compare_roles=compare,
                confirm=list(dict.fromkeys(required)))


def choose(locked, scores):
    if set(scores) != set(locked['confirm']):
        raise ValueError('Confirmation did not cover exactly the locked mechanisms')
    parent, challenger = locked['parent'], locked['challenger']
    selected = challenger if challenger and scores[challenger] > scores[parent] else parent
    winners = locked['champions']
    adopt = locked['compare_roles'] and scores[winners['pending']] > scores[winners['old']]
    return dict(selected=selected, retained_branch='pending' if adopt else 'old',
                role_result=('adopted' if adopt else 'retained') if locked['compare_roles'] else 'no_comparison')


def _review_plan(batch, manifest, index, locked, decision, confirmed, sources, start):
    policy = manifest['independent_review']
    used = start.get('review_blocks_used', 0)
    if policy.get('rule') == v6_independent.MARGIN_RULE:
        return v6_independent.plan_margin_review(locked, _scores(confirmed), policy['blocks'], used, index)
    return v6_independent.plan_review(batch, locked['parent'], decision['selected'], confirmed, sources,
                                      policy['blocks'], used)


def _candidate_inputs(parent, state, generated):
    inputs = {parent: (state['mechanism'], state['memory'])}
    groups = {}
    labels = {parent: ['parent']}
    for branch, records in generated.items():
        keys = []
        for slot, record in records.items():
            if not record['valid'] or record['source'] == state['mechanism']:
                continue
            source, memory = record['source'], record['prepared_memory']
            key = _key(source, memory)
            inputs[key] = (source, memory)
            labels.setdefault(key, []).append(slot)
            if key not in keys:
                keys.append(key)
        groups[branch] = keys
    mechanisms = {key: dict(source_hash=digest(source), pre_memory_hash=digest(memory), labels=labels[key])
                  for key, (source, memory) in inputs.items()}
    return inputs, groups, mechanisms


def _seeds(seed, stage, tasks):
    return [_seed(seed, stage, task['id']) for task in tasks]


def _evaluate(journal, native, stage, keys, inputs, tasks, seed):
    seeds = _seeds(seed, stage, tasks)
    api = journal.adapter
    pool = getattr(api, 'candidate_pool', None)

    def run(key):
        source, memory = inputs[key]
        binding = dict(stage=stage, mechanism=key, tasks=digest(tasks), seeds=seeds, evaluator=api.fingerprint)
        job_name = f'{stage}/{key}'

        def evaluate(path):
            if pool is None:
                return native.evaluate(source, memory, tasks, seeds, job=path, stage=stage)
            if len(keys) < api.candidate_workers:
                return native.evaluate(source, memory, tasks, seeds, job=path, stage=stage, family_pool=pool)
            from .runner import _v6_evaluate_candidate
            return pool.submit(_v6_evaluate_candidate, path, source, memory, tasks, seeds, stage).result()

        outcome = journal.job(job_name, binding, evaluate, isolated=True)
        native.verify_branch(outcome, job=journal.root / 'jobs' / job_name / 'private', source=source,
                             memory=memory, tasks=tasks, seeds=seeds, stage=stage)
        for row, task in zip(outcome['rows'], tasks, strict=True):
            _validate_score(row, task, classified=True)
        return key, outcome

    if not keys:
        return {}
    if pool is None or len(keys) == 1:
        return dict(run(key) for key in keys)
    with ThreadPoolExecutor(max_workers=min(api.candidate_workers, len(keys))) as readers:
        return dict(readers.map(run, keys))


def _scores(results):
    return {key: sum(row['score'] for row in value['rows']) for key, value in results.items()}


def _public(results):
    return {key: [_public_episode(row, for_review=True) for row in value['rows']] for key, value in results.items()}


def _policies(state):
    return {role: state[role] for role in ('reviewer', 'evolver')}


def evolve_round(stage, manifest, arm, index, start, prior_feedback, api, native, roles, *, experience_rounds=()):
    """Only the committed result is a starting checkpoint. Intermediate writes are restartable jobs."""
    stage = Path(stage)
    seed = _seed(manifest['seed'], 'v6', index)
    journal = _Journal(stage / 'batch', api, 2)
    journal.seal('round_input', dict(arm=arm, round=index + 1, manifest_hash=digest(manifest),
                                    state_hash=digest(start), feedback_hash=digest(prior_feedback)))
    state = dict(start)
    if index == 0:
        tasks = manifest['bootstrap']
        seeds = _seeds(seed, 'bootstrap', tasks)
        boot = journal.job('bootstrap', [api.fingerprint, state['mechanism'], tasks, seeds],
                           lambda path: native.boot(state['mechanism'], tasks, seeds, job=path), isolated=True)
        ledger = native.publish(boot, job=journal.root / 'jobs/bootstrap/private')
        state.update(memory=boot['memory'], ledger=ledger)
    batch = manifest['rounds'][index]
    parent = _key(state['mechanism'], state['memory'])
    old = _policies(state)
    branches = {'old': old}
    if state.get('pending'):
        pending = state['pending']
        if pending['effective_round'] != index + 1 or pending['base_hash'] != digest(old):
            raise ValueError('Pending roles no longer match the base combination or evaluation round')
        branches['pending'] = pending['roles']
    evidence = dict(history=state['history'], feedback=prior_feedback, experience_rounds=experience_rounds,
                    evidence_ids=['history', 'feedback'])
    generated = roles.generate_groups(journal, roles_by_branch=branches, mother_source=state['mechanism'],
                                      mother_memory=state['memory'], evidence=evidence, seed=seed, ledger=state['ledger'])
    if set(generated) != set(branches) or any(len(group) > 3 for group in generated.values()):
        raise ValueError('Candidate groups differ from the registered branches or quota')
    inputs, groups, mechanisms = _candidate_inputs(parent, state, generated)
    screened = _evaluate(journal, native, 'screen', list(inputs) if len(inputs) > 1 else [], inputs,
                         batch['screen'], seed)
    screen_scores = _scores(screened)
    locked = shortlist(parent, groups, screen_scores, seed)
    journal.seal('shortlist', dict(**locked, scores=screen_scores, mechanisms=mechanisms,
                                  screen_tasks_hash=digest(batch['screen'])))
    confirmed = _evaluate(journal, native, 'revalidation', locked['confirm'], inputs, batch['confirm'], seed)
    confirm_scores = _scores(confirmed)
    decision = choose(locked, confirm_scores)
    review_receipt = None
    if 'independent_review' in manifest:
        blocks = manifest['independent_review']['blocks']
        sources = {key: value[0] for key, value in inputs.items()}
        plan = _review_plan(journal.root, manifest, index, locked, decision, confirmed, sources, start)
        journal.seal('independent_plan', plan)
        checked = {}
        if plan['block'] is not None:
            checked = _evaluate(journal, native, 'independent', [plan['parent'], plan['provisional']],
                                inputs, blocks[plan['block']], _seed(manifest['seed'], 'review-block', plan['block']))
        review_scores = _scores(checked)
        selected = v6_independent.resolve(plan, review_scores)
        review_receipt = dict(plan_hash=digest(plan), scores=review_scores, selected=selected)
        journal.seal('independent_result', review_receipt)
        decision = dict(decision, selected=selected)
    journal.seal('decision', dict(**decision, scores=confirm_scores, locked_hash=digest(locked)))
    selected = decision['selected']
    selected_branch = confirmed[selected]
    additions = native.publish(selected_branch, job=journal.root / 'jobs/revalidation' / selected / 'private')
    if [row['task_id'] for row in additions] != [t['id'] for t in batch['confirm']]:
        raise ValueError('Selected branch did not publish the complete confirmation stream')
    retained = branches[decision['retained_branch']]
    feedback = dict(round=index + 1, evidence_ids=['screen', 'confirm', 'decision'], mechanisms=mechanisms,
                    screen=_public(screened), confirm=_public(confirmed), retained_branch=decision['retained_branch'],
                    decision=decision, shortlist=locked)
    if review_receipt is not None:
        from .v62_behavior import record_behavior
        feedback['candidate_behavior'] = record_behavior(journal, inputs, screened, parent)
    proposals = journal.root / 'v6_proposals.json'
    if proposals.exists():
        feedback['proposal_groups'] = {b: row['group'] for b, row in _read(proposals)['branches'].items()}
    journal.seal('feedback', feedback)
    pending = None
    if index + 1 < len(manifest['rounds']):
        revision = roles.revise_roles(journal, arm=arm, retained_roles=retained, feedback=feedback, seed=seed)
        journal.seal('role_revision', revision)
        if revision['pending'] is not None and revision['pending'] != retained:
            pending = dict(base_hash=digest(retained), roles=revision['pending'], effective_round=index + 2,
                           revision_hash=digest(revision))
    else:
        roles.reflect_only(journal, arm=arm, retained_roles=retained, feedback=feedback, seed=seed)
    entry = dict(round=index + 1, decision=decision, screen_scores=screen_scores, confirm_scores=confirm_scores,
                 parent=parent, confirmed_tasks=len(additions), feedback_hash=digest(feedback))
    new = dict(arm=arm, mechanism=inputs[selected][0], memory=selected_branch['memory'], **retained,
               ledger=state['ledger'] + additions, history=state['history'] + [entry], pending=pending)
    if review_receipt is not None:
        new['review_blocks_used'] = plan['used_before'] + int(plan['block'] is not None)
    journal.seal('commit', dict(state=new, state_hash=digest(new), selected_branch_hash=digest(selected_branch)))
    return new


def audit_scoring(stage, manifest, index):
    """Verify every physical scored branch, its original task order and its published scores offline."""
    from .v6_native import verify_saved_branch
    batch = stage / 'batch'
    locked = _read(batch / 'shortlist.json')
    decision = _read(batch / 'decision.json')
    feedback = _read(batch / 'feedback.json')
    fingerprint = _read(stage / 'runtime.json')['native_fingerprint']
    native_root = stage / 'native'
    seed = _seed(manifest['seed'], 'v6', index)
    block = manifest['rounds'][index]
    screened = set(locked['mechanisms']) if len(locked['mechanisms']) > 1 else set()
    gates = [('screen', 'screen', locked['scores'], screened),
             ('revalidation', 'confirm', decision['scores'], set(locked['confirm']))]
    for phase, field, scores, expected in gates:
        paths = {path.parent.name: path for path in (batch/'jobs'/phase).glob('*/result.json')}
        if set(paths) != expected or set(scores) != expected or set(feedback[field]) != expected:
            raise ValueError('Scoring jobs differ from the registered candidates or shortlist')
        tasks = block[field]
        seeds = _seeds(seed, phase, tasks)
        for key, path in paths.items():
            job = _read(path)
            outcome = job['outcome']
            if not outcome['ok'] or digest(outcome) != job['outcome_hash']:
                raise ValueError('Scored job has an invalid result')
            branch = outcome['value']
            verify_saved_branch(branch, job=path.parent/'private', native_root=native_root,
                                fingerprint=fingerprint, tasks=tasks, seeds=seeds, stage=phase, mechanism_key=key)
            if (scores[key] != sum(row['score'] for row in branch['rows'])
                    or feedback[field][key] != [_public_episode(row, for_review=True) for row in branch['rows']]):
                raise ValueError('Score or public feedback differs from its native trajectory')
    if index == 0:
        path = batch/'jobs/bootstrap'
        job = _read(path/'result.json')
        if not job['outcome']['ok'] or digest(job['outcome']) != job['outcome_hash']:
            raise ValueError('Bootstrap job has an invalid result')
        tasks = manifest['bootstrap']
        verify_saved_branch(job['outcome']['value'], job=path/'private', native_root=native_root,
                            fingerprint=fingerprint, tasks=tasks, seeds=_seeds(seed, 'bootstrap', tasks), stage='boot')


def _audit_independent(batch, manifest, index, locked, decision, start, state):
    from .v6_native import verify_saved_branch
    parent, child = locked['parent'], decision['selected']
    policy = manifest['independent_review']
    blocks = policy['blocks']
    margin_policy = policy.get('rule') == v6_independent.MARGIN_RULE
    if margin_policy:
        child = locked['challenger'] or parent
    sources = {parent: start['mechanism']}
    if child != parent:
        slot = locked['mechanisms'][child]['labels'][0]
        from .v6_experience import _source
        sources[child] = _source(batch, slot, locked['mechanisms'][child]['source_hash'])
    keys = list(sources)
    if any(digest(sources[key]) != locked['mechanisms'][key]['source_hash'] for key in keys):
        raise ValueError('Independent review source differs from locked mechanism')
    original = batch/'jobs/revalidation'
    confirmed = {k: _read(original/k/'result.json')['outcome']['value'] for k in keys}
    plan = _review_plan(batch, manifest, index, locked, decision, confirmed, sources, start)
    scheduled = plan['block'] is not None
    if (_read(batch/'independent_plan.json') != plan
            or state['review_blocks_used'] != plan['used_before'] + int(scheduled)):
        raise ValueError('Independent review trigger or cumulative block count changed')
    jobs = batch/'jobs/independent'
    expected = set(keys) if scheduled else set()
    if {p.parent.name for p in jobs.glob('*/result.json')} != expected:
        raise ValueError('Independent review evaluated an unregistered pair')
    scores = {}
    if scheduled:
        tasks = blocks[plan['block']]
        seeds = _seeds(_seed(manifest['seed'], 'review-block', plan['block']), 'independent', tasks)
        fingerprint = _read(batch.parent/'runtime.json')['native_fingerprint']
        for key in keys:
            trial = jobs/key
            job = _read(trial/'result.json')
            if not job['outcome']['ok'] or digest(job['outcome']) != job['outcome_hash']:
                raise ValueError('Independent review result failed integrity check')
            branch = job['outcome']['value']
            verify_saved_branch(branch, job=trial/'private', native_root=batch.parent/'native',
                                fingerprint=fingerprint, tasks=tasks, seeds=seeds,
                                stage='independent', mechanism_key=key, source=sources[key])
            before = _read(original/key/'private/branch-request.json')
            fresh = _read(trial/'private/branch-request.json')
            if any(before[field] != fresh[field] for field in (
                    'mechanism_key', 'program_hash', 'initial', 'learning_prefix', 'native')):
                raise ValueError('Independent review used different inputs from original confirmation')
            scores[key] = sum(row['score'] for row in branch['rows'])
    selected = v6_independent.resolve(plan, scores)
    if _read(batch/'independent_result.json') != dict(plan_hash=digest(plan), scores=scores, selected=selected):
        raise ValueError('Independent review decision differs from its paired native scores')
    return dict(decision, selected=selected)


def _bound_selected(batch, manifest, index, commit, start):
    locked = _read(batch / 'shortlist.json')
    saved = _read(batch / 'decision.json')
    tasks = manifest['rounds'][index]['confirm']
    proof = {name: locked[name] for name in ('parent', 'challenger', 'champions', 'compare_roles', 'confirm')}
    decision = choose(proof, saved['scores'])
    if 'independent_review' in manifest:
        decision = _audit_independent(batch, manifest, index, locked, decision, start, commit['state'])
        retained = start['pending']['roles'] if decision['retained_branch'] == 'pending' else _policies(start)
        if _policies(commit['state']) != retained:
            raise ValueError('Deployed role combination differs from the original confirmation comparison')
        samples = _read(batch/'feedback.json')['candidate_behavior']
        keys = set(locked['mechanisms']) - {locked['parent']}
        files = {p.stem: p for p in (batch/'candidate_behavior').glob('*.json')}
        if (set(samples) != keys or files.keys() != keys
                or any(digest(_read(files[key])) != samples[key]['receipt_hash'] for key in keys)):
            raise ValueError('Candidate behavior receipts differ from the original screen evidence')
    if (saved != dict(**decision, scores=saved['scores'], locked_hash=digest(proof))
            or commit['state']['history'][-1]['decision'] != decision):
        raise ValueError('Deployed decision differs from the locked comparison')
    selected = decision['selected']
    job = _read(batch / 'jobs/revalidation' / selected / 'result.json')
    outcome = job['outcome']
    if not outcome['ok'] or digest(outcome) != job['outcome_hash']:
        raise ValueError('Missing or changed selected confirmation job')
    branch = outcome['value']
    state = commit['state']
    if (digest(branch) != commit['selected_branch_hash'] or branch['memory'] != state['memory']
            or digest(state['mechanism']) != locked['mechanisms'][selected]['source_hash']
            or saved['scores'][selected] != sum(r['score'] for r in branch['rows'])
            or [r['task_id'] for r in branch['rows']] != [t['id'] for t in tasks]
            or [r['episode_hash'] for r in branch['rows']] != [r['episode_hash'] for r in state['ledger'][-len(tasks):]]):
        raise ValueError('Checkpoint differs from its own native confirmation branch')


def _bound(stage, manifest, arm, index, start, feedback, *, verify_native=True):
    batch = stage / 'batch'
    previous = _read(batch / 'round_input.json')
    commit = _read(batch / 'commit.json')
    state = commit['state']
    current_feedback = _read(batch / 'feedback.json')
    seal = _read(stage / 'complete.json')
    ledger_ids = [t['id'] for t in manifest['bootstrap']] + [
        t['id'] for block in manifest['rounds'][:index + 1] for t in block['confirm']]
    if (previous != dict(arm=arm, round=index + 1, manifest_hash=digest(manifest),
                         state_hash=digest(start), feedback_hash=digest(feedback))
            or state['arm'] != arm or commit['state_hash'] != digest(state)
            or [row['task_id'] for row in state['ledger']] != ledger_ids
            or len(state['history']) != index + 1 or state['history'][-1]['feedback_hash'] != digest(current_feedback)
            or seal != _round_seal(stage)):
        raise ValueError(f'Invalid v6 checkpoint or receipts at {stage}')
    _bound_selected(batch, manifest, index, commit, start)
    if verify_native:
        audit_scoring(stage, manifest, index)
    return state, current_feedback


def _round_seal(stage):
    from evomem.common import file_hash
    files = ['runtime.json', 'costs.json', 'batch/round_input.json', 'batch/shortlist.json',
             'batch/decision.json', 'batch/feedback.json', 'batch/commit.json', 'batch/modification_experiences.json']
    for name in ('role_revision', 'v6_proposals', 'independent_plan', 'independent_result'):
        if (stage / f'batch/{name}.json').exists():
            files.append(f'batch/{name}.json')
    reflection = 'batch/duplicate_reflections/round_end.json'
    if (stage / reflection).is_file() and _read(stage / reflection).get('status') == 'reflection_invalid':
        files.append(reflection)
    return {name: file_hash(stage / name) for name in files}


def _register(root, cfg, manifest, arm):
    from .family_campaign import _configuration
    from .v6_panel import validate_manifest
    validate_manifest(manifest)
    if 'frozen_workers' in cfg and (type(cfg['frozen_workers']) is not int or cfg['frozen_workers'] < 1):
        raise ValueError('frozen_workers must be a positive integer')
    save_registration(root / 'registration.json', manifest)
    save_registration(root / 'configuration.json', _configuration(cfg))
    save_registration(root / arm / 'identity.json', dict(arm=arm, manifest_hash=digest(manifest), model_hash=digest(cfg),
                                                        implementation_version=manifest.get('implementation_version', IMPLEMENTATION_VERSION)))


def run_arm(root, cfg, manifest, arm='D'):
    from .audit import Audit
    from .runner import initial_state, open_stage
    from .v6_native import V6Native
    from .v6_roles import V6Roles
    root = Path(root).resolve()
    with _lock(root / arm):
        _register(root, cfg, manifest, arm)
        state, feedback = initial_state(arm=arm), None
        archive = root / arm / 'learning'
        experience_rounds = []
        for index, batch in enumerate(manifest['rounds']):
            stage = root / arm / f'round-{index+1:02d}'
            completed = (stage / 'complete.json').is_file()
            mother = state['mechanism']
            archive_path = stage / 'batch/modification_experiences.json'
            if not completed:
                print(f'v6 arm {arm} round {index+1}/{len(manifest["rounds"])}', flush=True)
                bootstrap = manifest['bootstrap'] if index == 0 else []
                tasks = bootstrap + batch['screen'] + batch['confirm']
                if 'independent_review' in manifest:
                    policy = manifest['independent_review']
                    block = index if policy['rule'] == v6_independent.MARGIN_RULE else state.get('review_blocks_used', 0)
                    if block < len(policy['blocks']):
                        tasks += policy['blocks'][block]
                with open_stage(stage, cfg, manifest, tasks,
                                arm=arm, learning_archive=archive) as api:
                    evolve_round(stage, manifest, arm, index, state, feedback, api,
                                 V6Native(api.native, archive), V6Roles(api), experience_rounds=experience_rounds)
                    audit = Audit(stage)
                    audit.is_mixed = audit.variable_storage = audit.streaming_protocol = True
                    audit.costs_and_wire()
                    if audit.errors or audit.native_missing_wire:
                        raise ValueError(f'Incomplete v6 native evidence: {audit.errors}')
                    save_registration(stage / 'costs.json', audit.report['costs'])
                closed_feedback = _read(stage / 'batch/feedback.json')
                save_registration(archive_path, round_experience(stage / 'batch', mother, closed_feedback))
                save_registration(stage / 'complete.json', _round_seal(stage))
            state, feedback = _bound(stage, manifest, arm, index, state, feedback, verify_native=completed)
            if index + 1 < len(manifest['rounds']):
                experience_rounds.append(_read(archive_path))
        save_registration(root / arm / 'complete.json', dict(rounds=len(state['history']), state_hash=digest(state),
                                                             registration_hash=digest(manifest)))
    return state


def run_frozen(root, cfg, manifest, arm='D'):
    """Independent cold initial/final evaluation of a completed, registered method."""
    from .campaign import _native_panel
    from .family_campaign import _final_comparison
    from .runner import initial_state, open_stage
    interactive = 'environment' in manifest
    if manifest.get('scope') != 'formal' and not (interactive and manifest.get('scope') == 'engineering'):
        raise ValueError('Frozen evaluation requires a completed formal v6 registration')
    root = Path(root).resolve()
    with _lock(root / arm):
        _register(root, cfg, manifest, arm)
        state, feedback = initial_state(arm=arm), None
        initial = state
        for index in range(len(manifest['rounds'])):
            stage = root / arm / f'round-{index+1:02d}'
            state, feedback = _bound(stage, manifest, arm, index, state, feedback)
        completion = dict(rounds=len(state['history']), state_hash=digest(state), registration_hash=digest(manifest))
        if _read(root / arm / 'complete.json') != completion:
            raise ValueError('Final arm checkpoint has not completed the registered budget')
        final = root / arm / 'frozen'
        tasks = manifest['final']
        save_registration(final / 'frozen.json', dict(**completion, panel_hash=digest(tasks),
                                                     initial_memory='empty', final_memory='empty'))
        with open_stage(final, cfg, manifest, [manifest['bootstrap'][0], *tasks], arm=arm, frozen=True) as api:
            rows, costs = _native_panel(final, api, [initial, state], tasks, manifest['seed'], arms=['initial', 'final'])
        summary = dict(results=rows, costs=costs, comparison=_final_comparison(rows, tasks))
        if interactive:
            summary.update(environment=manifest['environment'], scope=manifest['scope'])
        save_registration(final / 'summary.json', summary)
        save_registration(final / 'complete.json', dict(summary_hash=digest(summary)))
        return summary
