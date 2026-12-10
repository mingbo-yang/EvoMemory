"""Exercise deployment and reserve isolation independently of native model quality."""
from copy import deepcopy
from unittest.mock import patch

import pytest

from rsi_paired import v6_independent as review
from rsi_paired.v6_environment_panel import register
from rsi_paired.v6_panel import with_independent_review, validate_manifest
from rsi_paired.v6_workflow import evolve_round
from rsi_paired.workflow import _read, digest
from tests.test_v6_environment_panel import panel
from tests.test_v6_workflow import NativeFixture
from tests.test_v6_panel import assets


def test_preregister_disjoint_ordered_normalized_reserve(tmp_path):
    train, frozen, _, _ = panel(tmp_path, 'hotpotqa')
    original = register(train, frozen)
    template = original['bootstrap'][0]
    blocks = [[dict(template, id=f'{i:024x}', question=f'reserve {i}?') for i in range(begin, begin+24)]
              for begin in range(4000, 4096, 24)]
    v62 = with_independent_review(original, blocks)
    validate_manifest(v62)
    contaminated = deepcopy(v62)
    contaminated['independent_review']['blocks'][1][0]['question'] = '  '+blocks[0][0]['question'].upper()
    with pytest.raises(ValueError, match='overlaps'):
        validate_manifest(contaminated)
    blocks[0][0]['question'] = original['final'][10]['question']
    with pytest.raises(ValueError, match='overlaps'):
        with_independent_review(original, blocks)


def test_same_wire_through_first_distinct_output_only():
    common = dict(messages=['Q'], request_parameters={}, request_hash='h', model_fingerprint='m', seed=41,
                  task_id='t', finish_reason='stop', answer='A', ok=True)
    changed = dict(common, answer='B')
    assert review.first_divergence([common, common], [common, changed])['kind'] == 'matched_request_different_output'
    assert review.first_divergence([common, common], [dict(common, seed=40), changed])['kind'] == 'different_request'
    assert review.first_divergence([common], [common])['kind'] == 'no_observed_output_divergence'


def test_capacity_only_requires_matching_ast_complete_observations_and_unused_limits():
    def branch(limit):
        return dict(memory={'h': dict(capacity=limit)}, rows=[dict(status='completed', family='h',
                    evidence=dict(stored_tokens_before=100, stored_tokens_after=200))])
    def check(src, vals):
        return review._unused_capacity(src, vals)
    programs = ['# parent\na = 1', '# memory_capacity_tokens: {"h": 16384}\na = 1']
    values = [branch(8192), branch(16384)]
    assert check(programs, values)
    assert not check([programs[0], 'a=2'], values)
    values[0]['rows'][0]['evidence']['stored_tokens_after'] = 8192
    assert not check(programs, values)
    del values[0]['rows'][0]['evidence']['stored_tokens_after']
    assert not check(programs, values)


@pytest.mark.parametrize('reserve_delta,old_only,chosen,roles', [
    (1, True, 'child', 'old'), (0, False, 'parent', 'pending'), (-1, False, 'parent', 'pending')])
def test_gate_uses_own_initial_bank_and_only_original_confirm_promoted(tmp_path, reserve_delta, old_only, chosen, roles):
    class Native(NativeFixture):
        def evaluate(self, source, memory, tasks, seeds, *, job, stage):
            self.calls.append((source, memory, stage, list(seeds)))
            scores = dict(child=[0, 0, 1, 1, 1, 1], sibling=[0]*6, parent=[1, 1, 0, 0, 0, 0])
            if stage == 'independent':
                scores = {'child':[int(reserve_delta >= 0)], 'parent':[int(reserve_delta <= 0)]}
            rows = [dict(task_id=t['id'], family=t['family'], status='completed', score=v, native_score=v,
                         episode_hash=digest([source, t])) for t, v in zip(tasks, scores[source], strict=True)]
            return dict(rows=rows, memory=dict(final=stage + source))
    class Roles:
        def generate_groups(self, journal, *, roles_by_branch, **kwargs):
            return {b:{'O1' if b == 'old' else 'N1': dict(valid=True, source=name, prepared_memory={'own':name})}
                    for b,name in [('old','child' if old_only else 'sibling'),('pending','child')] if b in roles_by_branch}
        def reflect_only(self, journal, **kwargs):
            pass
    def tasks(label):
        return [dict(id=label+str(i),family='A' if i<2 else 'B') for i in range(6)]
    blocks = [[dict(id='reserved',family='B')]]
    manifest = dict(seed=42,rounds=[{},dict(screen=tasks('s'),confirm=tasks('c'))],
                    independent_review=dict(rule=review.RULE,blocks=blocks))
    policies = dict(reviewer='old', evolver='old')
    state = dict(**policies, mechanism='parent',memory={'own':'parent'}, ledger=[], history=[], arm='D')
    if not old_only:
        state['pending'] = dict(base_hash=digest(policies), effective_round=2, roles=dict(reviewer='pending', evolver='pending'))
    native = Native()
    with patch('rsi_paired.v62_behavior.record_behavior',return_value={}):
        def run():
            return evolve_round(tmp_path,manifest,'D',1,state,None,native,native,Roles())
        new = run()
        assert new['mechanism'] == chosen and new['reviewer'] == roles
        assert new['review_blocks_used'] == 1
        assert [r['task_id'] for r in new['ledger']] == [t['id'] for t in tasks('c')]
        assert new['memory'] == dict(final='revalidation' + chosen)
        assert {src:mem for src,mem,phase,_ in native.calls if phase=='independent'} == {
            'parent':{'own':'parent'},'child':{'own':'child'}}
        count = len(native.calls)
        assert run() == new and len(native.calls) == count
        assert 'reserved' not in str(_read(tmp_path/'batch/feedback.json'))
    assert _read(tmp_path/'batch/independent_plan.json')['reasons'] == ['family_loses_at_least_two']


def test_exhausted_reserve_keeps_parent_without_adaptive_retry(tmp_path):
    def branch(scores):
        return dict(rows=[dict(task_id=str(i),family='A' if i<2 else 'B',score=x) for i,x in enumerate(scores)])
    reviewed = review.plan_review(tmp_path,'p','c',{'p':branch([1,1,0,0,0,0]),'c':branch([0,0,1,1,1,1])},
                                  {},[[{'id':'already-used'}]],1)
    assert reviewed['reasons'] and reviewed['block'] is None
    assert review.resolve(reviewed,{}) == 'p'
    with pytest.raises(ValueError, match='prelocked'):
        review.resolve(reviewed,{'p':0,'c':1})


@pytest.mark.parametrize('first,second,chosen', [
    (4, None, 'c'), (3, 0, 'p'), (3, 1, 'c'), (1, 2, 'p'), (1, 3, 'c'),
    (0, 4, 'c'), (-3, 6, 'p'), (-3, 7, 'c'), (-4, None, 'p'), (None, None, 'p'),
])
def test_confirm90_gate_uses_combined_margin_and_round_specific_block(first, second, chosen):
    locked = dict(parent='p', challenger='c' if first is not None else None)
    confirmed = {'p': 40}
    if first is not None:
        confirmed['c'] = 40 + first
    blocks = [[f'block-{index}/{slot}' for slot in range(90)] for index in range(10)]
    plan = review.plan_margin_review(locked, confirmed, blocks, 0, 4)
    assert plan['block'] == (None if second is None else 4)
    if second is None:
        scores = {}
    else:
        assert plan['panel_hash'] == digest(blocks[4])
        scores = {'p': 40, 'c': 40 + second}
        with pytest.raises(ValueError, match='prelocked'):
            review.resolve(plan, {'p': 40})
    assert review.resolve(plan, scores) == chosen


def test_confirm90_workflow_retests_a_tied_candidate_and_publishes_its_first_confirmation(tmp_path):
    class Native(NativeFixture):
        def evaluate(self, source, memory, tasks, seeds, *, job, stage):
            self.calls.append((source, memory, stage, list(seeds)))
            score = int(stage == 'independent' and source == 'child')
            rows = [dict(task_id=t['id'], family=t['family'], status='completed', score=score,
                         native_score=score, episode_hash=digest([source, t])) for t in tasks]
            return dict(rows=rows, memory={'final': stage + source})

    class Roles:
        def generate_groups(self, journal, **kwargs):
            return {'old': {'O1': dict(valid=True, source='child', prepared_memory={'own': 'child'})}}

        def reflect_only(self, journal, **kwargs):
            pass

    def tasks(label, count):
        return [dict(id=f'{label}/{i}', family='alfworld') for i in range(count)]

    first = tasks('confirm', 90)
    manifest = dict(seed=42, rounds=[{}, dict(screen=tasks('screen', 60), confirm=first)],
                    independent_review=dict(rule=review.MARGIN_RULE, blocks=[tasks('unused', 90), tasks('fresh', 90)]))
    start = dict(reviewer='old', evolver='old', mechanism='parent', memory={'own': 'parent'},
                 ledger=[], history=[], arm='D')
    native = Native()
    with patch('rsi_paired.v62_behavior.record_behavior', return_value={}):
        state = evolve_round(tmp_path, manifest, 'D', 1, start, None, native, native, Roles())
    assert state['mechanism'] == 'child'
    assert state['memory'] == {'final': 'revalidationchild'}
    assert [entry['task_id'] for entry in state['ledger']] == [task['id'] for task in first]
    assert _read(tmp_path/'batch/independent_plan.json')['block'] == 1
    assert {source: memory for source, memory, stage, _ in native.calls if stage == 'independent'} == {
        'parent': {'own': 'parent'}, 'child': {'own': 'child'}}


def test_full_alfworld_schedule_can_reserve_independent_groups(assets):
    from rsi_paired import v6_panel
    archive, holdout = assets
    for splits in v6_panel._catalogue().values():
        groups = {group for group, _, _ in splits['train']}
        for group in sorted(groups):
            member = f'json_2.1.1/train/{group}/extra-trial/game.tw-pddl'
            splits['train'].append((group, member, digest(member)))
    plan = v6_panel.build_manifest(archive, archive, holdout, independent_review=True)
    blocks = plan['independent_review']['blocks']
    assert [len(block) for block in blocks] == [24]*4
    assert len({t['group_id'] for block in blocks for t in block}) == 96
    assert len(list(v6_panel.development_batches(plan))) == 21
    assert not ({t['game_sha256'] for batch in v6_panel.development_batches(plan) for t in batch}
                & {t['game_sha256'] for block in blocks for t in block})


def test_resume_recovers_winning_source_from_paid_repair_not_initial_slot(tmp_path):
    from rsi_paired.workflow import _write
    from rsi_paired.v6_workflow import _audit_independent
    parent, child = 'p', 'c'
    old_src, original, repaired = 'x = 1', 'x = 2', 'x = 3'
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(path, value)
    save(tmp_path/'slots/O1.json', dict(source=original))
    repair_path = tmp_path/'jobs/storage_repairs'/('O-' + digest(original))/'1/result.json'
    save(repair_path, dict(outcome=dict(ok=True,value=dict(source=repaired))))
    locked = dict(parent=parent, mechanisms={parent:dict(source_hash=digest(old_src)),
                        child:dict(labels=['O1'],source_hash=digest(repaired))})
    branches = {}
    for key, score in [(parent, 0), (child, 1)]:
        branch = dict(rows=[dict(task_id=t, family='hotpotqa',score=score) for t in ['one','two']])
        save(tmp_path/'jobs/revalidation'/key/'result.json',dict(outcome=dict(value=branch)))
        branches[key] = branch
    plan = review.plan_review(tmp_path,parent,child,branches,{parent:old_src,child:repaired},[],0)
    save(tmp_path/'independent_plan.json',plan)
    save(tmp_path/'independent_result.json',dict(plan_hash=digest(plan),scores={},selected=child))
    args = (tmp_path,dict(independent_review=dict(blocks=[])),1,locked,dict(selected=child),
            dict(mechanism=old_src),dict(review_blocks_used=0))
    assert _audit_independent(*args)['selected'] == child
    repair_path.unlink()
    with pytest.raises(ValueError, match='final source'):
        _audit_independent(*args)
