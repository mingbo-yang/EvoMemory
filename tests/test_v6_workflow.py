"""Controlled gate/continuation fixtures; the fake rewards only exercise the protocol."""
import tempfile
import unittest
from pathlib import Path

from rsi_paired.v6_workflow import _candidate_inputs, choose, evolve_round, shortlist
from rsi_paired.workflow import digest


class NativeFixture:
    fingerprint = 'fixture'
    candidate_pool = None

    def __init__(self):
        self.calls = []

    def boot(self, source, tasks, seeds, *, job):
        return self.evaluate(source, {}, tasks, seeds, job=job, stage='boot')

    def evaluate(self, source, memory, tasks, seeds, *, job, stage):
        self.calls.append((source, memory.copy(), stage, seeds))
        rows = [dict(task_id=t['id'], family='cool', status='completed', score=int(source == 'child'),
                     native_score=int(source == 'child'), episode_hash=digest(t)) for t in tasks]
        return dict(rows=rows, memory={'seen': memory.get('seen', []) + [t['id'] for t in tasks]})

    def verify_branch(self, branch, **binding):
        assert [r["task_id"] for r in branch["rows"]] == [t["id"] for t in binding["tasks"]]

    def publish(self, branch, *, job):
        return branch['rows']


class Roles:
    def reflect_only(self, journal, **kwargs):
        pass

    def generate_groups(self, journal, *, roles_by_branch, mother_source, mother_memory, **kwargs):
        return {name: {'slot': dict(valid=True, source='child', prepared_memory=dict(mother_memory))}
                for name in roles_by_branch}

    def revise_roles(self, journal, *, retained_roles, **kwargs):
        return {'pending': dict(retained_roles, reviewer={'version': 2})}


class SelectionTests(unittest.TestCase):
    def test_prelocked_challenger_and_independent_role_gate(self):
        groups = {'old': ['o'], 'pending': ['n']}
        locked = shortlist('p', groups, {'p': 4, 'o': 4, 'n': 5}, 42)
        self.assertEqual(locked['challenger'], 'n')
        # Old offspring wins confirmation, but it was never nominated to replace the parent.
        self.assertEqual(choose(locked, {'p': 4, 'o': 6, 'n': 4})['selected'], 'p')
        locked = shortlist('p', groups, {'p': 7, 'o': 5, 'n': 6}, 42)
        outcome = choose(locked, {'p': 7, 'o': 4, 'n': 5})
        self.assertEqual((outcome['selected'], outcome['retained_branch']), ('p', 'pending'))

    def test_no_candidates_and_one_qualified_branch(self):
        blank = shortlist('p', {'old': [], 'pending': []}, {}, 10)
        self.assertEqual(blank['confirm'], ['p'])
        self.assertEqual(choose(blank, {'p': 5})['role_result'], 'no_comparison')
        locked = shortlist('p', {'old': [], 'pending': ['n']}, {'p': 5, 'n': 5}, 11)
        self.assertEqual(choose(locked, {'p': 4, 'n': 5}), dict(selected='n', retained_branch='old',
                                                                  role_result='no_comparison'))

    def test_shared_native_score_requires_both_code_and_prepared_memory_to_match(self):
        copy = dict(valid=True, source='s', prepared_memory={'bank': 1})
        other = dict(copy, prepared_memory={'bank': 2})
        state = dict(mechanism='p', memory={})
        inputs, groups, _ = _candidate_inputs('p', state, {'old': {'O1': copy},
                                                         'pending': {'N1': copy, 'N2': other}})
        self.assertEqual(len(inputs), 3)
        self.assertEqual(groups['old'][0], groups['pending'][0])
        self.assertNotEqual(*groups['pending'])

    def test_boot_once_then_inherit_chosen_branch_with_idempotent_retry(self):
        def tasks(ids):
            return [{'id': i} for i in ids]
        manifest = {'seed': 42, 'bootstrap': tasks(['boot']), 'rounds': [
            {'screen': tasks(['s1']), 'confirm': tasks(['c1'])},
            {'screen': tasks(['s2']), 'confirm': tasks(['c2'])}]}
        state = dict(mechanism='parent', evolver={}, reviewer={}, arm='D', memory={}, ledger=[], history=[])
        api, roles = NativeFixture(), Roles()
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            first = evolve_round(folder/'1', manifest, 'D', 0, state, None, api, api, roles)
            self.assertEqual(first['memory']['seen'], ['boot', 'c1'])
            self.assertEqual(first['mechanism'], 'child')
            self.assertEqual(first['pending']['effective_round'], 2)
            self.assertEqual(api.calls[1][3], api.calls[2][3])
            self.assertTrue(all(call[1].get('seen') == ['boot'] for call in api.calls[1:]))
            prior = len(api.calls)
            self.assertEqual(first, evolve_round(folder/'1', manifest, 'D', 0, state, None, api, api, roles))
            self.assertEqual(len(api.calls), prior)
            final = evolve_round(folder/'2', manifest, 'D', 1, first, {}, api, api, roles)
            self.assertEqual(final['memory']['seen'], ['boot', 'c1', 'c2'])
            self.assertEqual([row['task_id'] for row in final['ledger']], ['boot', 'c1', 'c2'])
            self.assertIsNone(final['pending'])
            self.assertEqual([c[2] for c in api.calls[prior:]], ['revalidation'])
