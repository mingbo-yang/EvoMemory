"""Replay the Reviewer decision at a sealed development checkpoint, without running the Actor."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def configure(stage):
    campaign = stage.parents[2]
    cfg = read(campaign / 'configs' / (stage.parents[1].name + '.json'))
    os.environ.update(EVOMEMORY_BASE_URL=cfg['base_url'], EVOMEMORY_MODEL_NAME=cfg['model_name'],
                      EVOMEMORY_MODEL_PATH=cfg['tokenizer_path'], EVOMEMORY_MODEL_MANIFEST=cfg['checkpoint_manifest'])
    return cfg


def verify_checkpoint(stage):
    from rsi_paired.workflow import digest
    seal = read(stage / 'complete.json')
    batch = stage / 'batch'
    commit = read(batch / 'commit.json')
    start = read(batch / 'starting_state.json')
    shared = read(batch / 'H_shared.json')
    mother = read(batch / 'parent_snapshot.json')
    state = commit['state']
    event = state['history'][-1]
    register = read(batch / 'registration.json')
    if (commit['state_hash'] != digest(state) or seal['state_hash'] != digest(state)
            or event['public_context_hash'] != digest(shared) or digest(start) != register['state_hash']
            or digest(mother) != event['parent_snapshot_hash'] or digest(state['ledger']) != mother['learning_hash']
            or start['history'] != state['history'][:-1]):
        raise ValueError('The sealed checkpoint, shared evidence and learning ledger differ')
    return start, state['ledger'], shared


def audit_decision(api, stage, out, shared, ledger, start):
    from rsi_paired.panel import save_registration
    from rsi_paired.reviewer_evidence import build_reviewer_evidence, load_diagnosis_view

    view = load_diagnosis_view(stage / 'roles', shared['pre']['diagnosis'])
    facts = build_reviewer_evidence(shared, ledger, read(stage / 'batch/primary_results.json'),
                                    start['history'], diagnosis_view=view)
    save_registration(out / 'reviewer_self_evidence.json', facts)
    return api.decide_component('reviewer', start['reviewer'], facts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--variant', choices=['stock', 'audit'], required=True)
    args = p.parse_args()
    stage, out = args.stage.resolve(), args.out.resolve()
    if out.is_relative_to(stage.parents[2]):
        raise ValueError('Replay receipts require a separate experiment directory')
    cfg = configure(stage)
    from evomem.common import file_hash
    from phase1_codegen.local_service import verify_local_service, verify_model
    from rsi_paired import coevolution_roles, roles
    from rsi_paired.panel import save_registration
    from rsi_paired.workflow import _lock, digest
    from rsi_paired.coevolution_roles import CoevolutionRolesMixin
    from rsi_paired.roles import Roles

    class ReplayRoles(CoevolutionRolesMixin, Roles):
        pass

    with _lock(out):
        start, ledger, shared = verify_checkpoint(stage)
        runtime = read(stage / 'runtime.json')
        model_hash = digest(verify_model())
        if model_hash != runtime['checkpoint_hash']:
            raise ValueError('Checkpoint identity differs from the historical run')
        verify_local_service(cfg['base_url'], model_name=cfg['model_name'], model_path=cfg['tokenizer_path'])
        code = {'coevolution_roles': file_hash(coevolution_roles.__file__), 'roles': file_hash(roles.__file__)}
        if args.variant == 'stock' and any(runtime['software'][k] != v for k, v in code.items()):
            raise ValueError('Stock replay must use the original sealed Reviewer implementation')
        manifest = read(stage.parents[2] / 'panel.json')
        registration = dict(source_stage=str(stage), source_receipt=read(stage / 'complete.json'),
                            shared_hash=digest(shared), variant=args.variant, model_fingerprint=model_hash,
                            reviewer_hash=digest(start['reviewer']), seed=manifest['seed'], software=code)
        if args.variant == 'audit':
            from rsi_paired import reviewer_evidence
            registration['software']['reviewer_evidence'] = file_hash(reviewer_evidence.__file__)
        save_registration(out / 'replay.json', registration)
        api = ReplayRoles(out, dict(cfg, model_fingerprint=model_hash, seed=manifest['seed']))
        api.protocol = manifest['protocol']
        api.arm = 'B'
        try:
            api.set_job(out / 'batch/jobs/self_decisions/reviewer/private')
            if args.variant == 'stock':
                decision = api.decide_component('reviewer', start['reviewer'], deepcopy(shared))
            else:
                decision = audit_decision(api, stage, out, shared, ledger, start)
            save_registration(out / 'decision.json', decision)
        finally:
            api.close()
        print(out / 'decision.json', flush=True)


if __name__ == '__main__':
    main()
