"""Bounded Inkling ALFWorld recovery with one logical action and two wire receipts."""
import httpx

from .common import digest


def recovered(first, retry):
    choices = first['request_parameters']['structured_outputs']['choice']
    return retry['ok'] and retry['finish_reason'] == 'stop' and retry['answer'] in choices


async def bounded_action(send, body):
    """Return the registered baseline response, its truncation proof and any recovery audit."""
    budget = body['max_tokens']
    if budget != 512:
        raise ValueError('The registered Inkling action budget must be 512')
    response, first = await send(dict(body, max_tokens=128), 'first')
    if not first['ok'] or first['finish_reason'] != 'length':
        return response, None, None
    used = first['completion_tokens']
    proof = dict(step_seed=body['seed'], first=first['request_hash'], recovery=None)
    if type(used) is not int or not 0 < used < budget:
        return response, proof, None
    recovery = dict(body, max_tokens=budget - used, include_reasoning=False, continue_final_message=True,
                    add_generation_prompt=False, messages=[*body['messages'], dict(role='assistant', content='')])
    initial_output = response.json()
    await response.aclose()
    retry, final = await send(recovery, 'recovery')
    audit = dict(seed=body['seed'], initial_request=first['request_hash'], recovery_request=final['request_hash'],
                 budget=budget, initial_tokens=used, recovery_status=retry.status_code, recovered=False)
    if not final['ok']:
        return retry, None, audit
    final_output = retry.json()
    await retry.aclose()
    spent = final['completion_tokens']
    if type(spent) is not int or spent < 0 or used + spent > budget:
        raise ValueError('Invalid recovery usage for the registered Inkling action budget')
    success = recovered(first, final)
    audit.update(recovery_tokens=spent, recovered=success)
    proof['recovery'] = final['request_hash']
    output = dict(final_output if success else initial_output)
    output['usage'] = {key: initial_output['usage'][key] + final_output['usage'][key]
                       for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    return httpx.Response(200, json=output), None if success else proof, audit


def logical_actor_rows(rows):
    """Bind the reply delivered to ALMA to its actual physical request."""
    logical = []
    for row in rows:
        if row.get('inkling_attempt') == 'recovery' and logical and logical[-1].get('inkling_attempt') == 'first':
            if recovered(logical[-1], row):
                logical[-1] = row
        else:
            logical.append(row)
    return logical


def verified_budget_failure(episode, rows, program_hash):
    if (episode.get('error') != 'OutputTruncated' or episode.get('program_hash') != program_hash
            or episode.get('infrastructure_failure') or not rows or not all(row.get('ok') for row in rows)):
        return False
    expected = []
    model = rows[0].get('model_name')
    for i, row in enumerate(rows):
        params = row.get('request_parameters') or {}
        if not (row.get('model_name') == model and row.get('task_id') == episode.get('task_id')
                and params.get('model') == model and params.get('seed') == row.get('seed')
                and params.get('temperature') == 0 and params.get('top_p') == 1
                and row.get('request_hash') == digest(dict(params, messages=row['messages']))):
            return False
        if model != 'inkling-2-mini':
            if (params.get('max_tokens') != 512 or params.get('chat_template_kwargs') != {'enable_thinking': False}
                    or params.get('stop') != ['\n'] or 'inkling_attempt' in row):
                return False
            if row.get('finish_reason') == 'length':
                expected.append(dict(step_seed=row['seed'], first=row['request_hash'], recovery=None))
            continue
        if not (params.get('structured_outputs') or {}).get('choice'):
            return False
        if row.get('inkling_attempt') != 'first' or params.get('max_tokens') != 128:
            if i == 0 or row.get('inkling_attempt') != 'recovery' or rows[i-1].get('inkling_attempt') != 'first':
                return False
            continue
        if row.get('finish_reason') != 'length':
            continue
        proof = dict(step_seed=row['seed'], first=row['request_hash'], recovery=None)
        used = row.get('completion_tokens')
        if type(used) is int and 0 < used < 512:
            if i + 1 >= len(rows):
                return False
            retry = rows[i+1]
            retry_params = dict(params, max_tokens=512-used, include_reasoning=False,
                                continue_final_message=True, add_generation_prompt=False)
            if (retry.get('inkling_attempt') != 'recovery' or retry.get('request_parameters') != retry_params
                    or retry.get('messages') != [*row['messages'], dict(role='assistant', content='')]
                    or type(retry.get('completion_tokens')) is not int or not 0 <= retry['completion_tokens'] <= 512-used):
                return False
            if recovered(row, retry):
                continue
            proof['recovery'] = retry['request_hash']
        expected.append(proof)
    return bool(expected) and expected == episode.get('actor_output_failures')
