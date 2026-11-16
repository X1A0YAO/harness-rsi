"""The same experiment flow is used by REAL and explicitly marked CPU fixtures."""
import random
import time

from fm_common import ASSETS, CAPS, append, digest, read, save, STATUS
from fm_contracts import WholeGroups
from menu_policy import OPS, cache, coefficients, diagnostics, kl, sample_pair, validate_cache
from g4_policy import gate_rows
from coverage_policy import sample_g4, NUM_TRAIN_GROUPS, centered_rewards, coefficients
from study_contract import Access
from asset_reader import Assets

H0 = {'draft_instruction': 'DRAFT_BASE', 'review_instruction': 'REVIEW_BASE'}


def execute(ctx, out, deadline):
    data = read(ASSETS/'DATA.json')
    train = [x['id'] for x in data['train_development']]
    support = [x['id'] for x in data['evaluation_support']]
    query = [x['id'] for x in data['evaluation_query']]
    access = Access(train, support, query)
    source = Assets(ASSETS, access, lambda event: append(out/'access.jsonl', event))
    ledger = WholeGroups(lambda row: append(out/'phase_ledger.jsonl', row))
    ctx.phase_ledger = ledger
    ctx.bind(access)
    by_id = {r['id']: r for split in ('train_development', 'evaluation_support', 'evaluation_query') for r in data[split]}
    pipeline_index, pipeline_records, parent = 0, [], {}
    train_gold, support_gold = source.training_gold(), source.evaluation_support_gold()
    learning_started, step_records, behavior_records = False, [], []
    rng = random.Random(42)
    completion_hash = digest(read(ASSETS/'COMPLETIONS.json'))

    def guard():
        ctx.guard()
        if time.monotonic() >= deadline:
            raise RuntimeError('Worker experiment deadline')

    def pipeline(key, operations, purpose, gold, label):
        nonlocal pipeline_index
        guard()
        access.allow(purpose, [key])
        if ledger.ticket is None or ledger.ticket['phase'] != purpose:
            raise PermissionError('Pipeline role is not reserved')
        rows = []
        for stage in ('draft', 'review'):
            ledger.request()
            rows.append(ctx.generate(key, operations, stage, purpose, pipeline_index,
                                     None if stage == 'draft' else rows[0]))
        score = ctx.score(rows[1]['text'], gold[key])
        row = {'pipeline': pipeline_index, 'task_id': key, 'purpose': purpose, 'label': label,
               'operations': operations, 'draft': rows[0], 'review': rows[1], 'score': score}
        save(out/f'pipeline_{pipeline_index:03d}.json', row)
        pipeline_records.append({'pipeline': pipeline_index, 'task_id': key, 'purpose': purpose,
                                 'label': label, 'operations': operations, 'score': score})
        pipeline_index += 1
        return row

    def reserve(role):
        ledger.reserve(role, WholeGroups.SIZE[role], seconds_left=deadline-time.monotonic())

    ctx.save_initial()
    gate_ids, test_rows = gate_rows(data, read(ASSETS/'TRAIN_SCHEDULE.json'))
    ctx.independent_gate(ctx.prompts(test_rows, gate_ids, False))
    if not ctx.gate_passed or ctx.parameter_hash() != ctx.initial_hash:
        raise RuntimeError('Independent no-update gate did not preserve initial parameters')

    for role, ids, gold in (('train_parent', train, train_gold), ('eval_parent', support, support_gold)):
        reserve(role)
        for key in ids:
            row = pipeline(key, H0, role, gold, 'H0_feedback')
            parent[key] = {'task_id': key, 'question': by_id[key]['question'], 'parent_final': row['review']['text'],
                           'strict': bool(row['score']['strict']), 'correct': bool(row['score']['correct'])}
        ledger.finish()
    save(out/'PARENT_FEEDBACK.json', parent)
    if ctx.parameter_hash() != ctx.initial_hash:
        raise RuntimeError('Parent Executor feedback changed initial proposer parameters')

    for group in read(ASSETS/'TRAIN_SCHEDULE.json')[:NUM_TRAIN_GROUPS]:
        guard()
        ids = group['support_ids']
        if set(ids)&set(group['reward_ids']):
            raise PermissionError('Within-episode support/reward overlap')
        reserve('train_reward')  # Reserve the whole G4 x two-task cost before policy/action draw.
        rows = [parent[key] for key in ids]
        prompts = ctx.prompts(rows, ids, False)
        before = ctx.parameter_hash()
        energies = ctx.energies(prompts)
        behavior = cache(energies, context_sha256=digest(prompts), parameter_sha256=before, completion_sha256=completion_hash)
        state_before = rng.getstate()
        actions, proposal = sample_g4(behavior, rng)
        rewards, details = [], []
        for index, action in enumerate(actions):
            operations = {'draft_instruction': OPS[0][action[0]], 'review_instruction': OPS[1][action[1]]}
            factual = [pipeline(key, operations, 'train_reward', train_gold, f'group{group["group"]}_candidate{index}') for key in group['reward_ids']]
            rewards.append(sum(int(r['score']['correct']) for r in factual)/2)
            details.append([r['pipeline'] for r in factual])
        ledger.finish()
        if ctx.parameter_hash() != before:
            raise RuntimeError('Executor evaluation modified proposer parameters')
        validate_cache(behavior, context_sha256=digest(prompts), parameter_sha256=before, completion_sha256=completion_hash)
        terms = coefficients(actions, rewards, behavior)
        record = {'group': group, 'behavior': behavior, 'diagnostics': diagnostics(behavior), 'actions': actions,
                  'rewards': rewards, 'advantages': centered_rewards(rewards), 'advantage_definition': 'sample mean centered, NOT IID LOO',
                  'energy_gradient_coefficients': {f'{s}:{a}': v for (s,a),v in terms.items()},
                  'candidate_pipelines': details, 'sampler_rng_before': state_before, 'sampler_rng_after': rng.getstate(),
                  'parameter_hash_before': before, 'updates_before': access.updates, 'proposal': proposal,
                  'estimator': 'SRS4_FINITE_POPULATION_CORRECTED_ORIGINAL_POLICY_GRADIENT'}
        save(out/f'behavior_{group["group"]:02d}.json', record)
        behavior_records.append({'group': group['group'], 'behavior_sha256': digest(record), 'informative': bool(terms)})
        if not terms:
            record['update'] = {'skipped_zero_task_credit': True}
            save(out/f'step_{group["group"]:02d}.json', record)
            step_records.append(record['update'])
            if not learning_started and group['group'] >= 3:
                raise RuntimeError('STOP_NO_LEARNING_SIGNAL_IN_FIRST_FOUR_GROUPS')
            continue
        update = ctx.backward_and_step(prompts, actions, rewards, behavior, repeat_gate=False)
        # Context executes step only after its own gate; synchronize Access immediately.
        access.step()
        if not update.get('gate_passed') or update['parameter_hash_before'] != before:
            raise RuntimeError('Context step lacks gate or correct behavior binding')
        learning_started = True
        record['update'] = update
        record['parameter_hash_after'] = ctx.parameter_hash()
        save(out/f'step_{group["group"]:02d}.json', record)
        step_records.append(update)

    if not learning_started or access.updates < 1 or ctx.parameter_hash() == ctx.initial_hash:
        raise RuntimeError('No verified nonzero adapter update')
    terminal = ctx.parameter_hash()
    ctx.save_terminal()
    access.seal(terminal)
    save(out/'TERMINAL_ADAPTER_SEAL.json', {'adapter_sha256': terminal, 'updates': access.updates,
          'query_gold_not_read': True, 'fixed_terminal_not_selected_by_query': True})
    selections, policies = [], {}
    for checkpoint in ('initial', 'terminal'):
        ctx.restore(checkpoint)
        for episode in read(ASSETS/'EVALUATION_EPISODES.json'):
            rows = [parent[key] for key in episode['support_ids']]
            for masked in (False, True):
                prompts = ctx.prompts(rows, episode['support_ids'], masked)
                c = cache(ctx.energies(prompts), context_sha256=digest(prompts), parameter_sha256=ctx.parameter_hash(), completion_sha256=completion_hash)
                action = diagnostics(c)['argmax_actions']
                name = checkpoint+('_masked' if masked else '_full')
                operations = {'draft_instruction': OPS[0][action[0]], 'review_instruction': OPS[1][action[1]]}
                policies[episode['episode'], name] = operations
                selections.append({'episode': episode['episode'], 'policy': name, 'operations': operations,
                                   'behavior': c, 'diagnostics': diagnostics(c), 'chosen_before_query_pipelines': True})
    ctx.restore('terminal')
    if ctx.parameter_hash() != terminal:
        raise RuntimeError('Terminal restoration mismatch')
    save(out/'EVALUATION_POLICY_SEAL.json', selections)
    gold = source.evaluation_query_gold()
    for episode in read(ASSETS/'EVALUATION_EPISODES.json'):
        for name in ('H0', 'initial_full', 'initial_masked', 'terminal_full', 'terminal_masked'):
            reserve('eval_query')
            operations = H0 if name == 'H0' else policies[episode['episode'], name]
            for key in episode['query_ids']:
                pipeline(key, operations, 'eval_query', gold, name)
            ledger.finish()
    if ledger.used != ledger.LIMITS or any(ledger.reserved.values()) or pipeline_index != 116:
        raise RuntimeError('Phase/pipeline conservation')
    eval_stats = {name: {'correct': sum(int(p['score']['correct']) for p in pipeline_records if p['purpose'] == 'eval_query' and p['label'] == name),
                         'strict': sum(int(p['score']['strict']) for p in pipeline_records if p['purpose'] == 'eval_query' and p['label'] == name)}
                  for name in ('H0', 'initial_full', 'initial_masked', 'terminal_full', 'terminal_masked')}
    for name in ('initial_full', 'terminal_full'):
        target = {p['task_id']: p['score']['correct'] for p in pipeline_records if p['purpose'] == 'eval_query' and p['label'] == name}
        base = {p['task_id']: p['score']['correct'] for p in pipeline_records if p['purpose'] == 'eval_query' and p['label'] == 'H0'}
        eval_stats[name]['rescues_vs_H0'] = sum(bool(target[k]) and not bool(base[k]) for k in base)
        eval_stats[name]['regressions_vs_H0'] = sum(bool(base[k]) and not bool(target[k]) for k in base)
    divergences = []
    for episode in (0, 1):
        for suffix in ('full', 'masked'):
            prior = next(x for x in selections if x['episode'] == episode and x['policy'] == 'initial_'+suffix)
            final = next(x for x in selections if x['episode'] == episode and x['policy'] == 'terminal_'+suffix)
            divergences.append({'episode': episode, 'condition': suffix, 'KL_terminal_initial': kl(final['behavior'], prior['behavior'])})
    base_check = ctx.final_checks()
    result = {'status': STATUS, 'mode': ctx.kind, 'pipeline_count': pipeline_index, 'phase_requests': ledger.used,
              'sample_groups': len(behavior_records), 'updates': access.updates, 'gradient_gate_passed': ctx.gate_passed,
              'initial_adapter_sha256': ctx.initial_hash, 'terminal_adapter_sha256': terminal,
              'evaluation': eval_stats, 'exact_finite_menu_KL': divergences,
              'counter': ctx.counter.values, 'isolation': base_check,
              'query_used_for_training_or_checkpoint_selection': False, 'paid_API_calls': 0}
    save(out/'EXPERIMENT_SUMMARY.json', result)
    return result
