"""Auditable finite-menu delta, not a new actor action space or causal attribution."""
SLOTS = ('draft_instruction', 'review_instruction')
ALLOWED = (('DRAFT_BASE', 'DRAFT_QUANTITIES', 'DRAFT_EQUATION'),
           ('REVIEW_BASE', 'REVIEW_RECOMPUTE', 'REVIEW_UNITS'))

def delta(parent, candidate):
    if set(parent) != set(SLOTS) or set(candidate) != set(SLOTS):
        raise ValueError('Closed two-slot configuration required')
    for s, choices in zip(SLOTS, ALLOWED):
        if parent[s] not in choices or candidate[s] not in choices:
            raise ValueError('Unknown registered operation')
    changes = [{'component': s, 'from': parent[s], 'to': candidate[s]} for s in SLOTS if parent[s] != candidate[s]]
    return {'edits': changes, 'edit_count': len(changes), 'preserved_components': [s for s in SLOTS if parent[s] == candidate[s]],
            'semantic_claim': 'registered configuration delta only; no inferred causal label'}

if __name__ == '__main__':
    import itertools, json
    from pathlib import Path
    count = 0
    for p in itertools.product(*ALLOWED):
        for c in itertools.product(*ALLOWED):
            parent, candidate = dict(zip(SLOTS,p)), dict(zip(SLOTS,c))
            view = delta(parent,candidate)
            applied = dict(parent)
            for e in view['edits']:
                assert applied[e['component']] == e['from']
                applied[e['component']] = e['to']
            assert applied == candidate and view['edit_count']+len(view['preserved_components']) == 2
            count += 1
    with (Path(__file__).parent/'EDIT_VIEW_CPU.json').open('x') as f:
        json.dump({'status':'PASS_81_REGISTERED_DELTA_RECONSTRUCTIONS','cases':count,
                   'model_calls':0,'updates':0,'actor_prompt_or_policy_modified':False},f)
