"""Deferred teacher-forced sequence scoring. No model load, optimizer or runtime CLI."""


def sequence_energy(model, prompt_ids, completion_ids, *, eos_id, device, trace=lambda row: None):
    import torch
    if not prompt_ids or not 1 <= len(completion_ids) <= 16 or completion_ids[-1] != eos_id or eos_id in completion_ids[:-1]:
        raise ValueError('Nonempty prompt and canonical completion ending in exactly one EOS')
    tokens = list(prompt_ids) + list(completion_ids[:-1])
    if len(tokens) > 2048 or any(type(x) is not int or x < 0 for x in tokens + list(completion_ids)):
        raise ValueError('2048 input and integer token envelope; no truncation')
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    m = len(completion_ids)
    trace({'kind': 'Proposer_teacher_forward_attempt', 'input_tokens': len(tokens), 'completion_tokens': m, 'logits_to_keep': m})
    output = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=m, return_dict=True)
    z = output.logits
    if z.ndim != 3 or z.shape[0] != 1 or z.shape[1] != m:
        raise RuntimeError('Last-m teacher-forced logit shape')
    if not bool(torch.isfinite(z).all()):
        raise RuntimeError('Nonfinite logits')
    target = torch.tensor(completion_ids, dtype=torch.long, device=device)
    if int(target.max()) >= z.shape[-1]:
        raise ValueError('Completion outside vocabulary')
    # Preserve fp64 for CPU derivative checking; production requires float32 logits.
    logits = z[0] if z.dtype == torch.float64 else z[0].float()
    value = torch.log_softmax(logits, dim=-1).gather(1, target[:, None]).sum()
    if not bool(torch.isfinite(value)):
        raise RuntimeError('Nonfinite sequence energy')
    trace({'kind': 'Proposer_teacher_forward_complete', 'input_tokens': len(tokens), 'completion_tokens': m})
    return value


def selected_loss(energies, actions, rewards):
    from menu_policy import coefficients
    terms = coefficients(actions, rewards)
    if not terms:
        # Caller must explicitly supply a scalar with a grad path for zero-credit steps.
        if not energies:
            raise ValueError('Zero-credit backward requires an explicit anchored scalar')
        return next(iter(energies.values())) * 0
    if set(energies) != set(terms):
        raise ValueError('Exactly the selected nonzero coefficients, no sampled-softmax denominator')
    return sum(energies[key] * weight for key, weight in terms.items())
