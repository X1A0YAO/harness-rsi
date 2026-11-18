"""Assistant-completion maximum likelihood, with chunked vocabulary projection."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def encode(tokenizer, prompt, reply, max_prompt, max_answer):
    prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    completion = tokenizer.encode(reply, add_special_tokens=False) + [tokenizer.eos_token_id]
    if not prefix or not 1 < len(completion) <= max_answer or len(prefix) > max_prompt:
        raise ValueError("Demonstration outside fixed token budget")
    if any(tok in tokenizer.all_special_ids for tok in completion[:-1]):
        raise ValueError("Unexpected special token in demonstration")
    return prefix, completion

def response_loss(model, prefix, completion):
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = next(causal.parameters()).device
    inputs = torch.tensor([prefix + completion[:-1]], device=device)
    labels = torch.tensor(completion, device=device)
    states = causal.model(input_ids=inputs, use_cache=False, return_dict=True).last_hidden_state
    states = states[0, len(prefix) - 1:]
    def project(h, y):
        return F.cross_entropy(causal.lm_head(h).float(), y, reduction="sum")
    chunks = zip(states.split(16), labels.split(16))
    return sum(checkpoint(project, h, y, use_reentrant=False) for h,y in chunks) / len(completion)

def step(engine, optimizer, prefix, completion):
    torch = engine.torch
    before = engine.adapter_sha()
    optimizer.zero_grad(set_to_none=True)
    with engine.roles.use("proposer", grad=True):
        engine.add("teacher_forwards")
        value = response_loss(engine.model, prefix, completion)
        if not torch.isfinite(value):
            raise RuntimeError("Nonfinite SFT loss")
        engine.add("backwards")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(engine.params, 1.0, error_if_nonfinite=True)
        if float(norm) <= 0:
            raise RuntimeError("Zero SFT gradient")
        engine.add("updates")
        optimizer.step()
    after = engine.adapter_sha()
    if after == before or not all(torch.isfinite(p).all() for p in engine.params):
        raise RuntimeError("SFT failed to produce a finite weight change")
    return {"loss": float(value.detach()), "grad_norm": float(norm), "completion_tokens": len(completion),
            "adapter_before": before, "adapter_after": after}

