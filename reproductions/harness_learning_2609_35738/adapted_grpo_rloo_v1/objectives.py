"""GRPO clipped token objective and full-sequence, unnormalised RLOO PG."""
import torch

def advantages(rewards, method):
    r = torch.as_tensor(rewards, dtype=torch.float64)
    if r.ndim != 1 or len(r) < 2 or not torch.isfinite(r).all():
        raise ValueError('finite K>=2 vector required')
    if method not in ('grpo','rloo'):raise ValueError(method)
    if bool((r==r[0]).all()):return torch.zeros_like(r)
    if method == 'grpo':
        # verl 06449b8: torch.std() uses sample standard deviation; epsilon=1e-6.
        a = (r-r.mean()) / (r.std()+1e-6)
    elif method == 'rloo':
        a = r - (r.sum()-r)/(len(r)-1)
    else:
        raise ValueError(method)
    return a

def loss(new, old, mask, a, method, clip=0.2):
    if new.shape != old.shape or new.shape != mask.shape or new.ndim != 2:
        raise ValueError('K x T aligned token tensors required')
    if a.numel() != new.shape[0] or not (mask.sum(1)>0).all():
        raise ValueError('nonempty completion and K advantages required')
    if not torch.isfinite(new[mask.bool()]).all() or not torch.isfinite(old[mask.bool()]).all():
        raise ValueError('finite scored tokens required')
    a = a.to(new.device, new.dtype)
    if method == 'grpo':
        ratio = torch.exp((new-old).clamp(-20,20))
        terms = torch.maximum(-a[:,None]*ratio,
                              -a[:,None]*ratio.clamp(1-clip,1+clip))
        # verl vanilla PPO additionally uses dual_clip=3 for negative advantages.
        terms = torch.where(a[:,None]<0, torch.minimum(-a[:,None]*3.,terms),terms)
        # verl default loss_agg_mode='token-mean'; unequal sequence lengths matter.
        return (terms*mask).sum()/mask.sum()
    if method == 'rloo':
        # Exactly one update of on-policy samples; no epochs/replay/length averaging.
        return -(a*(new*mask).sum(1)).mean()
    raise ValueError(method)

def sampling_support(logits, temperature=0.6, top_k=20, top_p=0.95):
    """Indices retained by top-k then nucleus; immutable support saved per token."""
    values, indices = torch.topk(logits.float()/temperature, min(top_k,logits.numel()))
    probs = values.softmax(-1)
    keep = probs.cumsum(-1)-probs < top_p
    return indices[keep]

def sampled_logp(logits, token, support, temperature=0.6):
    support = torch.as_tensor(support, device=logits.device, dtype=torch.long)
    loc = (support == token).nonzero().flatten()
    if len(loc) != 1: raise ValueError('sample outside recorded behavior support')
    return (logits.float()[support]/temperature).log_softmax(-1)[loc[0]]
