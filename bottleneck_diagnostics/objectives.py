"""Differentiable full-information objectives; CPU-testable, no model loading."""
import itertools
import torch

STATES = tuple(itertools.product((0, 1), repeat=2))
TARGETS = ((0, 1), (1, 0), (1, 1), (0, 0))


def probabilities_and_correct(logits):
    if logits.shape != (4, 2, 2):
        raise ValueError("Expected all four states, two components, two actions")
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError("Objective logits must use float32 or float64")
    labels = torch.tensor(TARGETS, device=logits.device)
    logp = logits.log_softmax(-1)
    q = logp.exp().gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return logp, q, labels


def objective(logits, method):
    logp, q, labels = probabilities_and_correct(logits)
    if method == "CE":
        return -logp.gather(-1, labels.unsqueeze(-1)).mean()
    if method == "EXACT_J":
        per_state = .7 * q.sum(-1) - .7 + .25 * q.prod(-1)
        return -per_state.mean()
    raise ValueError("Only CE and EXACT_J are diagnostic objectives")


def analytic_gradient(logits, method):
    """Derivative w.r.t. both action logits, matching the specified averaging."""
    logp, q, labels = probabilities_and_correct(logits.detach())
    if method == "CE":
        g1 = (logp.exp()[..., 1] - labels) / 8
    elif method == "EXACT_J":
        g1 = -(2 * labels - 1) * q * (1 - q) * (.7 + .25 * q.flip(-1)) / 4
    else:
        raise ValueError(method)
    return torch.stack((-g1, g1), -1)


def summarize(probabilities):
    """Deterministic monitoring, including 16 explicit toy-reward enumerations."""
    import harness_rsi_4060_smoke as original
    import math
    rows = []
    for state, labels, p in zip(STATES, TARGETS, probabilities):
        q = [p[j][labels[j]] for j in (0, 1)]
        enumerated = sum(p[0][a] * p[1][b] * original.reward(state, (a, b))
                         for a, b in itertools.product((0, 1), repeat=2))
        closed = .7 * sum(q) - .7 + .25 * q[0] * q[1]
        if abs(enumerated - closed) > 1e-12:
            raise AssertionError("Reward enumeration mismatch")
        rows.append({"state": state, "q0": q[0], "q1": q[1],
                     "probabilities": p, "expected_reward": enumerated,
                     "entropy_bits": [-sum(v * math.log2(v) for v in pair if v > 0) for pair in p]})
    discrimination = []
    for j in (0, 1):
        correct1 = [p[j][1] for p, t in zip(probabilities, TARGETS) if t[j] == 1]
        correct0 = [p[j][1] for p, t in zip(probabilities, TARGETS) if t[j] == 0]
        discrimination.append(sum(correct1) / len(correct1) - sum(correct0) / len(correct0))
    min_q = min(r[k] for r in rows for k in ("q0", "q1"))
    j_value = sum(r["expected_reward"] for r in rows) / 4
    return {"J": j_value, "states": rows, "min_correct_probability": min_q,
            "discrimination": discrimination,
            "mean_entropy_bits": sum(sum(r["entropy_bits"]) for r in rows) / 8,
            "positive_control_checkpoint": min_q >= .8 and j_value >= .58 - 1e-12}
