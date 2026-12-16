"""Optional Qwen3.5 text backend. No weight download, network call or model import at CLI startup."""
from __future__ import annotations
from pathlib import Path

from .backend import ENGINEER, MENTOR
from .config import dump, need


def logprobs(torch, base, sample, device, temperature):
    """Only completion tokens receive credit. Recompute the large vocabulary in small blocks."""
    from torch.utils.checkpoint import checkpoint
    prefix, response = sample["prompt_ids"], sample["response_ids"]
    ids = torch.tensor([prefix+response[:-1]], device=device)
    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prefix)-1:]
    need(len(hidden) == len(response), "shifted response alignment failed")
    if "allowed" in sample:
        values = base.lm_head(hidden)[0, sample["allowed"]].float()
        return (values/temperature).log_softmax(-1)[sample["index"]].reshape(1)

    def block(h, target):
        scores = base.lm_head(h).float()/temperature
        return -torch.nn.functional.cross_entropy(scores, target, reduction="none")

    target = torch.tensor(response, device=device)
    return torch.cat([checkpoint(block, h, y, use_reentrant=False)
                      for h, y in zip(hidden.split(32), target.split(32), strict=True)])


class QwenPolicy:
    """Share frozen NF4 weights, never optimizer states, across two disjoint adapters."""
    def __init__(self, cfg):
        import torch
        from transformers import (AutoConfig, AutoTokenizer, BitsAndBytesConfig, GenerationConfig,
                                  Qwen3_5ForCausalLM)
        from peft import get_peft_model, LoraConfig

        self.cfg, self.torch = cfg, torch
        e = cfg.engineer
        need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
        self.device = torch.device("cuda:0")
        torch.manual_seed(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        root = Path(e.model)
        need(root.is_dir(), "offline Qwen3.5-4B snapshot required")
        self.tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        text = AutoConfig.from_pretrained(root, local_files_only=True, trust_remote_code=False).text_config
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        base, info = Qwen3_5ForCausalLM.from_pretrained(
            str(root), config=text, generation_config=GenerationConfig.from_model_config(text),
            local_files_only=True, trust_remote_code=False, output_loading_info=True,
            quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa")
        for key in ("missing_keys", "mismatched_keys", "unexpected_keys"):
            need(not info[key], f"checkpoint mismatch: {key}")
        base.requires_grad_(False)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False
        params = dict(r=e.rank, lora_alpha=2*e.rank, lora_dropout=0., target_modules=["q_proj", "v_proj"],
                      bias="none", task_type="CAUSAL_LM")
        self.net = get_peft_model(base, LoraConfig(**params), adapter_name="engineer")
        roles = ["engineer"]
        if cfg.mentor.level in ("L3", "L4"):
            roles.append("mentor")
            self.net.add_adapter("mentor", LoraConfig(**params))
        self.params, self.optim, self.versions = {}, {}, {}
        for role in roles:
            ps = {k: p for k, p in self.net.named_parameters() if "lora_" in k and f".{role}." in k}
            need(ps and all(p.dtype == torch.float32 for p in ps.values()), "bad LoRA parameter set")
            self.params[role] = ps
            self.versions[role] = 0
            enabled = e.trainable if role == "engineer" else cfg.mentor.level == "L4"
            if enabled:
                lr = e.lr if role == "engineer" else cfg.mentor.lr
                self.optim[role] = torch.optim.AdamW(ps.values(), lr=lr, weight_decay=0., foreach=False)
        self.eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|endoftext|>")}
        self._activate("engineer", False)

    def _activate(self, role, train):
        self.net.set_adapter(role)
        self.net.requires_grad_(False)
        self.net.train(train)
        if train:
            for p in self.params[role].values():
                p.requires_grad_(True)

    def _prompt(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": dump(user)}]
        ids = self.tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                           add_generation_prompt=True, enable_thinking=False)
        need(0 < len(ids) <= self.cfg.engineer.input_tokens,
             f"prompt has {len(ids)} tokens, adjust source/trace limits before a new run")
        return ids

    def _sample(self, role, prefix, key, allowed=None):
        torch, e = self.torch, self.cfg.engineer
        self._activate(role, False)
        gen = torch.Generator(device=self.device).manual_seed(key)
        tokens, sampled, cache = [], [], None
        ids = torch.tensor([prefix], device=self.device)
        with torch.no_grad():
            for _ in range(1 if allowed else e.output_tokens):
                out = self.net(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
                cache = out.past_key_values
                logits = out.logits[0, -1].float()
                if allowed:
                    logits = logits[allowed]
                lp = (logits/e.temperature).log_softmax(-1)
                need(bool(torch.isfinite(lp).all()), "nonfinite logits")
                i = int(torch.multinomial(lp.exp(), 1, generator=gen))
                tok = allowed[i] if allowed else i
                sampled.append(float(lp[i]))
                tokens.append(tok)
                if allowed or tok in self.eos:
                    break
                ids = torch.tensor([[tok]], device=self.device)
        result = dict(prompt_ids=prefix, response_ids=tokens, sampled_logp=sampled, seed=key,
                      version=self.versions[role], role=role,
                      truncated=not allowed and tokens[-1] not in self.eos,
                      text=self.tok.decode(tokens, skip_special_tokens=True))
        if allowed:
            result.update(index=i, allowed=allowed)
        return result

    def propose(self, request, key):
        return self._sample("engineer", self._prompt(ENGINEER, request), key)

    def choose(self, request, key):
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"[:len(request["cards"])]
        tokens = [self.tok.encode(c, add_special_tokens=False) for c in labels]
        need(all(len(v) == 1 for v in tokens) and len(set(v[0] for v in tokens)) == len(labels),
             "ambiguous Mentor labels")
        user = dict(request, cards=[dict(card, label=c) for card, c in zip(request["cards"], labels)])
        return self._sample("mentor", self._prompt(MENTOR, user), key, [v[0] for v in tokens])

    def learn(self, role, weighted):
        torch, opt = self.torch, self.optim[role]
        self._activate(role, True)
        ps = self.params[role]
        opt.zero_grad(set_to_none=True)
        loss, discrepancy = 0., 0.
        branch = {}
        try:
            for index, (row, weight) in enumerate(weighted):
                if role == "engineer" and index == len(weighted)//2:
                    half = {k: p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                            for k, p in ps.items()}
                    branch["A"] = float(sum(v.square().sum() for v in half.values()).sqrt())
                need(row["role"] == role and row["version"] == self.versions[role],
                     "off-policy generation")
                if not weight:
                    continue
                lp = logprobs(torch, self.net.get_base_model(), row, self.device,
                              self.cfg.engineer.temperature)
                gap = float((lp.detach()-lp.new_tensor(row["sampled_logp"])).abs().mean())
                need(gap <= .1, "generation/replay log-probability mismatch")
                discrepancy = max(discrepancy, gap)
                objective = -weight*lp.sum()
                need(bool(torch.isfinite(objective)), "nonfinite objective")
                objective.backward()
                loss += float(objective.detach())
            need(all(p.grad is None for k, p in self.net.named_parameters() if k not in ps),
                 "gradient leaked into another role")
            if role == "engineer":
                branch["B"] = float(sum(((p.grad if p.grad is not None else 0.) - half[k]).square().sum()
                                        for k, p in ps.items()).sqrt())
            norm = float(torch.nn.utils.clip_grad_norm_(ps.values(), 1., error_if_nonfinite=True))
            if norm > 0:
                before = {k: v.detach().clone() for k, v in ps.items()}
                opt.step()
                delta = float(sum((v.detach()-before[k]).square().sum() for k, v in ps.items()).sqrt())
                need(0. < delta < float("inf"), "update produced zero or nonfinite change")
                self.versions[role] += 1
            return dict(loss=loss, norm=norm, updated=bool(norm), delta=delta if norm else 0.,
                        version=self.versions[role], max_mean_logp_error=discrepancy,
                        weighted_branch_norms=branch)
        finally:
            opt.zero_grad(set_to_none=True)
            self._activate(role, False)

    def checkpoint(self, folder):
        params = {r: {k: v.detach().cpu() for k, v in ps.items()} for r, ps in self.params.items()}
        self.torch.save(dict(params=params, versions=self.versions,
                             optim={r: o.state_dict() for r, o in self.optim.items()}), folder/"adapters.pt")

    def restore(self, folder):
        state = self.torch.load(folder/"adapters.pt", map_location="cpu", weights_only=True)
        self.versions = state["versions"]
        with self.torch.no_grad():
            for r, ps in self.params.items():
                need(set(ps) == set(state["params"][r]), "adapter schema mismatch")
                for k, p in ps.items():
                    p.copy_(state["params"][r][k])
        for r, opt in self.optim.items():
            opt.load_state_dict(state["optim"][r])
