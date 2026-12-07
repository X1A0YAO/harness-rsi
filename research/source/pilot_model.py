"""Single local NF4 base and two independently checkpointed, on-policy LoRA states."""

import contextlib
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "autoresearch")]

from h5_paired_run import DEST, Engine as BaseEngine
from roles import Roles
import rloo_context20_policy as policy
from objectives import advantages
from tool_protocol import TOOLS


class GateError(RuntimeError):
    pass


def save_json(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    partial.replace(path)


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


class Budget:
    def __init__(self, root, limits):
        self.root, self.limits = root, limits
        self.started = time.monotonic()
        self.counts = {key: 0 for key in limits if key != "wall_seconds"}
        self.started_training = False

    def increments(self, **counts):
        wall = self.limits["wall_seconds"] if self.started_training else min(self.limits["wall_seconds"], 900)
        if time.monotonic() - self.started >= wall:
            raise GateError("wall budget exhausted")
        for key, amount in counts.items():
            if self.counts[key] + amount > self.limits[key]:
                raise GateError(f"budget exhausted: {key}")
            if key == "updates" and not self.started_training:
                raise GateError("updates forbidden in preflight")
        for key, amount in counts.items():
            self.counts[key] += amount
        return self.counts

    def increment(self, key):
        return self.increments(**{key: 1})[key]

    def receipt(self):
        return {"counts": self.counts.copy(), "elapsed_seconds": time.monotonic() - self.started,
                "training_started": self.started_training}


class TokenBridge:
    """Keep native tool markers and strip only the actually generated EOS."""

    def __init__(self, tokenizer, eos):
        self.tokenizer, self.eos = tokenizer, eos
        self.tools = False

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, tools=TOOLS if self.tools else None, **kwargs)

    def decode(self, ids, **_kwargs):
        sequence = ids[:-1] if ids and ids[-1] in self.eos else ids
        return self.tokenizer.decode(sequence, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def file_cache_advice():
    before = Path("/proc/meminfo").read_text().splitlines()
    receipt = json.loads((DEST / "SOURCE_RECEIPT.json").read_text())
    candidates = [name for name in receipt["files"] if name.endswith(".safetensors")]
    assert len(candidates) == 2
    for name in candidates:
        path = DEST / name
        assert path.resolve().parent == DEST.resolve() and not path.is_symlink()
        assert path.stat().st_size == receipt["files"][name]["bytes"]
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    after = Path("/proc/meminfo").read_text().splitlines()
    return {"cached_before": next(line for line in before if line.startswith("Cached:")),
            "cached_after": next(line for line in after if line.startswith("Cached:")), "shards": sorted(candidates)}


class Model(BaseEngine):
    def __init__(self, output, caps, budget):
        self.budget, self.last_check, self.own_role = budget, None, None
        super().__init__(output, caps)
        self.torch.cuda.synchronize()
        gc.collect()
        save_json(output / "MODEL_CACHE_ADVICE.json", file_cache_advice())
        self.guard(force=True)
        self.tokenizer = TokenBridge(self.tokenizer, self.eos)
        self.pad_id = self.tokenizer.eos_token_id

    def guard(self, force=False):
        self.budget.increments()
        now = time.monotonic()
        if force or self.last_check is None or now - self.last_check >= 20:
            host = self.host_snapshot(timeout=10)
            append(self.out / "HOST_RUNTIME.jsonl", host)
            self.last_check = now
            floor = 12 if not self.budget.counts["model_loads"] else 4
            if self.headroom_gib(host) < floor:
                raise GateError(f"Windows host commit below {floor} GiB")

    def add(self, count):
        self.guard()
        if count == "proposer_requests":
            self.budget.increments(all_requests=1, **{f"{self.own_role}_requests": 1})
        else:
            self.budget.increment(count)

    def attach_roles(self, seed):
        from peft import LoraConfig, get_peft_model
        from peft.tuners.lora.layer import LoraLayer

        torch = self.torch
        torch.manual_seed(seed + 1)
        self.model = get_peft_model(self.model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0., target_modules=["q_proj", "v_proj"],
            bias="none", task_type="CAUSAL_LM"), autocast_adapter_dtype=True)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.roles = Roles(torch, self.model)
        self.params = self.roles.params
        self.model.register_forward_pre_hook(lambda *_: self.roles.check())
        engineer = self.capture(None)
        torch.manual_seed(seed + 2)
        with torch.no_grad():
            for layer in self.model.modules():
                if isinstance(layer, LoraLayer):
                    layer.reset_lora_parameters("default", init_lora_weights=True)
        self.roles.freeze()
        solver = self.capture(None)
        assert engineer["sha"] != solver["sha"]
        assert all(torch.count_nonzero(value).item() == 0 for role in (engineer, solver)
                   for key, value in role["weights"].items() if "lora_B" in key)
        assert all(p.dtype == torch.float32 and p.is_cuda for p in self.params)
        return solver, engineer

    def capture(self, optimizer):
        from peft import get_peft_model_state_dict
        state = get_peft_model_state_dict(self.model)
        return {"sha": self.adapter_sha(), "weights": {key: value.detach().cpu().clone() for key, value in state.items()},
                "optimizer": None if optimizer is None else cpu_copy(self.torch, optimizer.state_dict())}

    def select(self, state):
        from peft import set_peft_model_state_dict
        if self.adapter_sha() != state["sha"]:
            set_peft_model_state_dict(self.model, state["weights"])
        self.roles.freeze()
        assert self.adapter_sha() == state["sha"]

    def checkpoint(self, folder, solver, engineer):
        from safetensors.torch import save_file
        folder.mkdir()
        for name, role in (("solver", solver), ("engineer", engineer)):
            save_file(role["weights"], folder / f"{name}.safetensors")
            self.torch.save(role["optimizer"], folder / f"{name}_optimizer.pt")
        self.torch.save({"cpu": self.torch.get_rng_state(), "cuda": self.torch.cuda.get_rng_state_all()}, folder / "rng.pt")
        save_json(folder / "IDENTITY.json", {"solver": solver["sha"], "engineer": engineer["sha"]})

    @contextlib.contextmanager
    def request(self, name, width, tools):
        previous = policy.OUTPUT
        self.tokenizer.tools = tools
        policy.OUTPUT = width
        self.own_role = name
        try:
            yield
        finally:
            self.own_role = None
            self.tokenizer.tools = False
            policy.OUTPUT = previous

    def sample(self, messages, seed, name, role, width, tools=False):
        torch = self.torch
        with self.request(role, width, tools):
            if self.budget.counts["new_tokens"] + width > self.budget.limits["new_tokens"]:
                raise GateError("insufficient remaining token quota for request")
            ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if not ids or len(ids) > self.caps["prompt_tokens"]:
                raise GateError(f"prompt limit: {name} {len(ids)}")
            if self.budget.counts["input_tokens"] + len(ids) > self.budget.limits["input_tokens"]:
                raise GateError("input token cap")
            self.budget.increments(input_tokens=len(ids))
            append(self.out / "REQUESTS.jsonl", {"status": "started", "key": name, "role": role,
                "seed": seed, "max_new_tokens": width, "prompt_tokens": len(ids), "messages": messages})
            if role != "mentor":
                result = policy.draw(self, messages, seed, name)
                assert result["prompt_ids"] == ids
            else:
                self.add("proposer_requests")
                rng = torch.Generator(device="cpu").manual_seed(seed)
                uniforms = torch.rand(width, generator=rng, device="cpu").cuda()
                with self.roles.use("solver", grad=False), torch.inference_mode():
                    tokens = policy.draft(self, ids, uniforms, width)
                self.budget.increments(new_tokens=len(tokens))
                result = {"seed": seed, "prompt_ids": ids, "completion_ids": tokens,
                          "text": self.tokenizer.decode(tokens), "truncated": tokens[-1] not in self.eos}
        append(self.out / "REQUESTS.jsonl", {"status": "finished", "role": role, "width": width,
                                          "adapter": None if role == "mentor" else self.adapter_sha(),
                                          "key": name, **result})
        return result

    def gradient(self, state, bundles, rewards, width, audit, diagnostic=False):
        torch = self.torch
        self.select(state)
        gains = advantages(rewards, "rloo") if not diagnostic else torch.ones(1)
        audit.update(advantage=gains.tolist() if not diagnostic else None,
                     nonzero=int(torch.count_nonzero(gains)) if not diagnostic else None,
                     parity=[], gradient_norm=0., delta=0., before=state["sha"], after=state["sha"], updated=False)
        if not bool(torch.count_nonzero(gains)):
            return state
        optimizer = torch.optim.AdamW(self.params, lr=1e-4, weight_decay=0., foreach=False, fused=False)
        if state["optimizer"] is not None:
            optimizer.load_state_dict(state["optimizer"])
        optimizer.zero_grad(set_to_none=True)
        try:
            with self.request(None, width, False), self.roles.use("proposer", grad=True):
                for gain, samples in zip(gains, bundles, strict=True):
                    if not float(gain):
                        continue
                    for sample in samples:
                        row = policy.seal(sample, 0., state["sha"])
                        row.verify(state["sha"])
                        value, stat = policy.aligned(self, row)
                        audit["parity"].append(stat)
                        objective = -value.mean() if diagnostic else -value.sum() * (float(gain) / len(gains))
                        if not bool(torch.isfinite(objective)):
                            raise GateError("nonfinite policy objective")
                        self.add("backwards")
                        objective.backward()
                allowed_ids = {id(p) for p in self.params}
                if any(param.grad is not None for param in self.model.parameters() if id(param) not in allowed_ids):
                    raise GateError("gradient on frozen base")
                if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.params):
                    raise GateError("missing or nonfinite adapter gradient")
                norm = float(torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True))
                audit["gradient_norm"] = norm
                if diagnostic:
                    if norm <= 0 or self.adapter_sha() != state["sha"]:
                        raise GateError("incorrect no-update gradient probe")
                    return state
                if norm <= 0:
                    return state
                self.guard()
                self.budget.increment("updates")
                optimizer.step()
                next_state = self.capture(optimizer)
                delta = math.sqrt(sum(float((value - state["weights"][name]).square().sum())
                                      for name, value in next_state["weights"].items()))
                if not math.isfinite(delta) or delta <= 0 or next_state["sha"] == state["sha"]:
                    raise GateError("invalid or unchanged adapter update")
                audit.update(after=next_state["sha"], delta=delta, updated=True)
                return next_state
        finally:
            optimizer.zero_grad(set_to_none=True)
            assert not any(param.requires_grad for param in self.model.parameters())


def cpu_copy(torch, value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_copy(torch, item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(torch, item) for item in value]
    return copy.deepcopy(value)
