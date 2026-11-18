"""Check actual tokenizer, official patch interface, and masked CE gradients without CUDA."""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "adapted_grpo_rloo_v1"
sys.path.insert(0, str(PREVIOUS))
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, get_peft_model
from common import UP, read
from demonstrations import proposals
from executor import evaluate
from experiment import messages, realise
from roles import Roles
from sft import encode, response_loss
from run import checkpoint, restore

class ScriptedSolver:
    def guard(self):
        pass
    def solver(self, *args):
        return "A reply without an answer"
 
def main():
    import tempfile
    from types import SimpleNamespace
    from roles import parameter_hash
    import reasoning_gym
    from harness_evolve.utils import rg_patches
    rg_patches.apply()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    os.environ.update(read(PREVIOUS / "CONFIG.json")["prompt_environment"])
    parent = (UP / "harness_evolve/seeds/reasoning_gym_baseline.py").read_text()
    feedback = read(PREVIOUS / "real_execution/feedback_maze_scores.json")
    entries = read(PREVIOUS / "DATA.json")["maze"]["feedback"]["entries"]
    prompt = messages("maze", parent, feedback, entries)
    tok = AutoTokenizer.from_pretrained(read(PREVIOUS / "MODEL_SPEC.json")["native_path"],
                                        local_files_only=True, trust_remote_code=False)
    dataset = reasoning_gym.create_dataset("maze", seed=802345, size=2)
    with tempfile.TemporaryDirectory() as tmp:
        for i, draft in enumerate(proposals(parent)):
            parsed, status, detail = realise(draft, parent)
            assert status == "ok", detail
            assert parsed.candidate_code != parent and not parsed.explicit_noop
            prefix, completion = encode(tok, prompt, draft, 6144, 768)
            metrics = evaluate(parsed.candidate_code, "maze", [dataset[0], dataset[1]],
                               ScriptedSolver(), Path(tmp), f"demo{i}", 42)
            assert metrics["successes"] == 2 and metrics["n_err"] == 0
            assert completion[-1] == tok.eos_token_id
            print(f"CPU demo {i}: {len(prefix)} prompt tokens, {len(completion)} completion tokens, "
                  "official parser and separate executor passed on CPU fixtures.")
        model = get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, attention_dropout=0.)), LoraConfig(r=2, lora_alpha=4,
            target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
        roles = Roles(torch, model)
        prefix, completion = [1, 8, 13], [4, 11, 2]
        with roles.use("proposer", grad=True):
            ours = response_loss(model, prefix, completion)
            logits = model(input_ids=torch.tensor([prefix+completion[:-1]]), use_cache=False).logits
            ref = F.cross_entropy(logits[0, len(prefix)-1:].float(), torch.tensor(completion))
            torch.testing.assert_close(ours, ref, atol=1e-6, rtol=1e-6)
            our_grad = torch.autograd.grad(ours, roles.params, retain_graph=True)
            ref_grad = torch.autograd.grad(ref, roles.params)
            for a, b in zip(our_grad, ref_grad):
                torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
            assert any(g.abs().sum() > 0 for g in our_grad)
        e = SimpleNamespace(model=model, roles=roles, torch=torch,
                            adapter_sha=lambda: parameter_hash(torch,model,True))
        saved = checkpoint(e, Path(tmp), "actual_peft")
        with torch.no_grad():
            roles.params[0].add_(1)
        restore(e, Path(tmp)/"actual_peft", saved)
        assert e.adapter_sha()==saved["adapter_sha256"]
        assert not torch.cuda.is_initialized() and not any(p.requires_grad for p in model.parameters())
    print("PASS: official patch execution, actual tokenizer, masked CE value and gradients, PEFT round-trip.")
 
if __name__ == "__main__":
    main()

