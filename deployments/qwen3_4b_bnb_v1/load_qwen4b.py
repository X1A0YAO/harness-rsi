"""Load the pinned Qwen3-4B NF4 base offline and verify local CUDA inference."""
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from download_prequant import DEST, MODEL_ID, REVISION, digest_file as sha256, official

BASE_MODEL_ID = "Qwen/Qwen3-4B"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VERSIONS = {"torch":"2.9.1+cu128","transformers":"4.57.1","safetensors":"0.8.0",
            "peft":"0.17.1","bitsandbytes":"0.48.2","accelerate":"1.11.0"}
MIN_FREE_MIB = 4608

def emit(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False)

def verify_checkpoint():
    inventory = json.loads((HERE/"MODEL_FILES.json").read_text())
    if inventory["model_id"]!=MODEL_ID or inventory["revision"]!=REVISION or Path(inventory["native_path"])!=DEST:
        raise RuntimeError("Checkpoint provenance differs from pinned deployment")
    for entry in inventory["files"]:
        path = DEST/entry["name"]
        if path.stat().st_size != entry["bytes"] or sha256(path)!=entry["sha256"]:
            raise RuntimeError(f"Model file integrity check failed: {path.name}")
    return inventory

def load():
    """Return (model, tokenizer, admission) with the entire model on CUDA 0."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      PYTORCH_ALLOC_CONF="expandable_segments:True")
    inventory = verify_checkpoint()
    actual = {name:importlib.metadata.version(name) for name in VERSIONS}
    if actual!=VERSIONS:
        raise RuntimeError(f"Use the pinned experiment environment: {actual}")
    sys.path.insert(0,str(REPO))
    from bottleneck_diagnostics.resource_load_v1.controller import host_snapshot,headroom_gib
    host = host_snapshot(timeout=10)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free",
          "--format=csv,noheader,nounits"],text=True,timeout=10).splitlines()[0]
    name,total,free=(x.strip() for x in gpu.split(","))
    if headroom_gib(host)<12 or int(free)<MIN_FREE_MIB or name!="NVIDIA GeForce RTX 4060 Ti":
        raise RuntimeError(f"Load admission failed: headroom {headroom_gib(host):.2f} GiB, GPU {gpu}")
    admission={"host":host,"gpu_name":name,"total_mib":int(total),"free_mib":int(free),
               "versions":actual,"model_files_verified":len(inventory["files"])}
    print(json.dumps({"admission":admission}),flush=True)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    path=str(DEST)
    # Match Qwen's official tokenizer and chat template, not the packaging copy.
    metadata=json.loads((HERE.parent/"qwen3_4b_nf4_v1/HUB_TREE.json").read_text())
    assets={"tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","config.json"}
    tokenizer_root=Path("/home/lxy/harness-rsi-models/Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c")
    token_assets={}
    for row in metadata:
        if row["path"] not in assets:
            continue
        item=tokenizer_root/row["path"]
        digest=sha256(item)
        if item.stat().st_size!=row["size"]:
            raise RuntimeError(f"Official tokenizer/config size changed: {item.name}")
        if row.get("lfs"):
            expect=row["lfs"]["oid"]
            got=digest
        else:
            import hashlib
            raw=item.read_bytes()
            expect=row["oid"]
            got=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        if got!=expect:
            raise RuntimeError(f"Official tokenizer/config identity changed: {item.name}")
        token_assets[item.name]=digest
    if set(token_assets)!=assets:
        raise RuntimeError("Official tokenizer/config asset inventory missing")
    admission["official_tokenizer_path"]=str(tokenizer_root)
    admission["official_tokenizer_files"]=token_assets
    tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_root),local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    return model,tokenizer,admission

def smoke():
    start=time.monotonic()
    model,tokenizer,admission=load()
    import torch
    import bitsandbytes as bnb
    from peft import LoraConfig,get_peft_model
    layers=[m for m in model.modules() if isinstance(m,bnb.nn.Linear4bit)]
    if model.config.model_type!="qwen3" or model.config.num_hidden_layers!=36 or not model.is_loaded_in_4bit or not layers:
        raise RuntimeError("Qwen3-4B NF4 structure not verified")
    if any(p.device.type!="cuda" for p in model.parameters()):
        raise RuntimeError("Unexpected CPU/disk offload")
    if any(m.weight.quant_state.quant_type!="nf4" or not m.weight.quant_state.nested for m in layers):
        raise RuntimeError("Unexpected NF4 quantization settings")
    prompt=[{"role":"user","content":"What is 2 + 2? Answer with the single digit."}]
    ids=tokenizer.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    inputs=torch.tensor([ids],dtype=torch.long,device="cuda")
    with torch.inference_mode():
        baseline=model(input_ids=inputs,use_cache=False,logits_to_keep=1).logits
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,target_modules=["q_proj","v_proj"],
                         bias="none",task_type="CAUSAL_LM"),autocast_adapter_dtype=True)
    model.eval().requires_grad_(False)
    named=[p for n,p in model.named_parameters() if "lora_" in n]
    if not named or any(p.dtype!=torch.float32 or not p.is_cuda for p in named):
        raise RuntimeError("Unexpected adapter dtype or device")
    with torch.inference_mode():
        proposed=model(input_ids=inputs,use_cache=False,logits_to_keep=1).logits
        with model.disable_adapter():
            solver=model(input_ids=inputs,use_cache=False,logits_to_keep=1).logits
            output=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                   max_new_tokens=8,do_sample=False,temperature=None,top_k=None,top_p=None)
    model.requires_grad_(False)
    if not all(torch.isfinite(x).all() for x in (baseline,proposed,solver)):
        raise RuntimeError("Nonfinite smoke logits")
    if not torch.equal(baseline,solver) or not torch.equal(baseline,proposed):
        raise RuntimeError("Fresh adapter or Solver isolation changed logits")
    generated=output[0,inputs.shape[1]:].tolist()
    if not generated:
        raise RuntimeError("Empty generation")
    torch.cuda.synchronize()
    emit(HERE/"SMOKE.json",{"status":"PASS","model_id":BASE_MODEL_ID,"artifact":MODEL_ID,"revision":REVISION,"native_path":str(DEST),
        "admission":admission,"quantization":"4-bit NF4 double-quant BF16 SDPA","quantized_linear_layers":len(layers),
        "cuda_only":True,"native_eos_ids":model.generation_config.eos_token_id,
        "lora":{"r":8,"alpha":16,"params":sum(p.numel() for p in named),"dtype":"float32",
                "base_logits_equal_active_fresh_and_disabled":True},
        "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/1024**2,2),
        "peak_reserved_mib":round(torch.cuda.max_memory_reserved()/1024**2,2),
        "prompt_tokens":len(ids),"generated_ids":generated,
        "decoded":tokenizer.decode(generated,skip_special_tokens=True),
        "elapsed_s":round(time.monotonic()-start,2),
        "model_loads":1,"backwards":0,"training_updates":0})

if __name__=="__main__":
    smoke()
