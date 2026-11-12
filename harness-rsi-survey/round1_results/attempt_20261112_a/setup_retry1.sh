#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Proj/harness-rsi-survey
exec > >(tee round1_results/attempt_20261112_a/setup_retry1.log) 2>&1
export UV_LINK_MODE=copy
date -Iseconds
echo 'One bounded source-routing repair after the original official-index dependency download was excessively slow. No version changes.'
timeout 1200 /home/lxy/.local/bin/uv pip install --python .venv-round1/bin/python 'torch @ https://download.pytorch.org/whl/cu128/torch-2.9.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl' --index-url https://pypi.org/simple
timeout 600 /home/lxy/.local/bin/uv pip install --python .venv-round1/bin/python transformers==4.57.1 peft==0.17.1 accelerate==1.11.0 bitsandbytes==0.48.2
.venv-round1/bin/python -c 'import torch,sys,importlib.metadata as m,json; print(json.dumps({"python":sys.version,"packages":{n:m.version(n) for n in ["torch","transformers","peft","accelerate","bitsandbytes"]},"torch_cuda":torch.version.cuda,"cuda_available":torch.cuda.is_available(),"bf16":torch.cuda.is_bf16_supported(),"gpu":torch.cuda.get_device_name(0),"capability":torch.cuda.get_device_capability(0),"memory_free_total":torch.cuda.mem_get_info()},indent=2)); assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); x=torch.ones(4,device="cuda",dtype=torch.bfloat16); print("CUDA tensor:",x)' | tee round1_results/attempt_20261112_a/cuda_probe.log
/home/lxy/.local/bin/uv pip freeze --python .venv-round1/bin/python > round1_results/DEPENDENCIES.txt
