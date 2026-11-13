"""CPU mathematical and admission tests. No Qwen, optimizer or CUDA work."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def run_tests(output):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from .objectives import STATES, TARGETS, analytic_gradient, objective, summarize
    from .contract import ROOT, SOURCES, ORDER, RUN_ID, check_approval_record, expected_fields, new_output, sha
    import harness_rsi_4060_smoke as original
    folder = new_output(output)
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    checks = []
    assert all(original.targets(s) == t for s, t in zip(STATES, TARGETS))
    assert original.reward((0, 0), (None, None)) == 0
    assert original.reward((0, 0), (None, 1)) != original.reward((0, 0), (0, 1))
    checks.append("canonical labels and original None deletion semantics")
    generator = torch.Generator(device="cpu").manual_seed(42)
    cases = [("uniform", torch.zeros(4, 2, 2, dtype=torch.float64)),
             ("synthetic", torch.randn(4, 2, 2, generator=generator, dtype=torch.float64)),
             ("extreme", 8 * torch.randn(4, 2, 2, generator=generator, dtype=torch.float64))]
    provenance = []
    for seed in (42, 43, 44):
        for arm in ("S0", "S3"):
            path = ROOT / f"round2_ppo_kl_pilot/runs/seed{seed}/{arm}_main/summary.json"
            data = json.loads(path.read_text())
            p = [r["probabilities"] for r in data["final"]["states"]]
            cases.append((f"round2_{arm}_{seed}", torch.tensor(p, dtype=torch.float64).log()))
            provenance.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    path = ROOT / "round2_ppo_kl_pilot/runs/seed42/S0_main/config.json"
    data = json.loads(path.read_text())
    cases.append(("initial", torch.tensor([r["probabilities"] for r in data["initial"]["states"]], dtype=torch.float64).log()))
    provenance.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    max_fd = 0.
    max_enumeration = 0.
    for name, tensor in cases:
        for method in ("CE", "EXACT_J"):
            x = tensor.clone().requires_grad_()
            value = objective(x, method)
            grad = torch.autograd.grad(value, x)[0]
            analytic = analytic_gradient(x, method)
            assert torch.max(torch.abs(grad - analytic)) < 1e-12
            if method == "EXACT_J":
                p = x.softmax(-1)
                enumerated = -sum(p[k, 0, a] * p[k, 1, b] * original.reward(s, (a, b))
                                  for k, s in enumerate(STATES) for a in (0, 1) for b in (0, 1)) / 4
                g_enum = torch.autograd.grad(enumerated, x)[0]
                error = max(abs(float(value-enumerated)), float((grad-g_enum).abs().max()))
                max_enumeration = max(max_enumeration, error)
                assert error < 1e-12
            for k in range(4):
                for j in (0, 1):
                    for a in (0, 1):
                        up = tensor.clone(); down = tensor.clone()
                        up[k, j, a] += 1e-5; down[k, j, a] -= 1e-5
                        fd = float((objective(up, method)-objective(down, method))/2e-5)
                        max_fd = max(max_fd, abs(fd-float(grad[k, j, a])))
                        assert abs(fd-float(grad[k, j, a])) < 5e-8, (name, method, k, j, a)
            shifted = (tensor + torch.randn(4, 2, 1, generator=generator, dtype=torch.float64)).requires_grad_()
            shifted_grad = torch.autograd.grad(objective(shifted, method), shifted)[0]
            assert abs(float(objective(shifted, method)-value)) < 1e-12
            assert torch.max(abs(shifted_grad-grad)) < 1e-12
            # A tiny explicit descent perturbation is a local gradient direction test,
            # not a trained model or an additional experimental optimizer run.
            assert objective(tensor-1e-4*grad, method) <= value + 1e-14
    checks.append("both objectives:10 CPU logit tables, analytic/FD gradients, sign, shift invariance, exact reward enumeration")
    for method in ("CE", "EXACT_J"):
        theta = torch.randn(5, generator=generator, dtype=torch.float64, requires_grad=True)
        jacobian = torch.randn(5, 16, generator=generator, dtype=torch.float64)
        logits = (theta @ jacobian).reshape(4, 2, 2)
        actual = torch.autograd.grad(objective(logits, method), theta)[0]
        expected = jacobian @ analytic_gradient(logits, method).flatten()
        assert torch.max(abs(actual-expected)) < 1e-12
    checks.append("shared CPU parameter Jacobian chain rule and loss averaging /8 versus /4")
    correct = [[[.8 if a == t[j] else .2 for a in (0, 1)] for j in (0, 1)] for t in TARGETS]
    metrics = summarize(correct)
    assert metrics["positive_control_checkpoint"] and abs(metrics["J"]-.58) < 1e-12
    hidden_error = [[[1. if a == t[j] else 0. for a in (0, 1)] for j in (0, 1)] for t in TARGETS]
    hidden_error[0][0] = [.7, .3]
    metrics = summarize(hidden_error)
    assert metrics["J"] > .58 and not metrics["positive_control_checkpoint"]
    common_zero = [[[.9, .1], [.9, .1]] for _ in STATES]
    assert summarize(common_zero)["discrimination"] == [0., 0.]
    checks.append("success requires all8 correct probabilities; common output bias has zero discrimination")
    assert sum(v[2] for v in ORDER) == 98
    assert [v[2] for v in ORDER] == [1, 48, 1, 48]
    assert expected_fields()["seed"] == 42 and expected_fields()["permission_state"] == "PENDING_HUMAN_APPROVAL"
    for malformed in ({}, {"approved": False}, {"approved": True, "contract_sha256": "wrong"},
                      {"approved": True, "contract_sha256": "test", "run_id": RUN_ID, "max_total_updates": 99}):
        try:
            check_approval_record(malformed, "test")
        except PermissionError:
            pass
        else:
            raise AssertionError("Unauthorized/mismatched record accepted")
    with tempfile.TemporaryDirectory() as tmp:
        sentinel = Path(tmp) / "existing"
        sentinel.mkdir(); (sentinel / "keep.txt").write_text("unchanged")
        try:
            new_output(sentinel)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Output overwrite accepted")
        assert (sentinel / "keep.txt").read_text() == "unchanged"
    checks.append("fixed seed/98updates, approval denial, mismatched scope rejection, no overwrite")
    child = '''import json,sys
import harness_rsi_bottleneck_diagnostics as runner
sys.argv=["runner","--approval-file","nonexistent-human-approval.json"]
try:
    runner.main()
except Exception as e:
    print(json.dumps({"rejected":True,"error":type(e).__name__,"torch_imported":"torch" in sys.modules,"gpu_runtime_imported":"bottleneck_diagnostics.runtime" in sys.modules}))
else:
    raise AssertionError("Unapproved execution did not fail")
'''
    rejected = json.loads(subprocess.check_output([sys.executable, "-c", child], cwd=ROOT, text=True))
    assert rejected["rejected"] and not rejected["torch_imported"] and not rejected["gpu_runtime_imported"]
    checks.append("unapproved CLI rejects before importing Torch or GPU runtime in a fresh process")
    for path in SOURCES:
        if path.endswith(".py"):
            compile((ROOT / path).read_text(encoding="utf-8"), path, "exec")
    assert not torch.cuda.is_initialized()
    result = {"status": "PASS", "scope": "CPU_OBJECTIVE_AND_ADMISSION_ONLY",
              "cuda_initialized": False, "Qwen_loaded": False, "optimizer_updates": 0,
              "logit_tables": len(cases), "finite_difference_coordinates": len(cases)*2*16,
              "max_finite_difference_error": max_fd, "max_enumeration_value_or_gradient_error": max_enumeration,
              "checks": checks, "source_sha256": {p: sha(ROOT/p) for p in SOURCES},
              "historical_inputs": provenance, "unapproved_child": rejected}
    (folder / "CPU_GATE.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = ["# Bottleneck implementation validation", "", "**CPU PASS; GPU NOT RUN. Approval still pending.**", "",
              f"{len(cases)} logit tables, {len(cases)*2*16} central finite-difference coordinates.",
              f"Max FD error={max_fd:.3e}; max enumeration/gradient error={max_enumeration:.3e}.", "",
              "No Qwen loading, CUDA initialization or experimental optimizer updates. Cached policy probabilities are inputs, not new model inference.", ""]
    report += ["- " + c for c in checks]
    report += ["", "The eight-forward combined GPU graph, VRAM feasibility, saved adapters and real optimizer behavior have not been validated. The proposed one-update gates are required only after human approval. CPU PASS is not a GPU gate or a successful positive-control result.", ""]
    (folder / "VALIDATION_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return {k: v for k, v in result.items() if k not in ("historical_inputs", "source_sha256")}
