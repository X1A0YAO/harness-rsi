"""Reviewed positive controls. All GPU work is behind an exact-plan approval check."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--check-plan", action="store_true")
    mode.add_argument("--approval-file")
    parser.add_argument("--test-output")
    args = parser.parse_args()
    if args.self_test:
        if not args.test_output:
            parser.error("--self-test requires a new --test-output directory")
        from bottleneck_diagnostics.test_cpu import run_tests
        print(json.dumps(run_tests(args.test_output), indent=2))
    elif args.check_plan:
        from bottleneck_diagnostics.contract import load_plan
        plan = load_plan()
        print(json.dumps({"status": "READY_PENDING_APPROVAL", "run_id": plan["run_id"],
                          "max_updates": plan["max_total_updates"], "model_loaded": False}))
    else:
        from bottleneck_diagnostics.contract import validate_approval
        plan = validate_approval(args.approval_file)
        # Import Torch/Transformers/GPU runtime only after validating the approval.
        from bottleneck_diagnostics.runtime import execute
        execute(plan, args.approval_file)


if __name__ == "__main__":
    main()
