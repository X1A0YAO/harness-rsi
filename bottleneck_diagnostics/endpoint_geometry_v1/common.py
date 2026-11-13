"""Frozen authorization and source checks; no GPU imports."""
import json
from pathlib import Path
from bottleneck_diagnostics.resource_load_v1.controller import digest, dump, host_snapshot, headroom_gib

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
REVIEW=ROOT/'bottleneck_diagnostics/exact_return_review_v1'
OUT=BASE/'execution'
PLAN_SHA='5b776438998e2d21cb707297655d2f47dc588383954b79f574f911dc46b6f23e'

def check():
    assert digest(REVIEW/'PLAN.json')==PLAN_SHA
    plan=json.loads((REVIEW/'PLAN.json').read_text())
    assert all(digest(REVIEW/p)==h for p,h in plan['review_sha256'].items())
    assert all(digest(ROOT/p)==h for p,h in plan['source_snapshot_sha256'].items())
    old=json.loads((ROOT/'bottleneck_diagnostics/resource_load_v1/PLAN.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in old['sources'].items())
    auth=json.loads((BASE/'AUTHORIZATION.json').read_text())
    assert auth['approved'] is True and auth['plan_sha256']==PLAN_SHA
    assert all(digest(ROOT/p)==h for p,h in auth['source_sha256'].items())
    return plan,old,auth
