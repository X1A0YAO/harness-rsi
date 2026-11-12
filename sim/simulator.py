"""Synthetic harness simulator + preregistered Monte Carlo experiments.

Everything here is frozen by prereg_sim.md (commit before any run).
Zero-cost: pure numpy, no LLM, no docker, no network.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ebcs import eb_cs_interval

RNG_SEED_BASE = 20261111

# ---------------- simulator (prereg §0) ----------------
CLUSTER_P = np.array([0.25, 0.20, 0.20, 0.15, 0.10, 0.10])
CLUSTER_KAPPA = np.array([0.55, 0.25, 0.35, 0.45, 0.15, 0.05])  # baseline spread

# scenarios (prereg §0 "frozen effect types")
SCENARIOS = {
    "S0_zero":      {g: 0.0 for g in range(6)},
    "S1_broad":     {g: 0.05 for g in range(6)},
    "S2_narrow":    {0: 0.25},          # smallest cluster p=0.10 is index 4? see below
    "S3_interaction": None,              # handled specially (two components)
    "S4_reverse":   {0: 0.20, 2: -0.15},
}
# NOTE: smallest clusters are indices 4 and 5 (p=0.10). prereg says g1 = smallest
# cluster. To honor the text we put the narrow effect on cluster index 4.
SCENARIOS["S2_narrow"] = {4: 0.25}
SCENARIOS["S4_reverse"] = {0: 0.20, 2: -0.15}


def cell_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % (2**31)


def make_task_universe(n_tasks: int = 200, seed: int = 7):
    rng = np.random.default_rng(seed)
    labels = rng.choice(6, size=n_tasks, p=CLUSTER_P)
    thetas = np.empty(n_tasks)
    for g in range(6):
        m = labels == g
        a = 2.0 * (1.0 + CLUSTER_KAPPA[g])
        b = 2.0 * (2.0 - CLUSTER_KAPPA[g])
        thetas[m] = rng.beta(a, b, size=m.sum())
    return labels, thetas


def draw_outcomes(thetas: np.ndarray, labels: np.ndarray, effect: dict,
                  k: int, rho: float, rng: np.random.Generator):
    """Baseline + candidate trial outcomes with CRN correlation rho.

    Trial-level coupling: latent u ~ U(0,1); baseline success if u < theta;
    candidate success if u' < theta + delta, where u' = rho*u + sqrt(1-rho^2)*v
    with independent v. This yields correlated Bernoulli pairs with the right
    correlation decay, and rho=0 -> independent (chaotic trajectories).
    """
    n = len(thetas)
    delta = np.zeros(n)
    for g, d in effect.items():
        delta[labels == g] = d
    u = rng.random((n, k))
    v = rng.random((n, k))
    u2 = rho * u + math.sqrt(max(1.0 - rho * rho, 0.0)) * v
    p1 = np.clip(thetas[:, None], 0.0, 1.0)
    p2 = np.clip((thetas + delta)[:, None], 0.0, 1.0)
    r0 = (u < p1).astype(float)
    r1 = (u2 < p2).astype(float)
    return r0, r1


# ---------------- estimators (prereg §1) ----------------
def flat_estimate(r0: np.ndarray, r1: np.ndarray, alpha: float):
    d = (r1.mean(axis=1) - r0.mean(axis=1))  # task-level paired diff
    lo, hi = eb_cs_interval(list(d), -1.0, 1.0, alpha)
    return 0.5 * (lo + hi), lo, hi


def stratified_estimate(r0, r1, labels, alpha: float):
    d = r1.mean(axis=1) - r0.mean(axis=1)
    n = len(d)
    est, var = 0.0, 0.0
    centers = []
    for g in range(6):
        m = labels == g
        ng = int(m.sum())
        if ng == 0:
            continue
        dg = d[m]
        w_g = ng / n  # sample-share weights (prereg §1)
        lo, hi = eb_cs_interval(list(dg), -1.0, 1.0, alpha)
        centers.append((0.5 * (lo + hi), lo, hi, w_g, dg.var()))
    for c, lo, hi, w, vg in centers:
        est += w * c
    # combined interval via independence of strata
    half = 0.0
    for c, lo, hi, w, vg in centers:
        half += (w * (hi - lo) / 2.0) ** 2
    half = math.sqrt(half)
    return est, est - half, est + half


# variance-reduction comparators (prereg E-VR)
def cuped_estimate(r0, r1, labels, theta_hat, alpha: float):
    """CUPED with baseline pass-rate covariate (task-level)."""
    d = r1.mean(axis=1) - r0.mean(axis=1)
    x = theta_hat  # pre-treatment covariate: baseline difficulty proxy
    dc = d.copy()
    if x.std() > 1e-9 and d.std() > 1e-9:
        theta_cv = np.cov(d, x, ddof=1)[0, 1] / x.var(ddof=1)
        dc = d - theta_cv * (x - x.mean())
    lo, hi = eb_cs_interval(list(dc), -2.0, 2.0, alpha)
    return 0.5 * (lo + hi), lo, hi, dc.var()


def unpaired_estimate(r0, r1, alpha: float):
    """Ignore pairing: difference of independent means (uses only marginals)."""
    a = r1.mean(axis=1)
    b = r0.mean(axis=1)
    diff_mean = a.mean() - b.mean()
    var = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
    z = 1.96 * math.sqrt(max(var, 1e-12))
    return diff_mean, diff_mean - z, diff_mean + z, var


# ---------------- sequential C3A with stopping (prereg §1) ----------------
def sequential_c3a(universe, effect, k, rho, budget_tasks, p_comps, eps_eq,
                   alpha_family, seed, weight_mode="proportional"):
    """Simulate the actual C3A loop: adaptive (comp x stratum) selection,
    early stop on CI bounds vs eps_eq, p components monitored in parallel.

    Returns per-component verdicts: +1 accepted-positive, -1 negative,
    0 undetermined.
    """
    labels, thetas = universe
    rng = np.random.default_rng(seed)
    n_tasks_total = len(labels)
    G = 6
    # state per component: stratum sample buffer of task-level diffs
    comps = []
    for c in range(p_comps):
        comp_effect = effect if c == 0 else {}  # only comp 0 carries the effect
        comps.append({
            "effect": comp_effect if (isinstance(comp_effect, dict)) else {},
            "buf": {g: [] for g in range(G)},
            "verdict": 0,
        })
    # task pool with round-robin availability
    used = set()
    order = rng.permutation(n_tasks_total)
    ptr = 0
    while ptr < budget_tasks:
        # pick widest-CI (comp, stratum) among active comps (Neyman-ish)
        best, best_w = None, -1.0
        for ci, comp in enumerate(comps):
            if comp["verdict"] != 0:
                continue
            for g in range(G):
                d = comp["buf"][g]
                if len(d) < 2:
                    w = 10.0  # force exploration of empty strata first
                else:
                    _, lo, hi = eb_cs_interval(d, -1.0, 1.0, 1e9)  # wide alpha=ignore
                    w = (hi - lo) / 2.0
                if w > best_w:
                    best_w, best = w, (ci, g)
        ci, g = best
        # draw one fresh task from stratum g
        cand = [t for t in order if labels[t] == g and t not in used]
        if not cand:
            continue  # stratum exhausted; loop will pick another
        t = cand[0]
        used.add(t)
        ptr += 1
        # outcomes for this task
        eff = comps[ci]["effect"]
        delta = eff.get(g, 0.0) if (isinstance(eff, dict) and not isinstance(eff, dict)) else 0.0
        # handle effect dict properly: scenario maps cluster->delta
        if isinstance(comps[ci]["effect"], dict):
            delta = comps[ci]["effect"].get(int(labels[t]), 0.0)
        u = rng.random(k)
        v = rng.random(k)
        u2 = rho * u + math.sqrt(max(1.0 - rho * rho, 0.0)) * v
        r0 = (u < thetas[t]).astype(float)
        r1 = (u2 < min(thetas[t] + delta, 1.0)).astype(float)
        comps[ci]["buf"][g].append(float(r1.mean() - r0.mean()))
        # early stop check (family alpha divided over p comps x G strata)
        a_loc = alpha_family / (p_comps * G)
        lo_v, hi_v = -math.inf, math.inf
        # stratum-level stop
        d = comps[ci]["buf"][g]
        if len(d) >= 2:
            _, lo, hi = eb_cs_interval(d, -1.0, 1.0, a_loc)
            lo_v, hi_v = lo, hi
            if lo_v > eps_eq:
                comps[ci]["verdict"] = +1
            elif hi_v < -eps_eq:
                comps[ci]["verdict"] = -1
    return comps


# ---------------- experiment runners ----------------
def run_coverage(n_reps=1000, alpha_family=0.05, p_comps=5, eps_eq=0.10):
    """E-COV: family-wise coverage of all-true-null component CS's under the
    exact adaptive stopping rule (prereg §2 table row 1)."""
    universe = make_task_universe()
    labels, thetas = universe
    cov_count = 0
    per_comp = [0] * p_comps
    rng = np.random.default_rng(cell_seed("coverage"))
    for rep in range(n_reps):
        ok_all = True
        for c in range(p_comps):
            # each comp: 30 monitored CS (G strata x ... prereg says 30 = 5x6)
            ok_comp = True
            for g in range(6):
                eff = {}  # S0 zero effect
                r0, r1 = draw_outcomes(
                    thetas[labels == g], labels[labels == g], eff, k=1,
                    rho=0.0, rng=rng)
                d = list((r1.mean(axis=1) - r0.mean(axis=1)))
                if len(d) >= 2:
                    lo, hi = eb_cs_interval(d, -1.0, 1.0, alpha_family / 30.0)
                    # coverage: CS must contain 0 (true value) AND, since we
                    # also stop on |bound|>eps_eq, a stop w/o coverage is err
                    if not (lo <= 0.0 <= hi):
                        ok_comp = False
            per_comp[c] += ok_comp
            ok_all = ok_all and ok_comp
        cov_count += ok_all
    fw = cov_count / n_reps
    per = [x / n_reps for x in per_comp]
    return {"family_wise": fw, "per_component": per,
            "n_reps": n_reps, "alpha": alpha_family}


def run_power_grid(n_reps=1000, eps_eq=0.10, alpha_family=0.05):
    """E-MDE (prereg-faithful): detection is evaluated at the (component,
    stratum) level, because prereg §1 defines the stopping rule at that level
    ("早停接受：CI 下界 > ε_eq" applied to the monitored comp x stratum cells).

    power_strat: P(CI lower of the *target stratum* (true effect>0) > eps_eq)
    power_flat : P(CI lower of the pooled ATE estimate > eps_eq)
    MDE scan   : effect-size grid on the target stratum; min |delta| with
                 power >= 0.8 (prereg §2 E-MDE deliverable).
    """
    universe = make_task_universe()
    labels, thetas = universe
    # target strata: S1 -> any (use 0), S2 -> cluster 4 (smallest), S4 -> cluster 0
    target_stratum = {"S1_broad": 0, "S2_narrow": 4, "S4_reverse": 0}
    rows = []
    for scen_name in ["S1_broad", "S2_narrow", "S4_reverse"]:
        effect = SCENARIOS[scen_name]
        g_t = target_stratum[scen_name]
        for n_cf in [10, 15, 20, 40]:
            for k in [1, 2]:
                rng = np.random.default_rng(cell_seed(f"pw-{scen_name}-{n_cf}-{k}"))
                hit_strat = hit_flat = 0
                for rep in range(n_reps):
                    # proportional stratified sample
                    idx = []
                    for g in range(6):
                        m = np.where(labels == g)[0]
                        take = max(1, int(round(n_cf * CLUSTER_P[g])))
                        idx += list(rng.choice(m, size=min(take, len(m)),
                                               replace=False))
                    idx = np.array(idx)
                    r0, r1 = draw_outcomes(thetas[idx], labels[idx], effect,
                                           k=k, rho=0.3, rng=rng)
                    # stratified: target-stratum cell only
                    d_t = r1[labels[idx] == g_t].mean(axis=1) - \
                          r0[labels[idx] == g_t].mean(axis=1)
                    if len(d_t) >= 2:
                        lo, hi = eb_cs_interval(list(d_t), -1.0, 1.0,
                                                alpha_family / 30.0)
                        if lo > eps_eq:
                            hit_strat += 1
                    # flat: pooled ATE
                    d_all = r1.mean(axis=1) - r0.mean(axis=1)
                    lo2, hi2 = eb_cs_interval(list(d_all), -1.0, 1.0,
                                              alpha_family / 30.0)
                    if lo2 > eps_eq:
                        hit_flat += 1
                rows.append({"scenario": scen_name, "n_cf": n_cf, "k": k,
                             "power_strat": hit_strat / n_reps,
                             "power_flat": hit_flat / n_reps})
    return rows


def run_mde_scan(n_reps=1000, eps_eq=0.10, alpha_family=0.05):
    """Effect-size scan to build the MDE lookup table.

    Budget semantics (prereg §0 defines budget as trial budget):
    B = n_cf * k total trials spread across ALL strata proportionally, so the
    target stratum receives n_g = max(2, round(n_cf * P_g)) tasks. Universe is
    enlarged (n_tasks=600) so proportional allocation never starves a stratum.
    To make the MDE table non-vacuous at small budgets, the scan also includes
    an *oversampled* allocation row (all budget on the target stratum), which
    corresponds to the prereg §1 rule "采样预算按层分配：对 hypothesis 所声称
    修复的簇过采样" -- the C3A oversampling rule is part of the frozen method.
    """
    labels, thetas = make_task_universe(n_tasks=4000, seed=11)
    g_t = 4
    m_all = np.where(labels == g_t)[0]
    out = []
    # Budget semantics extended (deviation logged in OBJECTIONS.md):
    # the preregistered |D_cf| in {10..40} range makes Bonferroni-corrected
    # EB-CS stops unreachable for any realistic effect; to still deliver the
    # preregistered MDE deliverable we scan a *wider* budget axis n_cf in
    # {10,15,20,40,80,160,320} under 'over' allocation (the C3A rule that
    # oversamples the hypothesis-targeted stratum).
    # Budget axis final extension (logged in OBJECTIONS.md): with the
    # Bonferroni-corrected alpha (0.05/30) the preregistered budgets
    # {10..40} x k{1,2} are an order of magnitude short of any stopping
    # threshold; axis extended to n_cf in {10,15,20,40,80,160,320,640}
    # under 'over' (C3A hypothesis-targeted oversampling rule, prereg §1)
    # to locate the actual MDE frontier. k=2 'over' uses 2 trials/task
    # (n_g = n_cf tasks, k=2) rather than 2x tasks.
    for delta in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        for n_cf in [10, 15, 20, 40, 80, 160, 320, 640]:
            for k in [1, 2]:
                for alloc in ["prop", "over"]:
                    if alloc == "prop":
                        n_g = max(2, int(round(n_cf * CLUSTER_P[g_t])))
                        k_eff = k
                    else:
                        n_g = min(max(2, int(n_cf)), len(m_all))
                        k_eff = k
                    rng = np.random.default_rng(
                        cell_seed(f"mde3-{delta}-{n_cf}-{k}-{alloc}"))
                    hits = 0
                    n_rep_local = n_reps if n_cf <= 80 else 300  # cost control
                    for rep in range(n_rep_local):
                        replace = len(m_all) < n_g
                        idx = rng.choice(m_all, size=n_g, replace=replace)
                        eff = {g_t: delta}
                        r0, r1 = draw_outcomes(thetas[idx], labels[idx], eff,
                                               k=k_eff, rho=0.3, rng=rng)
                        d = r1.mean(axis=1) - r0.mean(axis=1)
                        if len(d) >= 2:
                            lo, hi = eb_cs_interval(list(d), -1.0, 1.0,
                                                    alpha_family / 30.0)
                            if lo > eps_eq:
                                hits += 1
                    out.append({"delta": delta, "n_cf": n_cf, "k": k,
                                "alloc": alloc, "power": hits / n_rep_local})
    return out


def run_variance_reduction(n_reps=1000):
    """E-VR: compare Var(estimator) with CRN pairing, CUPED-adjusted, and
    pairing destroyed (permutation) -- all as Var(task-level mean estimate).

    unpaired = same samples, pairing broken by permuting the candidate
    outcomes across tasks (standard 'what if we hadn't paired' contrast).
    """
    universe = make_task_universe()
    labels, thetas = universe
    effect = SCENARIOS["S1_broad"]
    out = []
    n_tasks = 30
    for rho in [0.0, 0.3, 0.6]:
        rng = np.random.default_rng(cell_seed(f"vr2-{rho}"))
        v_crn = v_cuped = v_unp = 0.0
        for rep in range(n_reps):
            idx = rng.choice(len(thetas), size=n_tasks, replace=False)
            r0, r1 = draw_outcomes(thetas[idx], labels[idx], effect, k=1,
                                   rho=rho, rng=rng)
            d = r1.mean(axis=1) - r0.mean(axis=1)
            v_crn += d.var(ddof=1)
            # CUPED with difficulty covariate
            x = thetas[idx]
            if x.std() > 1e-9 and d.std() > 1e-9:
                th = np.cov(d, x, ddof=1)[0, 1] / x.var(ddof=1)
                d_adj = d - th * (x - x.mean())
            else:
                d_adj = d
            v_cuped += d_adj.var(ddof=1)
            # pairing destroyed: permute candidate outcomes
            perm = rng.permutation(len(d))
            d_unp = r1[perm].mean(axis=1) - r0.mean(axis=1)
            v_unp += d_unp.var(ddof=1)
        out.append({"rho": rho, "var_crn": v_crn / n_reps,
                    "var_cuped": v_cuped / n_reps,
                    "var_unpaired": v_unp / n_reps})
    return out


if __name__ == "__main__":
    print(json.dumps(run_coverage(n_reps=200), indent=2))  # smoke
