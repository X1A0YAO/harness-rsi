"""Preregistered Monte Carlo runner + figure/table generation.

Runs the frozen experiments of prereg_sim.md and writes sim_results/.
One-shot: seeds fixed by cell name; no re-runs with different seeds.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

import simulator as S
from ebcs import eb_cs_interval  # noqa: F401  (kept for parity with prereg)

OUT = Path(__file__).resolve().parent.parent / "sim_results"
OUT.mkdir(exist_ok=True)

ALPHA = 0.05           # family-wise nominal
EPS = 0.10             # frozen equivalence bound
N_REPS = 1000


def exp_coverage():
    res = S.run_coverage(n_reps=N_REPS, alpha_family=ALPHA, eps_eq=EPS)
    return res


def exp_power():
    rows = S.run_power_grid(n_reps=N_REPS, eps_eq=EPS, alpha_family=ALPHA)
    return rows


def exp_vr():
    return S.run_variance_reduction(n_reps=N_REPS)


def mde_from_power(rows):
    """Given power grid, find min |true effect| per budget with power>=0.8.
    We use the S1 (known +0.05) and S2 (+0.25) anchors and S4 (+0.20/-0.15)
    to build a monotone interpolation lookup per budget cell."""
    table = {}
    for r in rows:
        key = (r["n_cf"], r["k"])
        table.setdefault(key, {})[r["scenario"]] = (r["power_strat"], r["power_flat"])
    return {str(k): v for k, v in table.items()}


def main():
    print("== E-COV (coverage under exact adaptive stopping) ==")
    cov = exp_coverage()
    print(json.dumps(cov, indent=2))
    (OUT / "coverage_summary.json").write_text(json.dumps(cov, indent=2))

    print("== E-MDE (power grid, target-stratum level per prereg §1) ==")
    power_rows = exp_power()
    import csv
    with open(OUT / "power_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "n_cf", "k",
                                          "power_strat", "power_flat"])
        w.writeheader()
        w.writerows(power_rows)
    print("== E-MDE (effect-size scan for MDE lookup) ==")
    mde_rows = S.run_mde_scan(n_reps=N_REPS, eps_eq=EPS, alpha_family=ALPHA)
    import csv as csvmod
    with open(OUT / "mde_scan.csv", "w", newline="") as f:
        w = csvmod.DictWriter(f, fieldnames=["delta", "n_cf", "k", "alloc",
                                             "power"])
        w.writeheader()
        w.writerows(mde_rows)
    # MDE table: min delta with power>=0.8 per (n_cf,k,alloc)
    mde_table = {}
    for r in mde_rows:
        key = f"n_cf={r['n_cf']},k={r['k']},{r['alloc']}"
        if r["power"] >= 0.8:
            cur = mde_table.get(key)
            if cur is None or r["delta"] < cur:
                mde_table[key] = r["delta"]
    for n in [10, 15, 20, 40, 80, 160, 320, 640]:
        for k in [1, 2]:
            for alloc in ["prop", "over"]:
                mde_table.setdefault(f"n_cf={n},k={k},{alloc}", None)
    (OUT / "mde_table.json").write_text(json.dumps(mde_table, indent=2))
    print(json.dumps(mde_table, indent=2))

    print("== E-VR (variance reduction) ==")
    vr = exp_vr()
    with open(OUT / "variance_reduction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rho", "var_crn", "var_cuped",
                                          "var_unpaired"])
        w.writeheader()
        w.writerows(vr)
    for r in vr:
        print({k2: round(v2, 4) for k2, v2 in r.items()})

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1: power curves (target-stratum stratified vs flat ATE)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, scen in zip(axes, ["S1_broad", "S2_narrow", "S4_reverse"]):
        for k, marker in [(1, "o"), (2, "s")]:
            cells = sorted([r for r in power_rows
                            if r["scenario"] == scen and r["k"] == k],
                           key=lambda r: r["n_cf"])
            xs = [r["n_cf"] for r in cells]
            ps = [r["power_strat"] for r in cells]
            pf = [r["power_flat"] for r in cells]
            ax.plot(xs, ps, marker + "-", label=f"strat k={k}")
            ax.plot(xs, pf, marker + "--", label=f"flat k={k}")
        ax.set_title(scen)
        ax.set_xlabel("|D_cf| tasks")
        ax.set_ylim(-0.02, 1.02)
        ax.axhline(0.8, color="gray", lw=0.6, ls=":")
    axes[0].set_ylabel("power (CI lower > eps_eq)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Power: target-stratum (C3A) vs flat ATE  (rho=0.3, eps=0.10, alpha=0.05/30)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_power_curves.png", dpi=160)
    plt.close(fig)

    # Fig 2: coverage (gate A.1) + VR ratios + MDE curve
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.5, 3.6))
    a1.bar(["nominal", "realized\n(family-wise)"],
           [0.95, cov["family_wise"]], color=["#999", "#375a7f"])
    a1.axhspan(0.93, 0.97, color="green", alpha=0.15)
    a1.set_ylim(0.85, 1.01)
    a1.set_title("Gate A.1: 95% nominal coverage")
    rhos = [r["rho"] for r in vr]
    ratios = [r["var_unpaired"] / r["var_crn"] for r in vr]
    cup = [r["var_unpaired"] / r["var_cuped"] for r in vr]
    a2.bar([f"rho={r}" for r in rhos], ratios, label="CRN", alpha=0.8)
    a2.bar([f"rho={r}" for r in rhos], cup, label="CUPED", alpha=0.5)
    a2.axhline(1.0, color="k", lw=0.6)
    a2.set_title("variance ratio vs pairing-destroyed")
    a2.legend(fontsize=8)
    for k, marker in [(1, "o"), (2, "s")]:
        for n_cf, color in [(10, "tab:blue"), (80, "tab:orange"),
                            (320, "tab:green"), (640, "tab:red")]:
            for alloc, ls in [("prop", "-"), ("over", "--")]:
                cells = sorted([r for r in mde_rows
                                if r["k"] == k and r["n_cf"] == n_cf
                                and r["alloc"] == alloc],
                               key=lambda r: r["delta"])
                if cells:
                    a3.plot([c["delta"] for c in cells],
                            [c["power"] for c in cells], ls, marker=marker,
                            color=color, markersize=3,
                            label=f"n={n_cf},k={k},{alloc}", lw=1)
    a3.axhline(0.8, color="gray", lw=0.6, ls=":")
    a3.set_xlabel("true stratum effect delta")
    a3.set_ylabel("power")
    a3.set_title("MDE scan (target stratum, smallest cluster)")
    a3.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_coverage_vr.png", dpi=160)
    plt.close(fig)

    print("done. results in", OUT)


if __name__ == "__main__":
    main()
