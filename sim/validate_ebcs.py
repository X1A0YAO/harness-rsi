"""One-off validation script for the EB-CS implementation (not part of prereg)."""
import numpy as np
from ebcs import eb_cs_interval

rng = np.random.default_rng(0)
print("Gaussian mu=0.1, sd=0.3, alpha=0.0017:")
for n in [10, 22, 40, 80]:
    widths = []
    cover = 0
    for rep in range(1000):
        d = list(rng.normal(0.10, 0.30, size=n))
        lo, hi = eb_cs_interval(d, -1, 1, 0.05 / 30)
        widths.append(hi - lo)
        cover += (lo <= 0.10 <= hi)
    print(f"  n={n}: width {np.mean(widths):.3f} coverage {cover/1000:.3f}")

print("Bernoulli pair diffs (p0=0.5, p1=0.75, rho=0.3):")
p0, p1, rho = 0.5, 0.75, 0.3
mu_true = p1 - p0
for n in [20, 40, 80]:
    widths = []
    cover = 0
    for rep in range(1000):
        u = rng.random(n)
        v = rng.random(n)
        u2 = rho * u + (1 - rho ** 2) ** 0.5 * v
        d = list((u2 < p1).astype(float) - (u < p0).astype(float))
        lo, hi = eb_cs_interval(d, -1, 1, 0.05 / 30)
        widths.append(hi - lo)
        cover += (lo <= mu_true <= hi)
    print(f"  n={n}: width {np.mean(widths):.3f} coverage {cover/1000:.3f}")
