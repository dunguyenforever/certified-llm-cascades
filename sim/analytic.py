"""Analytic tables for Idea 57. Pure arithmetic, no random numbers."""
import math
from scipy.optimize import minimize_scalar
print("Table 1: leading-term positives needed to certify recall T with gap g at delta=0.1: n_pos = 2 T (1-T) ln(1/delta) / g^2")
for T in (0.8, 0.9, 0.95):
    row = []
    for g in (0.01, 0.02, 0.05):
        row.append(2 * T * (1 - T) * math.log(10) / g**2)
    print(f"T={T}: " + ", ".join(f"g={g}: {v:.0f}" for g, v in zip((0.01, 0.02, 0.05), row)))
print("Uniform pairs needed at prevalence 0.005 for T=0.9, g=0.02:", round(2*0.9*0.1*math.log(10)/0.02**2/0.005))
print("\nWorked allocation example: loss budget L=0.10 split across two operators, cost_j(l)=c_j exp(-a_j l)")
for (c1, a1, c2, a2) in [(1.0, 20, 1.0, 20), (1.0, 30, 0.8, 8), (1.0, 40, 0.5, 5)]:
    L = 0.10
    f = lambda l1: c1 * math.exp(-a1 * l1) + c2 * math.exp(-a2 * (L - l1))
    r = minimize_scalar(f, bounds=(0, L), method='bounded')
    even = f(L / 2)
    print(f"c=({c1},{c2}) a=({a1},{a2}): even split cost {even:.4f}; optimal l1={r.x:.4f} cost {r.fun:.4f}; even/optimal = {even/r.fun:.3f}")

print("\nExact-variance version of Table 1: n_pos = 2 (T(1-T) + g(1-2T)) ln(1/delta) / g^2 (valid for small g)")
for T in (0.8, 0.9, 0.95):
    print(f"T={T}: " + ", ".join(f"g={g}: {2*(T*(1-T)+g*(1-2*T))*math.log(10)/g**2:.0f}" for g in (0.01, 0.02, 0.05)))

print("\nSmallest certifiable recall gap g*(n) = sqrt(2 T(1-T) ln(K/delta) / (n_test * pi)) (Bernstein leading term, K candidates tested at level delta/K by intersection-union)")
import math
for name, T, pi, ntest, K in [("setup A, n=1600 (0.7 of sample tests), pi=0.25", 0.9, 0.2536, 1120, 8),
                              ("setup A, n=800", 0.9, 0.2536, 560, 8),
                              ("setup B, n=80000, pi=0.005", 0.9, 0.005, 56000, 8),
                              ("setup B, n=20000, pi=0.005", 0.9, 0.005, 14000, 8)]:
    g = math.sqrt(2 * T * (1 - T) * math.log(K / 0.1) / (ntest * pi))
    print(f"{name}: expected positives in test part {ntest*pi:.0f}, g* = {g:.3f}")
