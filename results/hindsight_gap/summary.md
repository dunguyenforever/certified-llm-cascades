# Gap between PlanCert and the hindsight optimum (scripts/hindsight_gap.py)

Total cost as a fraction of B1: execution of the reference plan plus the labels PlanCert pays at that n. hindsight = cheapest feasible plan; floor = cheapest feasible plan whose recall margin meets the lower bound (no valid procedure can certify every plan below it with probability at least 1/2); certifiable = cheapest plan whose recall and precision margins reach g*; PlanCert = mean over all repetitions (over the certified ones in brackets). g*_R and g_LB (with q0 = 0) are the recall margins.

| setting | n | labels | hindsight | floor | certifiable | PlanCert (certified) | fallback | g*_R | g_LB |
|---|---|---|---|---|---|---|---|---|---|
| Setup A, indep, coarse grid | 400 | 0.005 | 0.439 | 0.503 | -- | 0.997 (0.759) | 0.968 | 0.106 | 0.020 |
| Setup A, indep, coarse grid | 800 | 0.011 | 0.445 | 0.470 | 0.733 | 0.801 (0.722) | 0.275 | 0.075 | 0.014 |
| Setup A, indep, coarse grid | 1600 | 0.021 | 0.455 | 0.455 | 0.589 | 0.665 (0.663) | 0.008 | 0.053 | 0.010 |
| Setup A, corr, coarse grid | 400 | 0.005 | 0.394 | 0.394 | 0.720 | 0.862 (0.698) | 0.535 | 0.084 | 0.016 |
| Setup A, corr, coarse grid | 800 | 0.011 | 0.399 | 0.399 | 0.633 | 0.648 (0.636) | 0.033 | 0.059 | 0.011 |
| Setup A, corr, coarse grid | 1600 | 0.021 | 0.410 | 0.410 | 0.502 | 0.564 (0.564) | 0.000 | 0.042 | 0.008 |
| Setup A, indep, fine grid | 400 | 0.005 | 0.425 | 0.457 | -- | 0.998 (0.699) | 0.975 | 0.106 | 0.020 |
| Setup A, indep, fine grid | 800 | 0.011 | 0.430 | 0.444 | 0.691 | 0.831 (0.711) | 0.400 | 0.075 | 0.014 |
| Setup A, indep, fine grid | 1600 | 0.021 | 0.441 | 0.455 | 0.589 | 0.678 (0.668) | 0.030 | 0.053 | 0.010 |
| Setup B, precision 0.9 | 20000 | 0.020 | 0.083 | 0.124 | -- | 0.922 (0.320) | 0.860 | 0.107 | 0.020 |
| Setup B, precision 0.9 | 80000 | 0.080 | 0.143 | 0.184 | 0.244 | 0.252 (0.252) | 0.000 | 0.053 | 0.010 |
| Setup B, precision 0.9 | 160000 | 0.160 | 0.223 | 0.264 | 0.264 | 0.282 (0.282) | 0.000 | 0.038 | 0.007 |
| Setup B, recall only | 20000 | 0.020 | 0.063 | 0.103 | -- | 0.678 (0.292) | 0.530 | 0.107 | 0.020 |
| Setup B, recall only | 80000 | 0.080 | 0.123 | 0.163 | 0.223 | 0.218 (0.218) | 0.000 | 0.053 | 0.010 |
| Setup B, recall only | 160000 | 0.160 | 0.203 | 0.243 | 0.243 | 0.260 (0.260) | 0.000 | 0.038 | 0.007 |
| W2, fine grid | 400 | 0.123 | 0.258 | 0.273 | 0.472 | 0.841 (0.461) | 0.575 | 0.081 | 0.016 |
| W2, fine grid | 800 | 0.245 | 0.381 | 0.396 | 0.471 | 0.561 (0.527) | 0.048 | 0.057 | 0.011 |
| W2, fine grid | 1600 | 0.490 | 0.626 | 0.641 | 0.670 | 0.715 (0.715) | 0.000 | 0.040 | 0.008 |
| W4, join grid | 1800 | 0.020 | 0.109 | 0.109 | -- | 0.726 (0.148) | 0.663 | 0.106 | 0.020 |
| W4, join grid | 7200 | 0.080 | 0.169 | 0.169 | 0.178 | 0.179 (0.179) | 0.000 | 0.053 | 0.010 |
| W4, join grid | 14400 | 0.160 | 0.249 | 0.249 | 0.258 | 0.257 (0.257) | 0.000 | 0.037 | 0.007 |

## g* against the lower bound (small g and q0)

tau = 0.9, delta = 0.1, K = 8, f = 0.3: kl(1/2, delta) = 0.5108.
g* / g_LB = sqrt(2 ln(K/delta) / ((1 - f) kl(1/2, delta) tau)) = 5.22, of which sqrt(ln(K/delta) / ln(1/delta)) = 1.38 comes from testing K candidates, 1 / sqrt(1 - f) = 1.20 from the split, and 3.16 from the constants of the test.
scripts/check_gstar.py finds 50% power at 0.89 to 0.99 g*, that is 4.6 to 5.2 times the bound: consistent with it (a valid test cannot reach power 1/2 below it).
