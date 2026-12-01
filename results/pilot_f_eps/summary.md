# Pilot for f and eps with the plancert package (scripts/pilot_f_eps.py)

Setup A, coarse grid, 30 repetitions per cell, n = 400, 800, 1600, PlanCert frontier K=8; seeds 20261127 (indep) and 20262127 (corr). Cost: total cost (execution plus labels) / always-oracle cost, mean over the three n. Sorted by the mean of the two scenarios.

| f | eps | indep | corr | mean | max violation rate |
|---|---|---|---|---|---|
| 0.3 | 0.04 | 0.819 | 0.698 | 0.759 | 0.000 |
| 0.4 | 0.04 | 0.821 | 0.697 | 0.759 | 0.000 |
| 0.4 | 0.02 | 0.830 | 0.699 | 0.764 | 0.000 |
| 0.2 | 0.02 | 0.851 | 0.679 | 0.765 | 0.000 |
| 0.2 | 0.01 | 0.851 | 0.682 | 0.767 | 0.000 |
| 0.3 | 0.00 | 0.832 | 0.703 | 0.767 | 0.000 |
| 0.2 | 0.04 | 0.847 | 0.689 | 0.768 | 0.000 |
| 0.4 | 0.01 | 0.830 | 0.707 | 0.769 | 0.000 |
| 0.2 | 0.00 | 0.852 | 0.687 | 0.769 | 0.000 |
| 0.3 (paper) | 0.02 | 0.831 | 0.710 | 0.771 | 0.000 |
| 0.3 | 0.01 | 0.834 | 0.707 | 0.771 | 0.000 |
| 0.4 | 0.00 | 0.835 | 0.709 | 0.772 | 0.000 |
| 0.5 | 0.04 | 0.865 | 0.761 | 0.813 | 0.000 |
| 0.5 | 0.02 | 0.875 | 0.760 | 0.817 | 0.000 |
| 0.5 | 0.01 | 0.872 | 0.765 | 0.819 | 0.000 |
| 0.5 | 0.00 | 0.880 | 0.765 | 0.823 | 0.000 |

The paper's setting f = 0.3, eps = 0.02 ranks 10 of 16, 0.012 above the cheapest (f = 0.3, eps = 0.04).
All 12 settings with f <= 0.4 are within 0.013 of the cheapest; the 4 settings with f = 0.5 are 0.054 to 0.064 above it. No setting violated in any repetition.
