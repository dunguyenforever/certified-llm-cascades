# Monte Carlo check of Eq. (gstar)

tau = 0.9, delta = 0.1, K = 8, test level delta/K, betting test of plancert.stats, 1000 repetitions per point, seed 20261105. n_B = (1 - f) n with f = 0.3.

## 1. Power of the recall test at true recall tau + g

| setting | pi | n_B | g* | g at 50% power | g at 80% power | ratio g50 / g* | ratio g80 / g* |
|---|---|---|---|---|---|---|---|
| setup A, n=800 | 0.2536 | 560 | 0.075 | 0.066 | 0.079 | 0.89 | 1.05 |
| setup A, n=1600 | 0.2536 | 1120 | 0.053 | 0.049 | 0.060 | 0.92 | 1.14 |
| setup B, n=2e4 | 0.005 | 14000 | 0.106 | nan | nan | nan | nan |
| setup B, n=8e4 | 0.005 | 56000 | 0.053 | 0.052 | 0.065 | 0.99 | 1.23 |

## 2. Margins of the certified plans in the stored runs (PlanCert frontier K=8, fallback runs excluded)

Recall margin = true recall - tau_R; precision margin = true precision - tau_P. g*_P uses tau_P and the density of Yhat, estimated as pi * median recall / median precision.

| run | n | certified runs | median recall margin | g*_R | median precision margin | g*_P | median min(margin / g*) |
|---|---|---|---|---|---|---|---|
| table4_indep | 400 | 13 | 0.091 | 0.105 | 0.092 | 0.105 | 0.72 |
| table4_indep | 800 | 290 | 0.076 | 0.075 | 0.070 | 0.074 | 0.93 |
| table4_indep | 1600 | 397 | 0.069 | 0.053 | 0.068 | 0.053 | 1.02 |
| table4_corr | 400 | 186 | 0.088 | 0.084 | 0.080 | 0.084 | 0.88 |
| table4_corr | 800 | 387 | 0.074 | 0.059 | 0.068 | 0.059 | 1.14 |
| table4_corr | 1600 | 400 | 0.057 | 0.042 | 0.051 | 0.042 | 1.13 |
| table5 | 400 | 5 | 0.085 | 0.105 | 0.082 | 0.105 | 0.73 |
| table5 | 800 | 120 | 0.079 | 0.075 | 0.069 | 0.074 | 0.91 |
| table5 | 1600 | 194 | 0.069 | 0.053 | 0.063 | 0.053 | 1.20 |
| table6_p90_uniform | 20000 | 14 | 0.092 | 0.106 | 0.090 | 0.106 | 0.82 |
| table6_p90_uniform | 80000 | 100 | 0.074 | 0.053 | 0.063 | 0.053 | 1.19 |
| table6_p90_uniform | 160000 | 100 | 0.045 | 0.038 | 0.062 | 0.038 | 1.19 |
| table6_none_uniform | 20000 | 47 | 0.087 | 0.106 |  |  | 0.82 |
| table6_none_uniform | 80000 | 100 | 0.074 | 0.053 |  |  | 1.39 |
| table6_none_uniform | 160000 | 100 | 0.045 | 0.038 |  |  | 1.19 |
| W2_fine | 400 | 170 | 0.082 | 0.081 | 0.071 | 0.080 | 0.85 |
| W2_fine | 800 | 381 | 0.075 | 0.057 | 0.064 | 0.057 | 1.09 |
| W2_fine | 1600 | 400 | 0.061 | 0.040 | 0.052 | 0.040 | 1.18 |
