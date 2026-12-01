# W2 with an OpenAI proxy (H11; named H10 in the amendment)

== H11 (H10 in the amendment): W2 with proxy gpt-6-luna (oracle claude-opus-5-5) ==
N 4176 (Haiku universe 4176); dropped units 0; mean $ per call {'gpt-6-luna': 5.252739463601533e-05, 'opus': 0.00299}; stage cost 0.017568 (Haiku 0.023354)
personal_attack: AUC against Opus, new proxy 0.976, Haiku 0.974; Opus labels identical to tab:w2: True
content_dispute: AUC against Opus, new proxy 0.928, Haiku 0.929; Opus labels identical to tab:w2: True
personal_attack: share of scores >= 0.95, new proxy 0.528, Haiku 0.078; Opus positives among scores >= 0.8, new proxy 0.886, Haiku 0.988
content_dispute: share of scores >= 0.95, new proxy 0.630, Haiku 0.046; Opus positives among scores >= 0.8, new proxy 0.889, Haiku 0.969
hindsight execution cost: new proxy 0.106, Haiku 0.136; grid 28900 plans

| method | n | viol [Wilson] | cost | fallback | Haiku (tab:w2): viol / cost / fallback | cost diff vs Haiku [95% CI] |
|---|---|---|---|---|---|---|
| B1 oracle | 400 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 400 | 1.000 [0.990, 1.000] | 0.070 | 0.00 | 0.000 / 0.350 / 0.00 | -0.280 [-0.280, -0.280] |
| B4 even split | 400 | 0.000 [0.000, 0.010] | 1.123 | 1.00 | 0.000 / 1.123 / 1.00 | +0.000 [+0.000, +0.000] |
| B6 posterior | 400 | 0.107 [0.081, 0.142] | 0.317 | 0.00 | 0.068 / 0.294 / 0.00 | +0.024 [+0.014, +0.033] |
| B7 grid LTT | 400 | 0.000 [0.000, 0.010] | 1.123 | 1.00 | 0.000 / 1.123 / 1.00 | +0.000 [+0.000, +0.000] |
| PlanCert frontier K=8 | 400 | 0.000 [0.000, 0.010] | 0.891 | 0.49 | 0.000 / 0.841 / 0.57 | +0.050 [+0.013, +0.087] |
| PlanCert frontier K=16 | 400 | 0.000 [0.000, 0.010] | 0.907 | 0.53 | 0.000 / 0.846 / 0.58 | +0.061 [+0.023, +0.098] |
| B1 oracle | 800 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 800 | 1.000 [0.990, 1.000] | 0.070 | 0.00 | 0.000 / 0.350 / 0.00 | -0.280 [-0.280, -0.280] |
| B4 even split | 800 | 0.000 [0.000, 0.010] | 1.210 | 0.82 | 0.000 / 1.195 / 0.82 | +0.015 [+0.010, +0.021] |
| B6 posterior | 800 | 0.087 [0.064, 0.119] | 0.387 | 0.00 | 0.115 / 0.400 / 0.00 | -0.014 [-0.018, -0.008] |
| B7 grid LTT | 800 | 0.000 [0.000, 0.010] | 0.750 | 0.00 | 0.000 / 0.547 / 0.00 | +0.203 [+0.193, +0.214] |
| PlanCert frontier K=8 | 800 | 0.000 [0.000, 0.010] | 0.672 | 0.03 | 0.000 / 0.561 / 0.05 | +0.112 [+0.089, +0.134] |
| PlanCert frontier K=16 | 800 | 0.000 [0.000, 0.010] | 0.668 | 0.03 | 0.000 / 0.567 / 0.06 | +0.102 [+0.079, +0.124] |
| B1 oracle | 1600 | 0.000 [0.000, 0.010] | 1.000 | 1.00 | 0.000 / 1.000 / 1.00 | +0.000 [+0.000, +0.000] |
| B2 fixed | 1600 | 1.000 [0.990, 1.000] | 0.070 | 0.00 | 0.000 / 0.350 / 0.00 | -0.280 [-0.280, -0.280] |
| B4 even split | 1600 | 0.000 [0.000, 0.010] | 1.117 | 0.00 | 0.000 / 0.885 / 0.00 | +0.233 [+0.229, +0.236] |
| B6 posterior | 1600 | 0.105 [0.079, 0.139] | 0.616 | 0.00 | 0.105 / 0.640 / 0.00 | -0.024 [-0.026, -0.021] |
| B7 grid LTT | 1600 | 0.000 [0.000, 0.010] | 0.838 | 0.00 | 0.000 / 0.709 / 0.00 | +0.129 [+0.124, +0.134] |
| PlanCert frontier K=8 | 1600 | 0.003 [0.000, 0.014] | 0.789 | 0.00 | 0.000 / 0.715 / 0.00 | +0.074 [+0.063, +0.086] |
| PlanCert frontier K=16 | 1600 | 0.000 [0.000, 0.010] | 0.794 | 0.00 | 0.000 / 0.712 / 0.00 | +0.082 [+0.072, +0.092] |
| PlanCert K=8 - B2 fixed | 400 | | +0.822 [+0.796, +0.846] | | | |
| PlanCert K=8 - B4 even split | 400 | | -0.231 [-0.257, -0.206] | | | |
| PlanCert K=8 - B6 posterior | 400 | | +0.574 [+0.549, +0.599] | | | |
| PlanCert K=8 - B7 grid LTT | 400 | | -0.231 [-0.257, -0.206] | | | |
| PlanCert K=8 - B2 fixed | 800 | | +0.603 [+0.586, +0.621] | | | |
| PlanCert K=8 - B4 even split | 800 | | -0.538 [-0.556, -0.520] | | | |
| PlanCert K=8 - B6 posterior | 800 | | +0.286 [+0.269, +0.302] | | | |
| PlanCert K=8 - B7 grid LTT | 800 | | -0.078 [-0.096, -0.059] | | | |
| PlanCert K=8 - B2 fixed | 1600 | | +0.719 [+0.709, +0.730] | | | |
| PlanCert K=8 - B4 even split | 1600 | | -0.329 [-0.339, -0.318] | | | |
| PlanCert K=8 - B6 posterior | 1600 | | +0.173 [+0.163, +0.183] | | | |
| PlanCert K=8 - B7 grid LTT | 1600 | | -0.049 [-0.059, -0.039] | | | |

H11 PlanCert K=8 violation <= 0.13 at every n: PASS

Sources: `results/gpt_proxy/W2_gptproxy_fine_{summary,raw,run}`, `results/W2_fine_{summary,raw,run}`, `data/W2_gptproxy` (from `workloads/W2/all_gptproxy`), `data/W2`.
