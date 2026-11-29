# W6 planning simulation (semi-synthetic; not a result on W6)

6 simulated universes per arm (s0 = the pilot as is, s1.. = bootstrap resamples of the pilot), R = 200 replays each, n = 1800,7200,14400.

| arm | n | method | certified (mean, min, max over sims) | total cost / B1 (mean, min, max) | violation (max) |
|---|---|---|---|---|---|
| 2s | 1800 | B1 oracle | 0.000 (0.000, 0.000) | 1.000 (1.000, 1.000) | 0.000 |
| 2s | 1800 | PlanCert frontier K=8 | 0.967 (0.955, 0.980) | 0.286 (0.277, 0.294) | 0.000 |
| 2s | 7200 | B1 oracle | 0.000 (0.000, 0.000) | 1.000 (1.000, 1.000) | 0.000 |
| 2s | 7200 | PlanCert frontier K=8 | 1.000 (1.000, 1.000) | 0.308 (0.303, 0.312) | 0.000 |
| 2s | 14400 | B1 oracle | 0.000 (0.000, 0.000) | 1.000 (1.000, 1.000) | 0.000 |
| 2s | 14400 | PlanCert frontier K=8 | 1.000 (1.000, 1.000) | 0.384 (0.382, 0.387) | 0.000 |
| 3s | 1800 | B1 oracle | 0.000 (0.000, 0.000) | 1.000 (1.000, 1.000) | 0.000 |
| 3s | 1800 | PlanCert frontier K=8 | 0.933 (0.920, 0.940) | 0.266 (0.248, 0.288) | 0.005 |
| 3s | 7200 | B1 oracle | 0.000 (0.000, 0.000) | 1.000 (1.000, 1.000) | 0.000 |
| 3s | 7200 | PlanCert frontier K=8 | 1.000 (1.000, 1.000) | 0.256 (0.250, 0.266) | 0.000 |
| 3s | 14400 | B1 oracle | 0.000 (0.000, 0.000) | 1.000 (1.000, 1.000) | 0.000 |
| 3s | 14400 | PlanCert frontier K=8 | 1.000 (1.000, 1.000) | 0.332 (0.328, 0.336) | 0.000 |

Hindsight-best execution cost of the grid (per simulated universe): 2s: 0.207; 3s: 0.147, 0.149, 0.152, 0.156, 0.158, 0.158
