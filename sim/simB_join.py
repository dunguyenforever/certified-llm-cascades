"""Sim B: one semantic join over M = 1000 x 1000 candidate pairs, proxy score = synthetic similarity.
SYNTHETIC. Compares uniform and importance-sampled calibration for a recall and precision certificate.
Usage: python3 simB_join.py NRUNS     Seed 20261105+5000. Writes results_simB.csv"""
import sys, time, csv, numpy as np
from lib import bet_lower_reject, hoeffding_lower_reject
NRUNS = int(sys.argv[1]); rng = np.random.default_rng(20261105 + 5000)
M = 1_000_000; PREV = 0.005; TR = 0.90; DELTA = 0.10; FRAC = 0.3; MARGIN = 0.02
y = rng.random(M) < PREV
s = np.where(y, rng.beta(5, 3, M), rng.beta(1.5, 7, M))
npos = int(y.sum())
LO = np.round(np.arange(0, 0.601, 0.05), 2); HI = np.array(list(np.round(np.arange(0.5, 1.001, 0.05), 2)) + [1.01])
cfg = [(l, h) for l in LO for h in HI if l <= h]; C = len(cfg)
cl = np.array([c[0] for c in cfg]); ch = np.array([c[1] for c in cfg])
sp = np.sort(s[y]); sn = np.sort(s[~y]); ss = np.sort(s)
cnt_ge = lambda arr, t: len(arr) - np.searchsorted(arr, t, side='left')
TPc = np.array([cnt_ge(sp, l) for l in cl], float)               # positives passed (accepted or confirmed)
FPc = np.array([cnt_ge(sn, h) for h in ch], float)               # negatives accepted by the proxy
costc = np.array([np.searchsorted(ss, h, side='left') - np.searchsorted(ss, l, side='left') for l, h in cfg], float)
Rtrue = TPc / npos; Ptrue = TPc / np.maximum(TPc + FPc, 1)
print(f"M={M} positives={npos} configs={C}", flush=True)

def decide(sv):
    """kept indicator for sampled scores, all configs: (n,C)"""
    acc = sv[:, None] >= ch[None, :]; rej = sv[:, None] < cl[None, :]
    return acc, (~acc & ~rej)
g = s ** 2
q_is = 0.3 / M + 0.7 * g / g.sum(); q_is /= q_is.sum(); cdf_is = np.cumsum(q_is)
q_un = np.full(M, 1.0 / M)

def draw(design, n):
    if design == 'uniform': return rng.integers(0, M, n)
    return np.minimum(np.searchsorted(cdf_is, rng.random(n)), M - 1)

def stats(idx, q, need_prec):
    sv = s[idx]; yv = y[idx].astype(float)[:, None]
    acc, unc = decide(sv); kept = acc | (unc & (yv > 0))
    wt = (q.min() / q[idx])[:, None]                       # weights in (0,1]
    ZR = wt * yv * (kept - TR)
    # precision target PT_ in {None,0.9}: z = kept*(P-TP)
    ZP = None
    return kept, yv, wt, ZR, acc

def run(design, n, TPt, method):
    q = q_is if design == 'IS' else q_un
    idx = draw(design, n); nA = int(n * FRAC); A, B = idx[:nA], idx[nA:]
    # --- learn candidate frontier on A (self-normalised HT estimates)
    sv = s[A]; yv = y[A].astype(float)[:, None]; acc, unc = decide(sv); kept = acc | (unc & (yv > 0))
    w = (1.0 / q[A])[:, None]
    tp = (w * yv * kept).sum(0); pos = max((w * yv).sum(), 1e-9); kp = (w * kept).sum(0)
    RA = tp / pos; PA = tp / np.maximum(kp, 1e-9)
    ok = (RA >= TR + MARGIN) & ((PA >= TPt + MARGIN) if TPt > 0 else True)
    costA = (w * unc).sum(0)
    sl = np.minimum((RA - TR) / (1 - TR), ((PA - TPt) / (1 - TPt)) if TPt > 0 else 9.0)
    ids = [c for c in np.argsort(costA) if ok[c]]
    front = []; best = -np.inf
    for c in ids:
        if sl[c] > best: front.append(c); best = sl[c]
    K = 8
    if len(front) > K:
        sel = np.unique(np.round(np.linspace(0, len(front) - 1, K)).astype(int)); front = [front[i] for i in sel]
    if not front: return None
    L = len(front)
    # --- test on B
    sv = s[B]; yv = y[B].astype(float)[:, None]; acc, unc = decide(sv); kept = (acc | (unc & (yv > 0)))[:, front]
    wt = (q.min() / q[B])[:, None]
    ZR = wt * yv * (kept - TR)
    if method == 'betting':
        rR = bet_lower_reject(ZR, -TR, DELTA / L)
        rP = bet_lower_reject(wt * kept * (yv - TPt), -TPt, DELTA / L) if TPt > 0 else np.ones(L, bool)
    else:
        rR = hoeffding_lower_reject(ZR, -TR, 1 - TR, DELTA / L)
        rP = hoeffding_lower_reject(wt * kept * (yv - TPt), -TPt, 1 - TPt, DELTA / L) if TPt > 0 else np.ones(L, bool)
    okk = rR & rP
    cs = np.where(okk, costc[front], np.inf)
    if not np.isfinite(cs.min()): return None
    return front[int(np.argmin(cs))]

rows = []; t0 = time.time()
for TPt in (0.9, 0.0):
    for n in (20000, 80000, 160000):
        for design, method in (('uniform', 'betting'), ('IS', 'betting'), ('uniform', 'hoeffding'), ('IS', 'hoeffding')):
            viol = 0; costs = []; fb = 0
            for r in range(NRUNS):
                c = run(design, n, TPt, method)
                if c is None: costs.append(1.0 + 0.0); fb += 1; 
                else:
                    viol += (Rtrue[c] < TR) or (TPt > 0 and Ptrue[c] < TPt)
                    costs.append((costc[c] + n) / M)
                if c is None: costs[-1] = (M + n) / M
            v = viol / NRUNS
            rows.append(dict(precision_target=TPt, n_cal=n, design=design, test=method, runs=NRUNS, violation_rate=round(float(v), 4),
                             viol_se=round(float((v * (1 - v) / NRUNS) ** .5), 4), mean_cost_ratio=round(float(np.mean(costs)), 4),
                             oracle_fallback=round(fb / NRUNS, 4)))
            print(rows[-1], f"t={time.time()-t0:.0f}s", flush=True)
best = [i for i in range(C) if Rtrue[i] >= TR and Ptrue[i] >= 0.9]
bf = min(costc[best]) / M
bf0 = min(costc[[i for i in range(C) if Rtrue[i] >= TR]]) / M
print("hindsight best feasible exec cost ratio (precision .9):", bf, " (recall only):", bf0)
rows.append(dict(precision_target='hindsight', n_cal=0, design='-', test='-', runs=0, violation_rate=0, viol_se=0,
                 mean_cost_ratio=round(float(bf), 4), oracle_fallback=0, hindsight_recall_only=round(float(bf0), 4)))
for r in rows:
    r.setdefault('hindsight_recall_only', '')  # only the hindsight row has a value
with open('results_simB.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
