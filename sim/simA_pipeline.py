"""Sim A: two semantic filters in sequence, plan-level recall and precision against the oracle plan.
SYNTHETIC scores. Usage: python3 simA_pipeline.py SCENARIO NRUNS   (SCENARIO in indep, corr)
Seed: 20261105 + scenario offset. Writes results_simA_<scenario>.csv and log.
Original prototype, kept for provenance: every number in the paper comes from the plancert package
(scripts/paper_sim_tables.sh); this script selects plans by their true cost (see the README)."""
import sys, os, time, numpy as np, csv, itertools
from scipy.stats import beta as bd
from lib import bet_lower_reject

scenario = sys.argv[1]; NRUNS = int(sys.argv[2])
SEED = int(os.environ.get('SEED_OFFSET', 0)) + 20261105 + (0 if scenario == 'indep' else 1000)
# Defaults set to the paper's f = 0.3 and eps = 0.02 on Nov 27, 2026 (they were FRAC = 0.5 and MARGIN = 0.0).
FRAC = float(os.environ.get('FRAC', 0.3)); MARGIN = float(os.environ.get('MARGIN', 0.02)); NS = [int(v) for v in os.environ.get('NS', '400,800,1600').split(',')]
ONLY = os.environ.get('ONLY')
N = 100000; TR = 0.90; TP = 0.90; DELTA = 0.10
rng = np.random.default_rng(SEED)

# ---- synthetic population ----
y1 = rng.random(N) < 0.5
if scenario == 'indep':
    y2 = rng.random(N) < 0.5
    d1 = np.zeros(N); d2 = np.zeros(N)
else:
    y2 = np.where(y1, rng.random(N) < 0.8, rng.random(N) < 0.2)
    dd = rng.random(N)                      # shared difficulty: hard rows are hard for both proxies
    d1 = 0.8 * dd; d2 = 0.8 * dd
def score(y, a, b, d):
    raw = np.where(y, rng.beta(a, b, N), rng.beta(b, a, N))
    return 0.5 + (raw - 0.5) * (1 - d)
s1 = score(y1, 4, 2, d1); s2 = score(y2, 3, 1.6, d2)
P = y1 & y2

GRID = os.environ.get('GRID', 'coarse')
if GRID == 'coarse':
    LO = np.array([0, .1, .2, .3, .4, .5, .6]); HI = np.array([.5, .6, .7, .8, .9, 1.0, 1.01])
else:
    LO = np.round(np.arange(0, 0.701, 0.05), 2); HI = np.array(list(np.round(np.arange(0.5, 1.001, 0.05), 2)) + [1.01])
cfg = [(l, h) for l in LO for h in HI if l <= h]
C = len(cfg)
def op_arrays(s, y):
    pas = np.zeros((C, N), np.float32); unc = np.zeros((C, N), np.float32); wrongacc = np.zeros((C, N), np.float32)
    for c, (l, h) in enumerate(cfg):
        acc = s >= h; rej = s < l; u = ~acc & ~rej
        pas[c] = acc | (u & y); unc[c] = u; wrongacc[c] = acc & ~y
    return pas, unc, wrongacc
pas1, unc1, wa1 = op_arrays(s1, y1); pas2, unc2, wa2 = op_arrays(s2, y2)
Pf = P.astype(np.float32)
# exact population metrics for every plan (c1,c2)
tp = (pas1 * Pf) @ pas2.T
kept = pas1 @ pas2.T
posN = Pf.sum()
R_true = tp / posN; P_true = tp / np.maximum(kept, 1)
cost_true = unc1.sum(1)[:, None] + pas1 @ unc2.T       # oracle calls at execution
ORACLE_COST = float(N + y1.sum())
CAL_COST_PER_ROW = 2.0                                   # both oracle labels
feasible = (R_true >= TR) & (P_true >= TP)
best_feasible_cost = cost_true[feasible].min()
print(f"scenario={scenario} N={N} positives={int(posN)} plans={C*C} feasible={int(feasible.sum())} oracle_cost={ORACLE_COST:.0f} best_feasible_exec_cost={best_feasible_cost:.0f}", flush=True)

def sample_plan_stats(idx):
    """per-row kept indicator for all plans on sampled rows: shape (C,C,n)"""
    k = pas1[:, idx][:, None, :] * pas2[:, idx][None, :, :]
    return k
def cost_rows(idx):
    return unc1[:, idx][:, None, :] + pas1[:, idx][:, None, :] * unc2[:, idx][None, :, :]

AGG = [(i, j) for i in range(C) for j in range(C)]
oracle_cfg = cfg.index((0.0, 1.01))
# neighbours: more aggressive single-operator moves
def neighbours(c):
    l, h = cfg[c]; out = []
    li = list(LO).index(l); hi = list(HI).index(h)
    if li + 1 < len(LO) and LO[li + 1] <= h: out.append(cfg.index((LO[li + 1], h)))
    if hi - 1 >= 0 and HI[hi - 1] >= l: out.append(cfg.index((l, HI[hi - 1])))
    return out

def build_path(idxA, margin=0.0):
    kA = sample_plan_stats(idxA)                                  # (C,C,nA)
    PA = Pf[idxA]
    tpA = (kA * PA).sum(2); kpA = kA.sum(2); posA = max(PA.sum(), 1)
    RA = tpA / posA; PrA = tpA / np.maximum(kpA, 1)
    costA = cost_rows(idxA).sum(2)
    cur = (oracle_cfg, oracle_cfg); path = []
    slack = lambda a, b: (RA[a, b] - TR) / (1 - TR) + (PrA[a, b] - TP) / (1 - TP)
    while True:
        best = None
        for op in (0, 1):
            for nb in neighbours(cur[op]):
                cand = (nb, cur[1]) if op == 0 else (cur[0], nb)
                if RA[cand] < TR + margin or PrA[cand] < TP + margin: continue
                dcost = costA[cur] - costA[cand]
                dslack = max(slack(*cur) - slack(*cand), 1e-3)
                score = dcost / dslack
                if dcost <= 0: continue
                if best is None or score > best[0]: best = (score, cand)
        if best is None: break
        cur = best[1]; path.append(cur)
    return path

def frontier_plans(idxA, K, margin=0.0):
    """Candidate set learned on split A: plans whose plug-in recall and precision meet the targets, reduced to the
    (estimated cost, estimated slack) Pareto frontier and thinned to K plans."""
    kA = sample_plan_stats(idxA); PA = Pf[idxA]
    tpA = (kA * PA).sum(2); kpA = kA.sum(2); posA = max(PA.sum(), 1)
    RA = tpA / posA; PrA = tpA / np.maximum(kpA, 1); costA = cost_rows(idxA).sum(2)
    ok = (RA >= TR + margin) & (PrA >= TP + margin)
    sl = np.minimum((RA - TR) / (1 - TR), (PrA - TP) / (1 - TP))
    ids = np.argwhere(ok)
    if len(ids) == 0: return []
    order = sorted(map(tuple, ids), key=lambda p: costA[p])
    front = []; best = -np.inf
    for p in order:
        if sl[p] > best: front.append(p); best = sl[p]
    if len(front) > K:
        sel = np.unique(np.round(np.linspace(0, len(front) - 1, K)).astype(int)); front = [front[i] for i in sel]
    return front

def run_frontier(idx, K):
    n = len(idx); A, B = idx[: int(n * FRAC)], idx[int(n * FRAC):]
    pl = frontier_plans(A, K, MARGIN)
    if not pl: return (oracle_cfg, oracle_cfg)
    L = len(pl); rR, rP = test_plans(pl, B, DELTA / L, DELTA / L); ok = rR & rP
    best = (oracle_cfg, oracle_cfg); bc = np.inf
    for p, o in zip(pl, ok):
        if o and cost_true[p] < bc: best, bc = p, cost_true[p]
    return best

def test_plans(plans, idxB, alphaR, alphaP):
    ks = np.stack([pas1[p[0], idxB] * pas2[p[1], idxB] for p in plans], 1)   # (n,K)
    PB = Pf[idxB][:, None]
    ZR = PB * (ks - TR); ZP = ks * (PB - TP)
    rR = bet_lower_reject(ZR, -TR, alphaR); rP = bet_lower_reject(ZP, -TP, alphaP)
    return rR, rP

def run_ours(idx, mode, AB=None, dscale=1.0):
    n = len(idx); A, B = (idx[: int(n * FRAC)], idx[int(n * FRAC):]) if AB is None else AB
    path = build_path(A, MARGIN)
    if not path: return (oracle_cfg, oracle_cfg)
    if mode == 'FS':                      # fixed sequence, intersection-union (no delta split)
        rR, rP = test_plans(path, B, DELTA * dscale, DELTA * dscale); ok = rR & rP
        last = (oracle_cfg, oracle_cfg)
        for p, o in zip(path, ok):
            if not o: break
            last = p
        return last
    if mode == 'FS-split':                # same but delta/2 for each of recall and precision
        rR, rP = test_plans(path, B, DELTA / 2, DELTA / 2); ok = rR & rP
        last = (oracle_cfg, oracle_cfg)
        for p, o in zip(path, ok):
            if not o: break
            last = p
        return last
    if mode == 'Bonf-path':               # Bonferroni over the path, pick cheapest certified
        L = len(path); rR, rP = test_plans(path, B, DELTA / L, DELTA / L); ok = rR & rP
        last = (oracle_cfg, oracle_cfg)
        for p, o in zip(path, ok):
            if o: last = p
        return last

def run_twofold(idx):
    """Cross-fitted fixed-sequence: run on (A,B) and (B,A) at delta/2 each, return the cheaper certified plan (union bound over the two folds)."""
    n = len(idx); A, B = idx[: n // 2], idx[n // 2:]
    p1 = run_ours(idx, 'FS', (A, B), 0.5); p2 = run_ours(idx, 'FS', (B, A), 0.5)
    return p1 if cost_true[p1] <= cost_true[p2] else p2

def run_bonf_grid(idx):
    """LTT with Bonferroni over the whole plan grid, all samples used for testing."""
    plans = AGG; K = len(plans)
    rR, rP = test_plans(plans, idx, DELTA / K, DELTA / K); ok = rR & rP
    if not ok.any(): return (oracle_cfg, oracle_cfg)
    cs = np.array([cost_true[p] for p in plans]); cs[~ok] = np.inf
    return plans[int(np.argmin(cs))]

def run_posterior(idx):
    """Stretto-style: Beta(1,1) posterior lower bounds at level 1-DELTA, cheapest plan on the SAME sample,
    no correction for the search over plans (our re-implementation of the idea, not Stretto's code)."""
    k = sample_plan_stats(idx); PA = Pf[idx]
    tpn = (k * PA).sum(2); fn = posN_s = PA.sum() - tpn; fp = (k * (1 - PA)).sum(2) 
    lbR = bd.ppf(DELTA, 1 + tpn, 1 + fn); lbP = bd.ppf(DELTA, 1 + tpn, 1 + fp)
    ok = (lbR >= TR) & (lbP >= TP)
    cs = cost_true.copy(); cs[~ok] = np.inf
    if not np.isfinite(cs.min()): return (oracle_cfg, oracle_cfg)
    a, b = np.unravel_index(np.argmin(cs), cs.shape); return (int(a), int(b))

def run_even_split(idx):
    """Per-operator even split with union-bound composition. Operator j alone, other at oracle.
    Recall loss budget (1-TR)/2 each; false-positive budget rho*TR/2 each (rho=(1-TP)/TP); Bonferroni over each grid."""
    rho = (1 - TP) / TP; m = 2; Kc = C
    out = []
    for j, (pas, wa, unc, yj) in enumerate([(pas1, wa1, unc1, y1), (pas2, wa2, unc2, y2)]):
        # recall loss of op j relative to P: P rows not passed
        ZR = np.stack([Pf[idx] * (pas[c, idx] - (1 - (1 - TR) / m)) for c in range(Kc)], 1)
        ZF = np.stack([(rho * TR / m) * Pf[idx] - wa[c, idx] for c in range(Kc)], 1)
        a = DELTA / (2 * m * Kc)
        rR = bet_lower_reject(ZR, -(1 - (1 - TR) / m), a); rF = bet_lower_reject(ZF, -1.0, a)
        ok = rR & rF
        costs = unc.sum(1).astype(float); costs[~ok] = np.inf
        if not np.isfinite(costs.min()): out.append(oracle_cfg)
        else: out.append(int(np.argmin(costs)))
    return tuple(out)

def run_fixed(idx): return (cfg.index((0.2, 0.8)), cfg.index((0.2, 0.8)))

METHODS = {
    'Fixed(0.2,0.8)': run_fixed,
    'EvenSplit+union': run_even_split,
    'Posterior(same sample)': run_posterior,
    'LTT-Bonf(grid)': run_bonf_grid,
    'Ours-Bonf(path)': lambda i: run_ours(i, 'Bonf-path'),
    'Ours-FS(delta/2 split)': lambda i: run_ours(i, 'FS-split'),
    'Ours-FS(IUT)': lambda i: run_ours(i, 'FS'),
    'Ours-Frontier(K=8)': lambda i: run_frontier(i, 8),
    'Ours-Frontier(K=16)': lambda i: run_frontier(i, 16),
    'Ours-FS(2-fold)': run_twofold,
}
rows = []
t0 = time.time()
for n in NS:
    stats = {m: dict(viol=0, cost=[], oraclefb=0) for m in METHODS}
    for r in range(NRUNS):
        idx = rng.integers(0, N, n)           # i.i.d. uniform with replacement
        for m, f in METHODS.items():
            if ONLY and m not in ONLY.split(';'): continue
            pl = f(idx)
            viol = (R_true[pl] < TR) or (P_true[pl] < TP)
            tot = cost_true[pl] + (CAL_COST_PER_ROW * n if m != 'Fixed(0.2,0.8)' else 0)
            st = stats[m]; st['viol'] += viol; st['cost'].append(tot / ORACLE_COST)
            st['oraclefb'] += (pl == (oracle_cfg, oracle_cfg))
    for m, st in stats.items():
        if ONLY and m not in ONLY.split(';'): continue
        v = st['viol'] / NRUNS; se = (v * (1 - v) / NRUNS) ** 0.5
        rows.append(dict(scenario=scenario, n_cal=n, method=m, runs=NRUNS, violation_rate=round(float(v), 4), viol_se=round(float(se), 4),
                         mean_cost_ratio=round(float(np.mean(st['cost'])), 4), sd_cost_ratio=round(float(np.std(st['cost'])), 4),
                         oracle_fallback=round(float(st['oraclefb']) / NRUNS, 4)))
        print(rows[-1], flush=True)
    print(f"n={n} done t={time.time()-t0:.0f}s", flush=True)
rows.append(dict(scenario=scenario, n_cal=-1, method='best feasible plan (exec only, hindsight)', runs=0, violation_rate=0, viol_se=0,
                 mean_cost_ratio=round(best_feasible_cost / ORACLE_COST, 4), sd_cost_ratio=0, oracle_fallback=0))
with open(f'results_simA_{scenario}_{GRID}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
