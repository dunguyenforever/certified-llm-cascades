"""Builds ../simA_table.tex and ../simB_table.tex from the CSV outputs. No numbers are typed by hand."""
import csv, os
def load(fn):
    return list(csv.DictReader(open(fn))) if os.path.exists(fn) else []
NAMES = [('Fixed(0.2,0.8)', 'B2 Fixed thresholds (no certificate)'), ('EvenSplit+union', 'B4-style even split, union bound'),
         ('Posterior(same sample)', 'B6-style posterior, same sample'), ('LTT-Bonf(grid)', 'B7 Bonferroni over the grid'),
         ('Ours-Bonf(path)', '\\plancert{}, Bonferroni over path'), ('Ours-FS(delta/2 split)', '\\plancert{}, fixed sequence, $\\delta/2$ split'),
         ('Ours-FS(IUT)', '\\plancert{}, fixed sequence, IUT'), ('Ours-FS(2-fold)', '\\plancert{}, fixed sequence, 2-fold'),
         ('Ours-Frontier(K=8)', '\\plancert{}, frontier $K=8$')]
def cell(r):
    return f"{float(r['violation_rate']):.3f} / {float(r['mean_cost_ratio']):.2f}"
def tabA(grid, label, caption, names, scs=('indep', 'corr')):
    data = {}
    ns = set()
    for sc in scs:
        for r in load(f'results_simA_{sc}_{grid}.csv'):
            if int(r['n_cal']) > 0: data[(sc, r['method'], int(r['n_cal']))] = r; ns.add(int(r['n_cal']))
            else: data[(sc, 'hind', 0)] = r
    ns = sorted(ns)
    if not ns: return ''
    runs = [r for r in data.values()][0]['runs']
    k = len(scs)
    head = (r"& \multicolumn{%d}{c}{indep} & \multicolumn{%d}{c}{corr} \\" % (len(ns), len(ns)) + "\n" + r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (1 + len(ns), 2 + len(ns), 1 + 2 * len(ns))) if k == 2 else ""
    out = [r"\begin{table}[t]" if k == 1 else r"\begin{table*}[t]", r"\centering\small", r"\caption{" + caption + r"}", r"\label{" + label + "}",
           (r"\resizebox{\columnwidth}{!}{" if k == 1 else "") + r"\begin{tabular}{@{}l" + "c" * (k * len(ns)) + r"@{}}", r"\toprule", head,
           "Method & " + " & ".join([f"$n={n}$" for n in ns] * k) + r" \\", r"\midrule"]
    for key, nm in names:
        cells = []
        for sc in scs:
            for n in ns:
                r = data.get((sc, key, n)); cells.append(cell(r) if r else '--')
        out.append(nm + " & " + " & ".join(cells) + r" \\")
    h = [data.get((sc, 'hind', 0)) for sc in scs]
    if all(h):
        out.append(r"\midrule")
        out.append("Hindsight best feasible plan, execution only & " + " & ".join(r"\multicolumn{%d}{c}{%.2f}" % (len(ns), float(x['mean_cost_ratio'])) for x in h) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}" + ("}" if k == 1 else ""), r"\end{table}" if k == 1 else r"\end{table*}"]
    return "\n".join(out)
capA = ("Simulated, setup A (two filters, $10^5$ rows, 2304 plans, $\\Tr=\\Tp=0.9$, $\\delta=0.1$). Each cell: violation rate / total cost "
        "(execution plus calibration labels) as a fraction of the always-oracle cost, over %s repetitions. The standard error of a violation rate near $0.1$ is about $0.015$. Calibration size $n$ in rows.")
runsA = ''
for sc in ('indep',):
    rr = load(f'results_simA_{sc}_coarse.csv')
    if rr: runsA = rr[0]['runs']
t = tabA('coarse', 'tab:simA', capA % runsA, NAMES)
tf = tabA('fine', 'tab:simAfine', "Simulated, setup A, indep scenario, finer grid ($28{,}900$ plans), 200 repetitions. Cell: violation rate / cost ratio. Only the methods listed were run.", [n for n in NAMES if n[0] in ('LTT-Bonf(grid)', 'Ours-FS(IUT)', 'Ours-Frontier(K=8)', 'Posterior(same sample)')], scs=('indep',))
open('../simA_table.tex', 'w').write(t + "\n" + tf + "\n")
# ---- setup B
rows = load('results_simB.csv')
out = [r"\begin{table}[t]", r"\centering\small", r"\caption{Simulated, setup B (one join, $10^6$ pairs, 0.5\% positives, $\Tr=0.9$, $\delta=0.1$). Cell: violation rate / total cost as a fraction of the always-oracle cost, with the share of repetitions that fell back to the oracle plan in brackets. Betting test unless stated.}\label{tab:simB}",
       r"\resizebox{\columnwidth}{!}{\begin{tabular}{@{}llccc@{}}", r"\toprule", r"Precision target & Design & $n=2\!\times\!10^4$ & $8\!\times\!10^4$ & $1.6\!\times\!10^5$ \\", r"\midrule"]
hind = [r for r in rows if r['precision_target'] == 'hindsight']
for pt, ptn in (('0.9', '0.9'), ('0.0', 'none')):
    for des, test, nm in (('uniform', 'betting', 'uniform'), ('IS', 'betting', 'importance'), ('uniform', 'hoeffding', 'uniform, Hoeffding')):
        cs = []
        for n in (20000, 80000, 160000):
            r = [x for x in rows if x['precision_target'] == pt and int(x['n_cal']) == n and x['design'] == des and x['test'] == test]
            cs.append((cell(r[0]) + f" [{float(r[0]['oracle_fallback']):.2f}]") if r else '--')
        out.append(f"{ptn} & {nm} & " + " & ".join(cs) + r" \\")
    out.append(r"\midrule")
if hind:
    out.append(r"\multicolumn{5}{@{}l}{Hindsight best feasible execution cost: %.3f (precision 0.9), %.3f (recall only).} \\" % (float(hind[0]['mean_cost_ratio']), float(hind[0]['hindsight_recall_only'])))
out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open('../simB_table.tex', 'w').write("\n".join(out) + "\n" if rows else "")
