"""Hand-checkable twelve-unit toy plan (Appendix A of earlier drafts; the submitted paper no longer contains it). Pure bookkeeping, no randomness."""
o1 = [1,1,1,1,1,1,0,0,0,0,1,0]; o2 = [1,1,1,0,1,1,1,0,0,1,1,0]
d1 = ['A','O','O','A','R','A','R','O','A','R','O','R']      # proxy decision at predicate 1
d2 = {1:'A',2:'O',3:'R',4:'A',6:'A',9:'A',11:'O'}           # decision at predicate 2, only for units that reach it
N = 12; tau = 0.75
Y = [int(a and b) for a, b in zip(o1, o2)]
passed1 = [d == 'A' or (d == 'O' and o1[i]) for i, d in enumerate(d1)]
reach2 = [i + 1 for i in range(N) if passed1[i]]
assert sorted(reach2) == sorted(d2)
yhat = []
for i in range(N):
    if not passed1[i]: yhat.append(0); continue
    d = d2[i + 1]; yhat.append(int(d == 'A' or (d == 'O' and o2[i])))
zR = [Y[i] * (yhat[i] - tau) for i in range(N)]; zP = [yhat[i] * (Y[i] - tau) for i in range(N)]
calls1 = sum(1 for d in d1 if d == 'O'); calls2 = sum(1 for k, d in d2.items() if d == 'O')
print("Y*", [i+1 for i in range(N) if Y[i]], "Yhat", [i+1 for i in range(N) if yhat[i]])
print("recall", sum(a*b for a,b in zip(Y,yhat))/sum(Y), "precision", sum(a*b for a,b in zip(Y,yhat))/sum(yhat))
print("sum zR", sum(zR), "sum zP", sum(zP), "mu", sum(zR)/N, sum(zP)/N)
print("oracle calls plan", calls1 + calls2, "oracle plan", N + sum(o1))
for i in range(N): print(i+1, o1[i], o2[i], Y[i], d1[i], d2.get(i+1,'-'), yhat[i], zR[i], zP[i])
