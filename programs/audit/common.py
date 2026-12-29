import numpy as np; np.seterr(all="ignore")
def runs(x): d = np.flatnonzero(np.diff(np.r_[0, (np.asarray(x) > 0).astype(int), 0])); return d[::2], d[1::2]
def table(y, o):
    m = min(len(y), len(o)); y, o = y[:m], o[:m]
    c = lambda x: np.r_[0, np.cumsum(x > 0)]; s, e = runs(y); a, b = runs(o); Y, O = c(y), c(o); f = O[e] > O[s]; t = Y[b] > Y[a]; y, o = y > 0, o > 0; return np.array([f.sum(), len(s), t.sum(), len(a), (y & o).sum(), (~y & o).sum(), (y & ~o).sum(), (~y & ~o).sum()], float)
def f1(t): se, pp = t[..., 0] / t[..., 1], t[..., 2] / t[..., 3]; return 200 * se * pp / (se + pp)
def ft(t): return 200 * t[..., 4] / (2 * t[..., 4] + t[..., 5] + t[..., 6])
def audit(name, S, who, V, show=True):
    W = []; 
    for v in V:
        if W and all(np.array_equal(S[W[-1][-1]][k][0], S[v][k][0]) for k in S[v]): W[-1].append(v)
        else: W.append([v])
    T = {w[0]: {k: table(S[w[0]][k][1], S[w[0]][k][0]) for k in S[w[0]]} for w in W}; R = []
    for a, b in zip(W, W[1:]):
        x, z = T[a[0]], T[b[0]]; X, Z = sum(x.values()), sum(z.values()); P = {}
        for k in x: P[who[k]] = P.get(who[k], 0) + np.array([x[k][0] - z[k][0], x[k][1]])
        q = np.array(list(P.values())); v = 1 / (1 + .124 * np.maximum(q[:, 1] - 1, 0)); L = 100 * q[:, 0].sum() / q[:, 1].sum(); LW = 100 * (v * q[:, 0]).sum() / (v * q[:, 1]).sum()
        r = dict(detector=name, old=a[0] + (" to " + a[-1] if len(a) > 1 else ""), new=b[0] + (" to " + b[-1] if len(b) > 1 else ""), f1_old=f1(X), f1_new=f1(Z), time_old=ft(X), time_new=ft(Z), found_old=100 * X[0] / X[1], found_new=100 * Z[0] / Z[1], false_old=X[3] - X[2], false_new=Z[3] - Z[2], events=X[1], persons=len(P), lost=L, lost_weighted=LW); R.append(r)
        if show: print("%-28s %-16s -> %-16s event F1 %5.1f -> %5.1f | time F1 %5.1f -> %5.1f | found %5.1f -> %5.1f%% | false %5d -> %5d | lost %+5.1f%% (weighted %+5.1f%%) of %d events, %d persons %s" % (name, r["old"], r["new"], r["f1_old"], r["f1_new"], r["time_old"], r["time_new"], r["found_old"], r["found_new"], r["false_old"], r["false_new"], L, LW, X[1], len(P), "<< F1 up, beyond the margin" if r["f1_new"] > r["f1_old"] and max(L, LW) >= 5 else ""))
    if len(W) == 1: X = sum(T[W[0][0]].values()); print(name, "one distinct version only:", V, "event F1 %.1f found %.1f%%" % (f1(X), 100 * X[0] / X[1]))
    return R
