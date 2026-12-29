import sys, itertools as it, numpy as np, time; from numpy.random import default_rng
RHO = .124; g = default_rng(int(sys.argv[1])); LIMIT = float(sys.argv[2]); START = time.time()
def spans(x): d = np.flatnonzero(np.diff(np.r_[0, np.asarray(x) > 0, 0])); return list(zip(d[::2], d[1::2]))
def measure(y, o, w, pre, post):
    near = np.zeros(len(y), bool); ev = spans(y); lost = met = 0
    for a, b in ev: near[max(0, a - pre):b + post] = True; p, q = o[a:b].any(), w[a:b].any(); lost += int(p) - int(q); met += p or q
    fe = [sum(not near[a:b].any() for a, b in spans(v)) for v in (o, w)]; return lost, fe[1] - fe[0], int((w.astype(int) - o)[~near].sum()), int(met)
def differences(y, o, w, pre, post, ends):
    n = len(y); r = np.zeros(n, bool)
    for t in np.flatnonzero(o != w): r[max(0, t - post):t + pre + 1] = True
    so, sw = set(spans(o)), set(spans(w))
    for a, b in so ^ sw:
        a0, b0 = max(0, a - post), min(n, b + pre)
        if not (r[a0:b0] & (y[a0:b0] > 0)).any():
            for t in range(a0, b0):
                r[t] = True
                if y[t]: break
    for a, b in spans(y):
        t = [i for i in range(a, b) if o[i] != w[i]]
        if not t: continue
        if ends: r[max(0, a - 1):b + 1] = True; continue
        for c in t:
            l = h = c; p, q = o[l], w[l]
            while not (p and q) and (l > max(0, a - 1) or h < min(n - 1, b)):
                if l > max(0, a - 1): l -= 1; r[l] = True; p |= o[l] & y[l]; q |= w[l] & y[l]
                if h < min(n - 1, b): h += 1; r[h] = True; p |= o[h] & y[h]; q |= w[h] & y[h]
    return r
def lowest(y, o, w, r):
    k = 0; seen = False
    for t in range(len(y)):
        if r[t] and not y[t]: seen = False
        elif r[t] and (o[t] or w[t]) and not seen: k += 1; seen = True
    return k
def s(L, K, m): return (L - m * K) / (1 - RHO + RHO * K) if K > 0 else 0.
def allowed(y, least): return least < 2 or all(b - a >= least for a, b in spans(y))
def draw(n, least):
    while True:
        y = np.zeros(n, int); t = int(g.integers(0, 4))
        while t < n: d = int(g.integers(max(least, 1), max(least, 1) + 4)); y[t:t + d] = 1; t += d + int(g.integers(1, 5))
        if allowed(y, least): return y
def patient(least, ends):
    recs = []
    for _ in range(int(g.integers(1, 3))):
        n = int(g.integers(5, 10)); pre, post = PP; y = draw(n, least); o = (g.random(n) < .5).astype(int); w = np.where(g.random(n) < g.choice([.7, .9, 1.]), o, 1 - o); r = differences(y, o, w, pre, post, ends) | (g.random(n) < g.choice([0, .3, .6])); recs.append((y, o, w, r))
    base = np.sum([measure(y, o, w, *PP) for y, o, w, r in recs], 0); Ks = {0}; wrong = 0; dep = set()
    for y, o, w, r in recs:
        f = np.flatnonzero(~r); own = set()
        for c in it.product((0, 1), repeat=len(f)):
            v = y.copy(); v[f] = c
            if not allowed(v, least): continue
            q = measure(v, o, w, *PP); wrong += q[:3] != measure(y, o, w, *PP)[:3]; own.add(q[3])
        Ks = {a + b for a in Ks for b in own}
    return base, sorted(Ks), sum(lowest(y, o, w, r) for y, o, w, r in recs), wrong, sum(o.sum() + w.sum() > 0 for y, o, w, r in recs)
R = {}
while time.time() - START < LIMIT:
    least = int(g.choice([1, 2, 3])); ends = bool(g.integers(2)); PP = (int(g.integers(0, 3)), int(g.integers(0, 3))); P = [patient(least, ends) for _ in range(int(g.integers(2, 5)))]; m = float(g.choice([.05, .05, .1, .3])); C = g.multinomial(len(P), np.ones(len(P)) / len(P), size=40); lv = int(g.choice([0, 1, 4, 12])); e = float(g.choice([0, 1 - m]))
    def ok(K, K2=None):
        K2 = K if K2 is None else K2; a = sum(s(p[0][0], k, .8 * m) for p, k in zip(P, K)); z = np.array([s(p[0][0], k, m) for p, k in zip(P, K2)]); return a < -1e-12 and ((C @ z + e) >= -1e-12).sum() <= lv
    truth = [ok(K) for K in it.product(*[p[1] for p in P])]; sure = all(truth); low = [p[2] for p in P]; big = 10 ** 9
    pick = lambda mm, top: [p[2] if RHO * p[0][0] > -mm * (1 - RHO) else (top or p[1][-1]) for p in P]
    v = dict(states=1, truths=len(truth), certain=sure, numerators_change=sum(p[3] for p in P), lowest_above_least=sum(p[2] > p[1][0] for p in P), lowest_below_least=sum(p[2] < p[1][0] for p in P)); full = ok([p[0][3] for p in P])
    for nm, a in (("lowest count for all", ok(low)), ("rule, largest count for gain", ok(pick(.8 * m, 0), pick(m, 0))), ("rule, limit for gain", ok(pick(.8 * m, big), pick(m, big)))): v[nm + ": accepted"] = a; v[nm + ": not certain"] = a and not sure; v[nm + ": late"] = sure and not a; v[nm + ": full refuses"] = a and not full
    k = "shortest event %d" % least + (", followed to both ends" if ends else ", followed until both versions meet it"); R.setdefault(k, {}); [R[k].__setitem__(x, R[k].get(x, 0) + int(y)) for x, y in v.items()]
for k in sorted(R): print(k, R[k])
