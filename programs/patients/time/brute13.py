import itertools, time; from engine13 import *
runs = lambda x: (lambda d: list(zip(d[::2], d[1::2])))(np.flatnonzero(np.diff(np.r_[0, x, 0])))


def one(r, o, y, pre, post):
    n = len(r); z = np.zeros(n, bool); E = runs(y)
    for s, e in E: z[max(0, s - pre):e + post] = 1
    f = lambda v: sum(not z[a:b].any() for a, b in runs(v)); a = [r[s:e].any() for s, e in E]; b = [o[s:e].any() for s, e in E]; return int((o.astype(int) - r)[~z].sum()), f(o) - f(r), sum(int(x) - int(w) for x, w in zip(a, b)), sum(x or w for x, w in zip(a, b))


def zs(S, N, i): T, F, L_, K = np.moveaxis(np.asarray(S, float), -1, 0); return np.stack([N.wt[i] * T - N.own[i] / N.own.sum(), N.wf[i] * F - N.own[i] / N.own.sum(), np.where(K > 0, (L_ - N.m * K) / (1 + (np.maximum(K, 1) - 1) * RHO_), 0.)], -1)


XT = np.zeros(3); EB = None


def count(Z, C): v = np.stack([(C * z).sum(-1) for z in np.moveaxis(Z, -1, 0)], -1) + XT + (0 if EB is None else EB); m = np.where((XT > 0) | (EB is not None), 1, np.stack([np.where(C > 0, z, -1).max(-1) for z in np.moveaxis(Z, -1, 0)], -1)); return ((v >= -1e-9) & (m > 1e-9)).sum(0)


def outcome(Z, S, N, C, k):
    S = np.asarray(S, float); K = S[:, 3]; v = (K > 0) / (1 + (np.maximum(K, 1) - 1) * RHO_); q = (v * K).sum(); M = max(N.wt @ S[:, 0], N.wf @ S[:, 1], (v * S[:, 2]).sum() / q / N.m if q > 0 else 0); return 3 if M >= 1 - 1e-9 else 1 if M < .8 - 1e-9 and (count(Z, C) <= k).all() else 2


if __name__ == "__main__":
    g = np.random.default_rng(int(sys.argv[1])); t0 = time.time(); bad = np.zeros(4, int); n = done = 0; V = np.zeros(4, int)
    while time.time() - t0 < float(sys.argv[2]):
        P = int(g.integers(2, 5)); pre, post = int(g.integers(0, 4)), int(g.integers(0, 4)); W = [int(x) for x in g.integers(3, 7 if P < 4 else 6, P)]; parts = []
        for i, w in enumerate(W):
            r, o = np.zeros(w, np.int8), np.zeros(w, np.int8); q = g.uniform(.15, .8); r[0], o[0] = g.random(2) < .5
            for j in range(1, w): r[j] = r[j - 1] ^ (g.random() < q); o[j] = r[j] if g.random() < .6 else o[j - 1]
            parts.append(dict(i=i, r=r, o=o, y=np.zeros(w, np.int8)))
        N = Night(parts, g.uniform(.01, .5, P), 1., pre, post, (float(g.choice([.05, .2, .25, .34, .5])), float(g.choice([2., 20., 60.])), float(g.choice([.5, 5., 20.]))), clip=int(g.choice([2, 3])) if 0 else 10); D = 40; N.cohort(D, .05, int(g.integers(1e6)), extra=float(g.integers(2))); XT[:] = N.extra; EB = g.normal(0, .3, (D, 3)) if g.random() < .5 else None; N.each = EB; N.lev = float(g.choice([.05, .2, .45])); k = int(np.floor(N.lev * D + 1e-9))
        Y = [[np.array(y, np.int8) for y in itertools.product((0, 1), repeat=w)] for w in W]; S = [np.array([one(p["r"], p["o"], y, pre, post) for y in L_]) for p, L_ in zip(parts, Y)]; true = [int(g.integers(len(L_))) for L_ in Y]; u = [np.where(g.random(w) < g.choice([0, .4, .8]), L_[c], -1) for w, L_, c in zip(W, Y, true)]; ok = [[j for j, y in enumerate(L_) if ((v < 0) | (v == y)).all()] for L_, v in zip(Y, u)]; Z = [zs(s, N, i) for i, s in enumerate(S)]
        up, lo = (np.stack([f(z[a], 0) for z, a in zip(Z, ok)]) for f in (np.max, np.min)); cu, cl = count(up, N.C), count(lo, N.C); full = list(itertools.product(*ok)); full = full if len(full) < 1500 else [full[j] for j in g.choice(len(full), 1500, replace=False)]; X = np.array([count(np.stack([z[j] for z, j in zip(Z, c)]), N.C) for c in full]); bad[0] += (X.max(0) > cu).any() or (X.min(0) < cl).any()
        if len(full) < 1500: bad[1] += (X.max(0) != cu).any() or (X.min(0) != cl).any(); n += 1
        for p, L_, c in zip(parts, Y, true): p["y"] = L_[c]
        F = N.flat; y = F([p["y"] for p in parts]); r_, rt = N.run(F([p["r"] for p in parts]), F([p["o"] for p in parts]), y, np.zeros(N.size, np.int8), second=True, want=True, batch=1, frac=0., opening=float(g.choice([0,.5,3,40])), first=float(g.choice([1,5,50])), growth=float(g.choice([0,.5])), switch=float(g.choice([0,2,20])), readers=int(g.integers(1,3))); want = outcome(np.stack([z[c] for z, c in zip(Z, true)]), [s[c] for s, c in zip(S, true)], N, N.C, k); bad[2] += r_["verdict"] != want or r_["full"] != want; V[want] += 1; done += 1
        left = [list(range(len(L_))) if not rt[a:a + w].all() else [c] for L_, c, (a, w) in zip(Y, true, N.where)]; many = list(itertools.product(*left))
        for c in [many[j] for j in g.choice(len(many), min(len(many), 60), replace=False)]: bad[3] += outcome(np.stack([z[j] for z, j in zip(Z, c)]), [s[j] for s, j in zip(S, c)], N, N.C, k) != want
    print("cases", done, "with all placements", n, "| limits do not contain a placement", bad[0], "| limits not reached", bad[1], "| verdict wrong", bad[2], "| verdict changes for another placement of the clips left out", bad[3], "| accept, more patients, stop", V[1:])
