import numpy as np; from numba import njit
PRE = 6; C = 10; JJ = 6


@njit(cache=True)
def runs(x):
    n = len(x); s = np.empty(n // 2 + 1, np.int64); e = np.empty(n // 2 + 1, np.int64); k = 0; i = 0
    while i < n:
        if x[i]:
            j = i
            while j < n and x[j]: j += 1
            s[k] = i; e[k] = j; k += 1; i = j
        else: i += 1
    return s[:k], e[:k]


@njit(cache=True)
def parts(y, o, w):
    n = len(y); z = np.zeros(n, np.int8); s, e = runs(y); T = F = L = K = 0.; ro = rw = 0
    for k in range(len(s)):
        z[max(0, s[k] - PRE):min(n, e[k] + PRE)] = 1; a = o[s[k]:e[k]].any(); b = w[s[k]:e[k]].any(); L += int(a) - int(b); K += a or b
    for i in range(n): T += 0 if z[i] else int(w[i]) - int(o[i])
    for q, g in ((o, -1), (w, 1)):
        s, e = runs(q)
        for k in range(len(s)): F += 0 if z[s[k]:e[k]].any() else g
        if g < 0: ro = len(s)
        else: rw = len(s)
    return T, F, L, K, ro, rw


@njit(cache=True)
def clip(R, c):
    if c >= 0: R[c * C:(c + 1) * C] = 1


@njit(cache=True)
def differences(y, o, w, ends):
    n = len(y); R = np.zeros(n, np.int8); d = o != w
    for i in range(n):
        if d[i]:
            for c in range(max(0, i - PRE) // C, min(n - 1, i + PRE) // C + 1): clip(R, c)
    i = 0
    while i < n:
        if not (d[i] and y[i]): i += 1; continue
        l = r = i; a = bool(o[i]); b = bool(w[i])
        while True:
            while l > 0 and R[l - 1] and y[l - 1]: l -= 1; a |= bool(o[l]); b |= bool(w[l])
            while r < n - 1 and R[r + 1] and y[r + 1]: r += 1; a |= bool(o[r]); b |= bool(w[r])
            if a and b and not ends: break
            left = l > 0 and not R[l - 1]; right = r < n - 1 and not R[r + 1]
            if not (left or right): break
            if left: clip(R, (l - 1) // C)
            if right: clip(R, (r + 1) // C)
        i = r + 1
    for p, q in ((o, w), (w, o)):
        s, e = runs(p)
        for k in range(len(s)):
            a, b = s[k], e[k]
            if not d[max(0, a - 1):min(n, b + 1)].any(): continue
            u, v = max(0, a - PRE), min(n, b + PRE); seen = False
            for i in range(u, v):
                if R[i] and y[i]: seen = True; break
            i = u
            while i < v and not seen:
                if not R[i]:
                    clip(R, i // C)
                    for j in range(max(u, i // C * C), min(v, (i // C + 1) * C)): seen |= bool(y[j])
                i += 1
    return R


@njit(cache=True)
def lowest(y, o, w, R):
    k = 0; op = False
    for i in range(len(y)):
        if R[i]:
            if not y[i]: op = False
            elif not op and (o[i] or w[i]): op = True; k += 1
    return k


@njit(cache=True)
def cost(y, R, out):
    n = len(y); cells = opens = extra = 0; i = 0
    while i < n:
        if not R[i]: i += 1; continue
        j = i
        while j < n and R[j]: j += 1
        cells += j - i; opens += 1; a = 0
        while a < 3 and i + a < j and y[i + a]: a += 1
        if i > 0 and 0 < a < 3: extra += 3 - a
        a = 0
        while a < 3 and j - 1 - a >= i and y[j - 1 - a]: a += 1
        if j < n and 0 < a < 3: extra += 3 - a
        i = j
    out[1] = cells; out[2] = opens; out[3] = extra


@njit(cache=True)
def steps(y, o, w, ends):
    n = len(y); out = np.zeros((JJ + 2, 4)); R = differences(y, o, w, ends); first = R.copy(); out[0, 0] = lowest(y, o, w, R); cost(y, R, out[0]); j = 0; s, e = runs(o & w)
    for k in range(len(s)):
        if j == JJ: break
        a = s[k]
        if R[a] and (a == 0 or R[a - 1]): continue
        clip(R, a // C); clip(R, a // C - 1); j += 1; out[j, 0] = lowest(y, o, w, R); cost(y, R, out[j])
    for q in range(j + 1, JJ + 1): out[q] = out[j]
    for c in range((n - 1) // C + 1):
        if (o[c * C:(c + 1) * C] | w[c * C:(c + 1) * C]).any(): clip(R, c - 1); clip(R, c); clip(R, c + 1) if (c + 1) * C < n else None
    op = False; i = 0
    while i < n:
        if R[i]: op = bool(y[i]) and (op or bool(o[i]) or bool(w[i]))
        elif op:
            j = i
            while j < n and not R[j]: j += 1
            if j < n and y[j]: clip(R, i // C); continue
            op = False
        i += 1
    out[JJ + 1, 0] = lowest(y, o, w, R); cost(y, R, out[JJ + 1]); return out, first


@njit(cache=True)
def record(y, G, P):
    m = len(P); E = np.zeros((m, 6)); S = np.zeros((2, m, JJ + 2, 4)); off = np.zeros(m)
    for i in range(m): o, w = G[P[i, 0]], G[P[i, 1]]; E[i] = np.array(parts(y, o, w)); S[0, i], _ = steps(y, o, w, False); S[1, i], _ = steps(y, o, w, True); off[i] = (o == 0).sum()
    return E, S, off


@njit(cache=True)
def certain(y, o, w, R, tries, seed):
    np.random.seed(seed); n = len(y); a = parts(y, o, w); k = lowest(y, o, w, R); bad = low = 0
    for t in range(tries):
        z = y.copy(); i = 0; q = np.random.random()
        while i < n:
            b = np.int8(np.random.random() < q); l = 3 + np.random.randint(0, 40)
            for j in range(i, min(n, i + l)):
                if not R[j]: z[j] = b
            i += l
        e = parts(z, o, w); bad += e[0] != a[0] or e[1] != a[1] or e[2] != a[2]; low += e[3] < k
    return bad, low


@njit(cache=True)
def score(L, K, c, m, rho): return (L - c * m * K) / (1 - rho + rho * K) if K > 0 else 0.


@njit(cache=True)
def upper(L, K, c, m, rho): return -c * m / rho if L < 0 else score(L, K, c, m, rho)


@njit(cache=True)
def passes(L, K, D, lv, m, rho, bound, low):
    n = len(L); x = np.empty(n, np.float32); s = 0.
    for i in range(n): s += upper(L[i], K[i], .8, m, rho) if bound else score(L[i], K[i], .8, m, rho); x[i] = upper(L[i], K[i], 1., m, rho) if bound else score(L[i], K[i], 1., m, rho)
    if not s < -1e-9: return False
    t = np.dot(D, x); h = 0
    for v in t: h += v + 1 - m >= -1e-6
    return h / len(D) <= lv + 1e-12


@njit(cache=True)
def counted(L, K, ok, Ds, looks, lvs, m, rho):
    for l in range(len(looks)):
        n = looks[l]
        if ok[l] and passes(L[:n], K[:n], Ds[l], lvs[l], m, rho, False, 0): return l
    return -1


@njit(cache=True)
def rule(L, K, Kp, S, ok, Ds, looks, lvs, m, rho, fac):
    N = len(L); lev = np.zeros(N, np.int64); low = S[:, 0, 0].copy(); at = -1; n = 0; tried = False
    for l in range(len(looks)):
        n = looks[l]
        if not ok[l] or fac > 0 and not passes(L[:n], fac * Kp[:n], Ds[l], lvs[l], m, rho, False, 0): continue
        tried = True; done = passes(L[:n], low[:n], Ds[l], lvs[l], m, rho, True, 0); j = 0
        while not done and lev[:n].min() < JJ:
            j += 1
            for b in range(0, n, 15):
                for u in range(b, min(n, b + 15)): lev[u] = max(lev[u], j); low[u] = S[u, lev[u], 0]
                if passes(L[:n], low[:n], Ds[l], lvs[l], m, rho, True, 0): done = True; break
        if not done:
            lev[:n] = JJ + 1; low[:n] = K[:n]; done = passes(L[:n], K[:n], Ds[l], lvs[l], m, rho, False, 0)
        if done: at = l; break
    c = np.zeros(3); a = np.zeros(3)
    for u in range(n): c += S[u, lev[u], 1:]; a += S[u, 0, 1:]
    return at, n, c, a
