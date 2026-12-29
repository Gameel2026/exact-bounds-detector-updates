import sys, os; sys.path.insert(0, "STUDY/af/final"); from base import *; from numba import njit; RULE = AF + "rule/"
NEW = ("TatenoGlass", "Sarkar", "LakeMoorman", "Lian", "Zhou"); FILE = lambda db, v, k="": RULE + "out/%s/%s/%s" % (db, v, k + ".npz" if k else "")


def intervals(db, k):
    z = np.load(OUT(db, "stream", k)); t = z["beats"] / float(z["fs"]); r = np.diff(t); ok = (r >= .2) & (r <= 3.); return t[:-1][ok], t[1:][ok], r[ok]


@njit(cache=True)
def ks_block(d, cdf, edges, c, n):
    out = np.zeros(len(c))
    for i in range(len(c)):
        a = max(0, min(i - n // 2, len(d) - n)); q = c[i]; h = np.zeros(len(edges) + 1)
        for j in range(a, min(a + n, len(d))): h[np.searchsorted(edges, d[j])] += 1
        s = m = 0.
        for j in range(len(h)): s += h[j]; m = max(m, abs(s / n - cdf[q, j]))
        x = (np.sqrt(n) + .12 + .11 / np.sqrt(n)) * m; p = 0.; g = 1.
        for j in range(1, 101): u = g * 2 * np.exp(-2 * j * j * x * x); p += u; g = -g
        out[i] = 1. if x < .2 else min(max(p, 0.), 1.)
    return out


EDGES = np.arange(-1000, 1001, 10) / 1000.
def classes(m): return np.clip(((m * 1000 - 350) // 50).astype(int), 0, 15)


def templates():
    H = np.zeros((16, len(EDGES) + 1))
    for k, s in records("afdb"):
        a, b, r = intervals("afdb", k); d = np.diff(r, prepend=r[0]); E, h = truth("afdb", k, flutter=False, least=0.)
        for x, y in E:
            i = np.flatnonzero((a >= x) & (b <= y))[1:]
            for j in range(0, len(i) - 99, 100): q = i[j:j + 100]; H[classes(np.array([r[q].mean()]))[0]] += np.bincount(np.searchsorted(EDGES, d[q]), minlength=len(EDGES) + 1)
    n = H.sum(1); full = np.flatnonzero(n >= 100); return np.array([np.cumsum(H[full[np.argmin(abs(full - q))]]) / n[full[np.argmin(abs(full - q))]] for q in range(16)]), n


def tateno(r, T, n=100):
    d = np.diff(r, prepend=r[0]); c = np.cumsum(np.r_[0., r]); a = np.maximum(0, np.minimum(np.arange(len(r)) - n // 2, len(r) - n)); return ks_block(d, T, EDGES, classes((c[np.minimum(a + n, len(r))] - c[a]) / n), n)


def zone(m):
    c, s, k = [], [], 0; Z = np.arange(900).reshape(30, 30); lab = np.zeros((30, 30), int); free = np.ones((30, 30), bool); z0 = np.zeros((30, 30), bool); z0[13, 14:16] = 1; z0[14:16, 13:17] = 1; z0[16, 14:16] = 1; free[z0] = 0
    def take(M, q): lab[M & free] = q; free[M] = 0
    for q, (rows, cols, flip) in {12: (slice(15, 30), slice(15, 30), 0), 11: (slice(15, 30), slice(0, 15), 1), 10: (slice(0, 15), slice(0, 15), 0), 9: (slice(0, 15), slice(15, 30), 1)}.items():
        D = abs(np.subtract.outer(np.arange(15), np.arange(15))) <= 2; M = np.zeros((30, 30), bool); M[rows, cols] = D[:, ::-1] if flip else D; take(M, q)
    for q, (rows, cols) in {5: (slice(0, 15), slice(13, 17)), 7: (slice(15, 30), slice(13, 17)), 6: (slice(13, 17), slice(0, 15)), 8: (slice(13, 17), slice(15, 30))}.items(): M = np.zeros((30, 30), bool); M[rows, cols] = 1; take(M, q)
    for q, (rows, cols) in {2: (slice(0, 13), slice(0, 13)), 1: (slice(0, 13), slice(17, 30)), 3: (slice(17, 30), slice(0, 13)), 4: (slice(17, 30), slice(17, 30))}.items(): M = np.zeros((30, 30), bool); M[rows, cols] = 1; take(M, q)
    return lab
ZONE = zone(0); SIGN = np.array([0, 1, 1, 1, 1, 1, 1, -1, -1, 0, 1, 0, -1])


def sarkar(a, b, r, length=120.):
    s0, s1 = r[1:], r[:-1]; k = np.where((s0 < .5) | (s1 < .5), 2., np.where((s0 > 1) | (s1 > 1), .5, 1.)); d = k * (s0 - s1); w = []; e = b[1:]; at = (e // length).astype(int)
    for q in np.unique(at):
        i = np.flatnonzero(at == q); x = d[i]
        if len(x) < 3: continue
        u, v = x[1:], x[:-1]; origin = ((abs(u) <= .02) & (abs(v) <= .02)).sum(); ok = (abs(u) < 1.5) & (abs(v) < 1.5); f = lambda y: np.clip(np.floor((y[ok] + .6) / .04 + 1e-9).astype(int), 0, 29); Z = np.zeros((30, 30), int); np.add.at(Z, (f(u), f(v)), 1); points = np.bincount(ZONE.ravel(), Z.ravel(), 13); bins = np.bincount(ZONE.ravel(), (Z > 0).ravel(), 13); w.append((q * length, (q + 1) * length, bins[1:].sum() - origin - 2 * (SIGN * (points - bins))[1:].sum()))
    return np.array(w)


@njit(cache=True)
def cosen(r, n, least=5, r0=.03, step=.001):
    m = len(r) // n; out = np.zeros(m)
    for q in range(m):
        x = r[q * n:(q + 1) * n]; t = n - 1; tol = r0
        while True:
            A = B = 0
            for i in range(t):
                for j in range(i + 1, t):
                    if abs(x[i] - x[j]) <= tol:
                        B += 1
                        if abs(x[i + 1] - x[j + 1]) <= tol: A += 1
            if A >= least: break
            tol += step
        out[q] = -np.log(A / B) + np.log(2 * tol) - np.log(x.mean())
    return out


@njit(cache=True)
def cells(r, n, g=.025):
    m = len(r) // n; out = np.zeros(m)
    for q in range(m):
        u = np.empty(n, np.int64)
        for i in range(n): j = q * n + i; d = r[j] - r[j - 1] if j else 0.; u[i] = int(np.floor(r[j] / g)) * 100000 + int(np.floor(d / g)) + 50000
        out[q] = len(np.unique(u))
    return out


@njit(cache=True)
def entropy(w, N=127):
    n = len(w); c = np.zeros(4096, np.int64); out = np.zeros(n); f = np.array([0.] + [-(i / N) * np.log2(i / N) / np.log2(N) for i in range(1, N + 1)]); s = 0.; k = 0
    for i in range(n):
        q = w[i]; s -= f[c[q]]; k += c[q] == 0; c[q] += 1; s += f[c[q]]
        if i >= N: q = w[i - N]; s -= f[c[q]]; c[q] -= 1; k -= c[q] == 0; s += f[c[q]]
        out[i] = k / N * s
    return out


def zhou(r):
    from scipy.ndimage import median_filter, uniform_filter1d as box; n = len(r); x = np.pad(r, 200, mode="edge"); L = np.convolve(median_filter(x, 17, mode="nearest"), np.ones(16) / 16)[:len(x)]; H = np.convolve(np.convolve(L, np.ones(32) / 32), np.ones(64) / 64)[:len(x)]; i = np.arange(n) + 200; l, h = L[np.minimum(i + 7, len(x) - 1)], H[np.minimum(i + 54, len(x) - 1)]; d = r - l; e = np.array([-1 / 4, -3 / 16, -1 / 8, -1 / 16, 1 / 16, 1 / 8, 3 / 16, 1 / 4, 5 / 16]); s = (d[:, None] >= e * h[:, None]).sum(1); w = s.copy(); w[1:] += s[:-1] * 16; w[2:] += s[:-2] * 256; v = entropy(np.pad(w, (0, 64), mode="edge")); return v[64:]


def windows(a, b, s, n): i = np.arange(len(s)) * n; return np.stack([a[i], b[i + n - 1], s], 1)


T_ = {}
def scores(db, k, lian=(128,), lake=(12,)):
    if not T_: T_["T"] = np.load(RULE + "tateno.npz")["T"]
    a, b, r = intervals(db, k); o = {"TatenoGlass": np.stack([a, b, tateno(r, T_["T"])], 1), "Sarkar": sarkar(a, b, r), "Zhou": np.stack([a, b, zhou(r)], 1)}
    for n in lake: o["LakeMoorman" + ("" if n == 12 else " %d" % n)] = windows(a, b, cosen(r, n), n)
    for n in lian: o["Lian" + ("" if n == 128 else " %d" % n)] = windows(a, b, cells(r, n), n)
    return o
