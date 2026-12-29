import sys, os, json, time; sys.dont_write_bytecode = True; __file__ = os.path.abspath(__file__); sys.modules["__main__"].__file__ = __file__; SE = "STUDY/second_event"; os.chdir(SE); sys.path[:0] = [SE]; TAG = sys.argv[1]; sys.argv = ["x", TAG]
from final import *; import final as F; np.seterr(all="ignore")
C10 = 10
def init2(): F.init()
def one(q):
    D, P = F.D, F.P; Y = majority(D.E, q, 2); A = D.against(Y); out = []
    for a, b, _ in P:
        X = parts(A, a, b).astype(float); Z = np.zeros((2, 5, 4)); sh = np.zeros(2); rd = 0
        yy = []; yn = []
        for d, y in zip(D.D, Y):
            o, w = d[a] > 0, d[b] > 0; u = clip(o != w); rd += u.sum(); c = o & w; yy.append(np.where(u, y > 0, c).astype(np.int8)); yn.append(((y > 0) & u).astype(np.int8)); e = np.diff(np.r_[0, c.astype(int), 0]); s, t = np.flatnonzero(e == 1), np.flatnonzero(e == -1); k = np.r_[0, np.cumsum(y > 0)]; sh += ((k[t] > k[s]).sum(), len(s))
        Z[0] = parts(D.against(yy, [a, b]), a, b); Z[1] = parts(D.against(yn, [a, b]), a, b); out.append((X, Z[0], Z[1], sh, rd))
    return [np.array(v) for v in zip(*out)]
if __name__ == "__main__":
    t = time.time(); F.init(); n = sum(len(y) for y in F.D.E[0][:1]) and sum(e.shape[1] for e in F.D.E); T = TRIPLES
    with Pool(int(os.environ.get('WORKERS', 3)), init2) as p: R = p.map(one, T, chunksize=4)
    Z = np.load(f"{SE}/final_{TAG}_parts.npz"); M = lambda x: measure(x, F.D.h); std = measure(Z["X"].astype(float), Z["h"])[232:452]; full = np.stack([M(r[0]) for r in R]); assert np.allclose(full, measure(Z["X"].astype(float), Z["h"])[12:232], atol=1e-4); tr = np.stack([r[1] for r in R]); no = np.stack([r[2] for r in R]); sh = np.stack([r[3] for r in R]); rd = np.stack([r[4] for r in R]); q = sh[..., 0] / np.maximum(sh[..., 1], 1); inf = no + q[..., None, None] * (tr - no); bad = std >= 1 - 1e-9; good = std < .8 - 1e-9; r = {}
    for nm, m in (("full", full), ("inferred", M(inf)), ("trusted", M(tr))): a = m < .8 - 1e-9; r[nm] = dict(wrong=100 * a[bad].mean(), accepted=100 * a[bad].sum() / a.sum(), right=100 * a[good].mean(), right1=100 * a[~bad].mean(), equal=100 * (a == (full < .8 - 1e-9)).mean())
    np.savez(f"STUDY/paper/work/sleep_{TAG}.npz", tr=tr.astype(np.float32), no=no.astype(np.float32), q=q, rd=rd, n=n, h=F.D.h); json.dump(r, open(f"STUDY/paper/work/sleep_{TAG}_main.json", "w"), indent=1); print(TAG, json.dumps(r), round(time.time() - t), "s")
