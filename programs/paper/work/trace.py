import sys, os, ctypes; sys.dont_write_bytecode = True; sys.path[:0] = ["STUDY/af/final", "STUDY/af/test", "STUDY/patients/time"]
import hours as HO, engine13 as EN; from hours import *
EN.L = ctypes.CDLL(os.path.abspath("trace.dll")); G_ = {}
def data(): 
    if not G_: G_["x"] = HO.group("final_reserve", "v2.1", "v2.2", np.arange(329))
    return G_["x"]
def order():
    N, r, o, y, h, rec = data(); a = np.full(N.size, 10**6, np.int32); b = np.zeros(4000); EN.L.trace(EN.ptr(a), EN.ptr(b)); w = N.run(r, o, y, np.zeros(N.size, np.int8), readers=1, opening=10 / S, first=30 / S, growth=.1, plan=1., switch=(h * SPEED * 60 + rec * 10) / S); EN.L.trace(None, None); return a, b.reshape(-1, 2)[:w["batches"] + 1], w, h, rec
def bounds(q):
    k, a = q; N, r, o, y, h, rec = data(); opt = np.zeros(24); opt[[4, 5, 8, 13, 23]] = 1, 1, 3, 1, 1; out = np.zeros(30); p = (a <= k).astype(np.int8); C = np.zeros(1); L = EN.L; L.known(EN.ptr(N.known)); L.each(None); L.prior(EN.ptr(p)); L.extra(EN.ptr(np.zeros(3))); L.cohort(0, EN.ptr(C), ctypes.c_double(0), EN.ptr(N.own)); z = np.zeros(N.size, np.int8)
    L.run(len(N.n), EN.ptr(N.n), EN.ptr(r), EN.ptr(o), EN.ptr(y), EN.ptr(z), EN.ptr(np.zeros(N.size, np.float32)), EN.ptr(N.wt), EN.ptr(N.wf), ctypes.c_double(N.m), ctypes.c_double(.8), ctypes.c_double(EN.RHO_), N.pre, N.post, N.clip, EN.ptr(opt), EN.ptr(out), EN.ptr(z)); return k, out[24:30], out[4:7]
if __name__ == "__main__":
    t = time.time(); a, b, w, h, rec = order(); print(w, round(time.time() - t), flush=True); H = (b[:, 0] * S + b[:, 1] * 10) / 3600; full = (h * SPEED * 60 + rec * 10) / 3600; pick = sorted({int(np.searchsorted(H, x)) for x in np.linspace(0, H[-1], 40)} | {0, len(H) - 1}); pick = [min(k, len(H) - 1) for k in pick]
    with Pool(6) as p: R = p.map(bounds, [(k, a) for k in sorted(set(pick))], chunksize=1)
    np.savez("trace.npz", hours=H[[k for k, _, _ in R]], T=[x[[0, 2]] for _, x, _ in R], F=[x[[1, 3]] for _, x, _ in R], L=[x[4:6] for _, x, _ in R], M=R[0][2], full=full, k=[k for k, _, _ in R])
    for k, x, m in R: print("%3d h %6.1f | T %6.2f %6.2f | F %6.2f %6.2f | L %6.2f %6.2f" % (k, H[k], x[2], x[0], x[3], x[1], x[5], x[4]))
    print("M", R[0][2], "full", full, round(time.time() - t), "s")
