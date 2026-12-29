import sys, time; sys.path.insert(0, "STUDY/af/final"); from base import *; sys.path.insert(0, AF + "sources/tenhz-main")
from concurrent.futures import ProcessPoolExecutor
def one(q):
    db, k = q; f = OUT(db, "stream", k); g = AF + "final/ecg/%s/%s.npy" % (db, k)
    if os.path.exists(f) and os.path.exists(g): return 0.
    import warnings; warnings.filterwarnings("ignore"); from afpipe import data; from v2 import pipeline as D; from fractions import Fraction; from scipy.signal import resample_poly
    L = []
    if db == "iridia":
        import h5py
        for p in sorted(glob.glob(folder(db, k) + "/*_ecg_[0-9]*.h5")):
            with h5py.File(p, "r") as h: L.append(max(h[list(h.keys())[0]].shape))
    r = data.convert(CFG[db], k, folder(db, k)); x = r["sig"]; fs = float(r["fs"]); b, si, sv = D.stream(x, fs); fr = Fraction(200, int(round(fs))).limit_denominator(1000); y = x if fs == 200 else resample_poly(np.asarray(x, np.float64), fr.numerator, fr.denominator); np.save(g, np.clip(np.rint(np.asarray(y, np.float64) * 1000), -32767, 32767).astype(np.int16)); np.savez(f, beats=b, si=si, sv=sv, fs=fs, n=len(x), lens=np.array(L)); return len(x) / fs / 3600
if __name__ == "__main__":
    for db in sys.argv[2:]:
        os.makedirs(OUT(db, "stream"), exist_ok=True); os.makedirs(AF + "final/ecg/" + db, exist_ok=True); t = time.time()
        with ProcessPoolExecutor(int(sys.argv[1])) as p: h = list(p.map(one, [(db, k) for k, s in records(db)]))
        print(db, len(h), "recordings", round(sum(h)), "h", round(time.time() - t), "s", flush=True)
