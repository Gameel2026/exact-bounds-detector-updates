import os, sys, glob, csv; ROOT = "STUDY/"; AF = ROOT + "af/"; sys.path[:0] = [AF + "code"]
import numpy as np; from labels import ann, rhythm, merge, hea, BEAT
CELL, PER, LEAST, CLIP, MAR = 10., 6, 30., 10, np.array([.05, 1 / 24, .25]); LOOKS = (40, 80, 120, 150); SLOPES = (0., .1, .5); SPEED = 45 / 24; COUNTRY = dict(iridia="Belgium", ltafdb="USA", **{"shdb-af": "Japan"}); FINAL = ("iridia", "shdb-af", "ltafdb")
CFG = {"afdb": dict(fmt="wfdb", lead=0, beat_ext="qrs"), "ltafdb": dict(fmt="wfdb", lead=0, beat_ext="qrs", resample_to=130), "shdb-af": dict(fmt="wfdb", lead=0, beat_ext="qrs"), "iridia": dict(fmt="iridia", fs=200, lead=0)}
OUT = lambda db, tag, rec="": AF + "final/out/%s/%s/%s" % (db, tag, rec + ".npz" if rec else "")


def records(db):
    if db == "iridia": return [(r["record_id"], r["patient_id"]) for r in csv.DictReader(open(AF + "labels/iridia_metadata.csv"))]
    sub = {} if db != "shdb-af" else {r["Data_ID"].strip().zfill(3): r["Subject_ID"].strip() for r in csv.DictReader(open(AF + "labels/shdb-af/AdditionalData.csv", encoding="utf8", errors="replace"))}; return [(k, sub.get(k, k)) for k in sorted(os.path.basename(p)[:-4] for p in glob.glob(AF + "labels/%s/*.atr" % db)) if os.path.exists(AF + "raw/%s/%s.dat" % (db, k))]


def folder(db, k): return AF + "raw/iridia/" + k if db == "iridia" else AF + "raw/" + db


def truth(db, k, hours=None, flutter=True, least=LEAST):
    if db == "iridia":
        L = np.load(OUT(db, "stream", k))["lens"] / 200.; off = np.r_[0, np.cumsum(L)]; E = [(off[int(r["start_file_index"])] + int(r["start_qrs_index"]) / 200., off[int(r["end_file_index"])] + int(r["end_qrs_index"]) / 200.) for r in csv.DictReader(open(AF + "labels/iridia/%s_ecg_labels.csv" % k))]; h = off[-1]
    else: p = AF + "labels/%s/%s" % (db, k); q, h = rhythm(p + ".atr", p + ".hea"); E = [(a, b) for a, b, x in q if x == "AFIB" or flutter and x == "AFL"]
    return [e for e in merge(E) if e[1] - e[0] >= least], h


def grid(E, n):
    x = np.zeros(n, np.int8)
    for a, b in E: x[int(round(a / CELL)):int(round(b / CELL))] = 1
    return x


def beats(db, k):
    if db != "iridia": T, C, X = ann(AF + "labels/%s/%s.qrs" % (db, k)); return [T[np.isin(C, list(BEAT))] / hea(AF + "labels/%s/%s.hea" % (db, k))[0]]
    import h5py; o, t = [], 0.; L = np.load(OUT(db, "stream", k))["lens"] / 200.
    for j, f in enumerate(sorted(glob.glob(AF + "labels/iridia/%s_rr_[0-9]*.h5" % k))):
        with h5py.File(f, "r") as h: q = np.asarray(h[list(h.keys())[0]][:]).ravel() / 1000.
        o.append(t + np.cumsum(q)); t += L[j]
    return o
