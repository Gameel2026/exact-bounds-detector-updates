import sys, time; sys.path.insert(0, "STUDY/af/final"); from base import *; SRC, TAG = sys.argv[1:3]; sys.path.insert(0, AF + "sources/" + SRC); from v2 import core
t = time.time()
for db in sys.argv[3:]:
    os.makedirs(OUT(db, TAG), exist_ok=True)
    for k, s in records(db):
        z = np.load(OUT(db, "stream", k)); o = core.predict_record(z["beats"], z["si"], z["sv"], float(z["fs"])); np.savez(OUT(db, TAG, k), w=np.c_[o["t0"], o["t1"], np.asarray(o["pred"], float)])
    print(TAG, db, round(time.time() - t), "s", flush=True)
