import os, sys, time; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; sys.path.insert(0, "STUDY/af/final"); import tensorflow as tf; tf.config.threading.set_intra_op_parallelism_threads(3); tf.config.threading.set_inter_op_parallelism_threads(1); from base import *
KIND, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = AF + "sources/AFtoolkit/detection/"; net = tf.saved_model.load(D + ("exported_model" if KIND == "ArNet2" else "ArNetECG_exported_model")).signatures["predict_fixed"]; t = time.time()
for db in sys.argv[4:]:
    os.makedirs(OUT(db, KIND), exist_ok=True); h = 0
    for k, s in records(db)[part::parts]:
        if os.path.exists(OUT(db, KIND, k)): continue
        W = []
        if KIND == "ArNet2":
            for T in beats(db, k):
                q = np.diff(T); n = len(q) // 60
                if n: o = net(x=tf.constant(q[:n * 60].reshape(n, 60).astype("f")), prec_windows=tf.range(n), glob_lab=tf.ones([n]), ids=tf.constant([k] * n)); W.append(np.c_[T[0:n * 60:60], T[60:n * 60 + 1:60], o["probs"].numpy().reshape(n, -1)[:, -1], o["pred"].numpy().reshape(n, -1)[:, -1]])
        else:
            x = np.load(AF + "final/ecg/%s/%s.npy" % (db, k)).astype("f") / 1000; n = len(x) // 6000; X = x[:n * 6000].reshape(n, 6000); step, side = 1440, 20
            for a in range(0, n, step):
                b, u, v = min(n, a + step), max(0, a - side), min(n, a + step + side); m = v - u; o = net(x=tf.constant(X[u:v]), prec_windows=tf.range(u, v), succ_windows=tf.range(n - 1 - u, n - 1 - v, -1), glob_lab=tf.ones([m]), ids=tf.constant([k] * m)); W.append(np.c_[np.arange(a, b) * 30., np.arange(a + 1, b + 1) * 30., o["probs"].numpy().reshape(m, -1)[a - u:b - u, -1], o["pred"].numpy().reshape(m, -1)[a - u:b - u, -1]])
        np.savez(OUT(db, KIND, k), w=np.concatenate(W) if W else np.zeros((0, 4)))
    print(KIND, db, part, round(time.time() - t), "s", flush=True)
