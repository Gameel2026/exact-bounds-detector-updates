import sys, time, pickle, yaml; sys.path.insert(0, "STUDY/af/final"); from base import *; os.chdir(AF + "sources/tenhz-paper-v1"); sys.path.insert(0, "."); from afpipe import data, experiment as E, model
if __name__ == "__main__":
    c = yaml.safe_load(open(AF + "pilot/v1.yaml")); c["databases"].update({k: CFG[k] for k in sys.argv[2:]}); c["workers"] = int(sys.argv[1]); c["paths"] = {k: AF + "final/" + k for k in ("store", "cache", "results")}; c["paths"]["raw"] = AF + "raw"; yaml.safe_dump(c, open(AF + "final/v1_%s.yaml" % "_".join(sys.argv[2:]), "w")); cfg = data.load_config(AF + "final/v1_%s.yaml" % "_".join(sys.argv[2:])); t = time.time()
    for db in sys.argv[2:]:
        D = E.features(cfg, [db])[db]; r = np.array(D["names"])[D["rid"]].astype(str)
        for s in range(1, 7):
            m = pickle.load(open(AF + "pilot/results/v1_on/seed%02d/model.pkl" % s, "rb"))
            for tag, S in [("v1.%d" % s, cfg["senior"])] + ([("v1 without tempering", {**cfg["senior"], "temper": None})] if s == 1 else []):
                p, q = model.predict_db(m, D, S); os.makedirs(OUT(db, tag), exist_ok=True); [np.savez(OUT(db, tag, k), w=np.c_[D["t0"][r == k], D["t1"][r == k], q[r == k]]) for k in np.unique(r)]
        print("v1", db, len(np.unique(r)), "recordings", round(time.time() - t), "s", flush=True)
