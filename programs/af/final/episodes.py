import sys; sys.path.insert(0, "STUDY/af/final"); from base import *
Z = np.load(AF + "final/final.npz"); w = Z["who"][:, 0]
for db in FINAL:
    n = m = lost = 0; gaps = []; h = 0
    for k, s in records(db):
        E, H = truth(db, k); y = grid(E, int(H / CELL)); n += len(E); m += int((np.diff(np.r_[0, y]) == 1).sum()); gaps += [b[0] - a[1] for a, b in zip(E, E[1:])]; h += H
    gaps = np.array(gaps); print(db, "episodes in the annotation", n, "| on cells of 10 s", m, "| gaps below 10 s", (gaps < 10).sum(), "below 60 s", (gaps < 60).sum(), "| events in the count of the rule, by pair", np.unique(Z["A"][:, w == db, 3].sum(1)), "| hours", round(h / 3600))
