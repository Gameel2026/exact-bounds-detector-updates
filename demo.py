import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/engine")
import numpy as np
from bounds import Night
CELL, SPEED = 10., 45 / 24


def patient(g, change):
    n = int(g.integers(4000, 9000)); y, old = np.zeros(n, np.int8), np.zeros(n, np.int8); t = 0
    while True:
        t += int(g.integers(60, 500)); k = int(g.integers(3, 90))
        if t + k >= n: break
        y[t:t + k] = 1
        if g.random() < .95: old[max(0, t - int(g.integers(0, 3))):t + k + int(g.integers(0, 3))] = 1
        t += k
    for t in g.integers(0, n - 20, 6): old[t:t + int(g.integers(3, 15))] = 1
    new = old.copy(); d = np.flatnonzero(np.diff(np.r_[0, old, 0])); [new.__setitem__(slice(a, b), 0) for a, b in zip(d[::2], d[1::2]) if g.random() < change]; return y, old, new


def main():
    for name, change in (("small change", .01), ("large change", .15)):
        g = np.random.default_rng(7); R = [patient(g, change) for _ in range(60)]; h = np.array([len(r[0]) for r in R]) * CELL / 3600; outside = np.array([(r[1] == 0).sum() for r in R]) * CELL / 3600; clip = 10 * CELL * SPEED / 60
        N = Night([dict(i=i, y=r[0]) for i, r in enumerate(R)], h, CELL, 6, 6, (.05, 1 / 24, .25), den=outside); N.cohort(extra=1.); q = N.run(N.flat([r[1] for r in R]), N.flat([r[2] for r in R]), N.flat([r[0] for r in R]), np.zeros(N.size, np.int8), second=True, readers=1, opening=10 / clip, first=30 / clip, growth=.1, switch=(h.sum() * SPEED * 60 + len(R) * 10) / clip)
        word = {1: "accepted", 2: "open", 3: "rejected"}; print("%s: %s after %.2f h, full rating %s after %.1f h, M %.2f" % (name, word[q["verdict"]], (q["seen"] * clip + 10 * q["opens"]) / 3600, word[q["full"]], (h.sum() * SPEED * 60 + 10 * len(R)) / 3600, q["M"]))


if __name__ == "__main__": main()
