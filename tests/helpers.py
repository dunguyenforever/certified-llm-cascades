import numpy as np

from plancert import PlanSpace, Predicate, StageGrid, Universe

COARSE = lambda: StageGrid([.1, .2, .3, .4, .5, .6], [.5, .6, .7, .8, .9, 1.0])


def synth_a(N=20_000, seed=1, corr=False, stages=1):
    rng = np.random.default_rng(seed)
    y1 = rng.random(N) < 0.5
    y2 = (np.where(y1, rng.random(N) < 0.8, rng.random(N) < 0.2) if corr else rng.random(N) < 0.5)

    def sc(y, a, b):
        return np.where(y, rng.beta(a, b, N), rng.beta(b, a, N))
    if stages == 1:
        p1 = Predicate("f1", y1, sc(y1, 4, 2), [0.0], 1.0)
        p2 = Predicate("f2", y2, sc(y2, 3, 1.6), [0.0], 1.0)
    else:
        flip = lambda y: y ^ (rng.random(N) < 0.02)
        p1 = Predicate("f1", y1, np.c_[sc(y1, 4, 2), sc(y1, 8, 2)], [0.0, 0.2], 1.0, oracle2=flip(y1))
        p2 = Predicate("f2", y2, np.c_[sc(y2, 3, 1.6), sc(y2, 7, 2)], [0.0, 0.2], 1.0, oracle2=flip(y2))
    return Universe("synthA", [p1, p2])


def space_for(U, grid=COARSE):
    return PlanSpace(U, [[grid() for _ in range(p.n_stages)] for p in U.predicates])


# The twelve-unit example of sim/toy_example.py (Appendix A of earlier drafts): oracle outputs and proxy decisions (A accept, R reject, O oracle, - not reached)
TOY = [  # x, o1, o2, d1, d2
    (1, 1, 1, "A", "A"), (2, 1, 1, "O", "O"), (3, 1, 1, "O", "R"), (4, 1, 0, "A", "A"),
    (5, 1, 1, "R", "-"), (6, 1, 1, "A", "A"), (7, 0, 1, "R", "-"), (8, 0, 0, "O", "-"),
    (9, 0, 0, "A", "A"), (10, 0, 1, "R", "-"), (11, 1, 1, "O", "O"), (12, 0, 0, "R", "-"),
]
SCORE = {"A": 0.9, "O": 0.5, "R": 0.1, "-": 0.5}


def toy():
    o1 = np.array([r[1] for r in TOY]); o2 = np.array([r[2] for r in TOY])
    s1 = np.array([SCORE[r[3]] for r in TOY]); s2 = np.array([SCORE[r[4]] for r in TOY])
    U = Universe("toy", [Predicate("p1", o1, s1, [0.0], 1.0), Predicate("p2", o2, s2, [0.0], 1.0)])
    space = PlanSpace(U, [[StageGrid([0.3], [0.7])], [StageGrid([0.3], [0.7])]])
    plan = tuple(space.cfgs[j].index(((0.3, 0.7),)) for j in range(2))
    return U, space, plan
