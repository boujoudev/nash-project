"""Part I benchmark: GA(objective x algorithm) vs Lemke-Howson on random games. Resumable (one CSV row per game x method).
    python scripts/part1_benchmark.py [config_index ...]          (no argument = all configurations)"""
import csv, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from nashlab.games import random_general, random_zero_sum, normalize_payoffs, exploitability
from nashlab.solvers import lemke_howson, refine_by_support
from nashlab.ga import solve_nash_ga, time_to_eps

OUT = os.path.join(ROOT, "results", "part1_benchmark.csv")
METHODS = [("exploit", "classic"), ("exploit", "duel"), ("indiff", "classic"), ("indiff", "duel")]
CONFIGS = [  # (class, m, n, n_games, time_limit)
    ("general", 2, 2, 10, 2), ("general", 3, 3, 10, 2), ("general", 5, 5, 10, 2), ("general", 10, 10, 8, 2),
    ("general", 20, 20, 6, 3), ("general", 30, 30, 6, 4), ("general", 50, 50, 6, 5),
    ("general", 5, 8, 8, 2), ("general", 10, 20, 6, 3),
    ("zero-sum", 10, 10, 6, 2), ("zero-sum", 20, 20, 6, 3), ("zero-sum", 30, 30, 6, 4),
]
EPS_LIST = (1e-2, 1e-3)


def gen(cls, m, n, s):
    return random_general(m, n, seed=s) if cls == "general" else random_zero_sum(m, n, seed=s)


def main():
    idx = [int(a) for a in sys.argv[1:]] or list(range(len(CONFIGS)))
    rows, done = [], set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            rows = list(csv.DictReader(fh))
        done = {(r["game_class"], r["m"], r["n"], r["game_seed"], r["method"]) for r in rows}
    t00 = time.time()
    for ci in idx:
        cls, m, n, ng, tl = CONFIGS[ci]
        for gs in range(ng):
            A, B = gen(cls, m, n, gs)
            An, Bn = normalize_payoffs(A, B)
            base = dict(game_class=cls, m=m, n=n, game_seed=gs)
            if (cls, str(m), str(n), str(gs), "LH") not in done:
                t = time.perf_counter(); x, y, piv = lemke_howson(A, B); dt = time.perf_counter() - t
                rows.append({**base, "method": "LH", "time": dt, "expl": exploitability(An, Bn, x, y), "t_1e-2": dt, "t_1e-3": dt,
                             "evals": piv, "expl_refined": exploitability(An, Bn, x, y), "time_refined": dt})
            for obj, algo in METHODS:
                name = f"{obj}/{algo}"
                if (cls, str(m), str(n), str(gs), name) in done:
                    continue
                r = solve_nash_ga(A, B, objective=obj, algo=algo, seed=gs, eps=EPS_LIST[-1], max_time=tl)
                t1 = time.perf_counter(); xr, yr, _ = refine_by_support(An, Bn, r["x"], r["y"]); t_ref = time.perf_counter() - t1
                rows.append({**base, "method": name, "time": r["time"], "expl": r["expl"],
                             **{f"t_{e:.0e}".replace("e-0", "e-"): time_to_eps(r["history"], e) for e in EPS_LIST},
                             "evals": r["evals"], "expl_refined": exploitability(An, Bn, xr, yr), "time_refined": r["time"] + t_ref})
            with open(OUT, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"config {ci} {cls} {m}x{n} done  ({time.time() - t00:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
