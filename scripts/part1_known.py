"""Part I validation on small, well-known games (equilibrium verified analytically or by Lemke-Howson)."""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from nashlab.games import known_games, normalize_payoffs, exploitability
from nashlab.ga import solve_nash_ga
from nashlab.solvers import refine_by_support
rows = []
for name, (A, B, xs, ys) in known_games().items():
    An, Bn = normalize_payoffs(A, B)
    for obj in ("exploit", "indiff"):
        for algo in ("classic", "duel"):
            r = solve_nash_ga(A, B, objective=obj, algo=algo, seed=0, eps=1e-4, max_time=3.0)
            xr, yr, _ = refine_by_support(An, Bn, r["x"], r["y"])
            rows.append(dict(game=name, size=f"{A.shape[0]}x{A.shape[1]}", method=f"{obj}/{algo}", expl=r["expl"], time=r["time"],
                             expl_refined=exploitability(An, Bn, xr, yr),
                             known_mixed_eq_found=(None if xs is None else bool(np.abs(r["x"] - xs).sum() + np.abs(r["y"] - ys).sum() < 0.05))))
df = pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, "results", "part1_known.csv"), index=False)
print(df.groupby("game").agg(max_expl=("expl", "max"), max_time=("time", "max"), n_found=("known_mixed_eq_found", "sum")).round(5))
