"""Figures and summary tables of the report (reads results/*.csv and results/models/*.json)."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); F = os.path.join(ROOT, "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3})

# ---------------------------------------------------------------- Part I
d = pd.read_csv(os.path.join(R, "part1_benchmark.csv"))
d["ok3"] = (d["expl"] <= 1e-3).astype(float)
d["size"] = d["m"].astype(str) + "x" + d["n"].astype(str)
summ = d.groupby(["game_class", "size", "method"]).agg(success=("ok3", "mean"), time_med=("time", "median"), games=("ok3", "size")).reset_index()
summ.to_csv(os.path.join(R, "part1_summary.csv"), index=False)
colors = {"exploit/classic": "#9ecae1", "exploit/duel": "#3182bd", "indiff/classic": "#fdae6b", "indiff/duel": "#e6550d"}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, (cls, sizes) in zip(axes, [("general", ["2x2", "3x3", "5x5", "10x10", "20x20", "30x30", "50x50"]), ("zero-sum", ["10x10", "20x20", "30x30"])]):
    for meth, c in colors.items():
        v = [summ[(summ.game_class == cls) & (summ["size"] == s) & (summ.method == meth)].success.values[0] for s in sizes]
        ax.plot(sizes, v, "o-", color=c, label=meth)
    ax.set_title(f"Jeux aléatoires, {'somme générale' if cls == 'general' else 'somme nulle'}"); ax.set_ylabel("taux de succès (expl. ≤ 1e-3)"); ax.set_ylim(-.03, 1.05)
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(F, "part1_success.png"), dpi=170); plt.close()

# ---------------------------------------------------------------- Part II: training curves
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for tag, lab in [("mlp_expl", "MLP-pad"), ("exchange_expl", "Équivariant (pooling)"), ("axial_expl", "Transformer axial"), ("axial_sup", "Axial, perte supervisée"), ("axial_mix", "Axial, perte mixte")]:
    h = json.load(open(os.path.join(R, "models", tag + ".json")))["history"]
    ax.plot([x["epoch"] for x in h], [x["val_expl"] for x in h], label=lab)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("exploitabilité moyenne (validation)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(F, "part2_training.png"), dpi=170); plt.close()

# ---------------------------------------------------------------- Part II: generalisation to larger sizes
e = pd.read_csv(os.path.join(R, "part2_eval.csv"))
order = [("test_id_mix", "2–8\n(entraînement)"), ("test_ood_9_12", "9–12"), ("test_ood_16", "16"), ("test_ood_20", "20")]
fig, ax = plt.subplots(figsize=(5.2, 3.3))
for model, lab, st in [("uniform baseline", "stratégies uniformes", "k--"), ("mlp/expl", "MLP-pad (K=12)", "o-"), ("exchange/expl", "Équivariant", "o-"), ("axial/expl", "Axial (perte expl.)", "o-"), ("axial/sup", "Axial (supervisée)", "s-"), ("axial/mix", "Axial (mixte)", "s-")]:
    v = [e[(e.set == s) & (e.model == model)]["mean"].values[0] for s, _ in order]
    ax.plot(range(len(order)), v, st, label=lab, markersize=4)
ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _, l in order]); ax.set_xlabel("taille des jeux de test (actions par joueur)")
ax.set_ylabel("exploitabilité moyenne"); ax.legend(fontsize=6.5); plt.tight_layout(); plt.savefig(os.path.join(F, "part2_generalisation.png"), dpi=170); plt.close()
print(summ.round(3).to_string())
