"""Evaluate all trained models on all test sets. Writes results/part2_eval.csv"""
import os, sys, json
import numpy as np, pandas as pd, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from nashlab.nn.models import build
from nashlab.nn.train import expl_of
from nashlab.nn.data import pad_to
torch.set_num_threads(1)
SETS = ["test_id_mix", "test_id_zero_sum", "test_id_coord", "test_known_seen", "test_ood_9_12", "test_ood_16", "test_ood_20", "test_known_ood"]
MODELS = [("mlp", "expl"), ("exchange", "expl"), ("axial", "expl"), ("axial", "sup"), ("axial", "mix")]
load = lambda n: dict(np.load(os.path.join(ROOT, "data", f"{n}.npz")))
rows = []
for s in SETS:
    ds = load(s); K = ds["X"].shape[-1]
    # baseline: uniform strategies
    px = ds["RM"] / ds["RM"].sum(1, keepdims=True); py = ds["CM"] / ds["CM"].sum(1, keepdims=True)
    from nashlab.nn.losses import exploitability
    T = {k: torch.from_numpy(ds[k]) for k in ("X", "RM", "CM")}
    e = exploitability(torch.from_numpy(px.astype(np.float32)), torch.from_numpy(py.astype(np.float32)), T["X"], T["RM"], T["CM"]).numpy()
    rows.append(dict(set=s, model="uniform baseline", mean=e.mean(), median=np.median(e), p_lt_01=(e < .01).mean(), p_lt_05=(e < .05).mean(), n=len(e)))
    for arch, loss in MODELS:
        if arch == "mlp":
            if K > 12:
                rows.append(dict(set=s, model=f"{arch}/{loss}", mean=np.nan, median=np.nan, p_lt_01=np.nan, p_lt_05=np.nan, n=len(ds["X"]))); continue
            d2 = pad_to(ds, 12)
        else:
            d2 = ds
        m = build(arch, K_mlp=12); m.load_state_dict(torch.load(os.path.join(ROOT, "results", "models", f"{arch}_{loss}.pt")))
        e, px, py = expl_of(m, d2, bs=100)
        rows.append(dict(set=s, model=f"{arch}/{loss}", mean=e.mean(), median=np.median(e), p_lt_01=(e < .01).mean(), p_lt_05=(e < .05).mean(), n=len(e)))
df = pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, "results", "part2_eval.csv"), index=False)
pd.set_option("display.width", 200); print(df.round(4).to_string())
