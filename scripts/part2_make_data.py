"""Build and save the Part II datasets (inputs = payoff matrices, outputs = Lemke-Howson equilibria)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from nashlab.nn.data import make_dataset, make_known_ood, pack

D = os.path.join(ROOT, "data"); os.makedirs(D, exist_ok=True)
sets = {
    "train": make_dataset(20000, (2, 8), seed=100),
    "val": make_dataset(2000, (2, 8), seed=101),
    "test_id_mix": make_dataset(2000, (2, 8), seed=102),
    "test_id_zero_sum": make_dataset(500, (2, 8), seed=103, rho=-1.0, use_known=False),
    "test_id_coord": make_dataset(500, (2, 8), seed=104, rho=1.0, use_known=False),
    "test_known_seen": make_dataset(300, (2, 8), seed=105, weights=(0, 0, 0, 1)),
    "test_ood_9_12": make_dataset(600, (9, 12), seed=106, use_known=False),
    "test_ood_16": make_dataset(300, (16, 16), seed=107, use_known=False, square=True),
    "test_ood_20": make_dataset(300, (20, 20), seed=108, use_known=False, square=True),
}
kn = make_known_ood(); sets["test_known_ood"] = pack([(A, B, x, y) for _, A, B, x, y in kn], K=15)
for k, ds in sets.items():
    np.savez_compressed(os.path.join(D, f"{k}.npz"), **ds); print(k, ds["X"].shape, "sizes", ds["sizes"].min(), "-", ds["sizes"].max())
with open(os.path.join(D, "known_ood_names.txt"), "w") as fh:
    fh.write("\n".join(n for n, *_ in kn))
