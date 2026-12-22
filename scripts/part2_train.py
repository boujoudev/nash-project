"""Train one model (resumable).   python scripts/part2_train.py <mlp|exchange|axial> <expl|sup|mix> [epochs] [max_seconds]"""
import json, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from nashlab.nn.models import build
from nashlab.nn.train import train
from nashlab.nn.data import pad_to

torch.set_num_threads(1)
arch, loss = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
max_s = float(sys.argv[4]) if len(sys.argv) > 4 else None
load = lambda n: dict(np.load(os.path.join(ROOT, "data", f"{n}.npz")))
tr, va = load("train"), load("val")
K_MLP = 12
if arch == "mlp":
    tr, va = pad_to(tr, K_MLP), pad_to(va, K_MLP)
os.makedirs(os.path.join(ROOT, "results", "ckpt"), exist_ok=True); os.makedirs(os.path.join(ROOT, "results", "models"), exist_ok=True)
tag = f"{arch}_{loss}"
model = build(arch, K_mlp=K_MLP)
print(tag, sum(p.numel() for p in model.parameters()), "parameters", flush=True)
hist, done = train(model, tr, va, loss_name=loss, epochs=epochs, ckpt=os.path.join(ROOT, "results", "ckpt", tag + ".pt"), max_seconds=max_s,
                   log=lambda s: print(s, flush=True))
if done:
    torch.save(model.state_dict(), os.path.join(ROOT, "results", "models", tag + ".pt"))
    json.dump(dict(arch=arch, loss=loss, epochs=epochs, params=sum(p.numel() for p in model.parameters()), history=hist),
              open(os.path.join(ROOT, "results", "models", tag + ".json"), "w"), indent=1)
    print("FINISHED", tag)
