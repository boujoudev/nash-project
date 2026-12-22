import json, time
import numpy as np
import torch
from .losses import get_loss, exploitability
from .data import pad_to


def to_t(ds):
    return {"X": torch.from_numpy(ds["X"]), "RM": torch.from_numpy(ds["RM"]), "CM": torch.from_numpy(ds["CM"]),
            "XL": torch.from_numpy(ds["XL"]), "YL": torch.from_numpy(ds["YL"])}


@torch.no_grad()
def predict(model, ds, bs=500):
    model.eval(); T = to_t(ds); px, py = [], []
    for i in range(0, len(T["X"]), bs):
        a, b = model(T["X"][i:i + bs], T["RM"][i:i + bs], T["CM"][i:i + bs]); px.append(a); py.append(b)
    return torch.cat(px).numpy(), torch.cat(py).numpy()


@torch.no_grad()
def expl_of(model, ds, bs=500):
    px, py = predict(model, ds, bs); T = to_t(ds)
    return exploitability(torch.from_numpy(px), torch.from_numpy(py), T["X"], T["RM"], T["CM"]).numpy(), px, py


def train(model, train_ds, val_ds, loss_name="expl", epochs=20, bs=128, lr=2e-3, seed=0, log=print, max_seconds=None, ckpt=None):
    """Resumable: with ckpt=path the state is saved after every epoch and reloaded on the next call. Returns (history, finished)."""
    import os
    torch.manual_seed(seed); np.random.seed(seed)
    T = to_t(train_ds); N = len(T["X"]); loss_fn = get_loss(loss_name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((N + bs - 1) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist, t0, start = [], time.time(), 0
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, weights_only=False); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        hist, start = st["hist"], st["epoch"]; log(f"  resumed from epoch {start}")
    for ep in range(start, epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]; b = {k: v[idx] for k, v in T.items()}
            px, py = model(b["X"], b["RM"], b["CM"]); loss = loss_fn(px, py, b)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        v = float(expl_of(model, val_ds)[0].mean())
        hist.append(dict(epoch=ep + 1, train_loss=tot / N, val_expl=v, seconds=time.time() - t0))
        if ckpt: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), hist=hist, epoch=ep + 1), ckpt)
        log(f"  ep {ep + 1:2d}/{epochs}  train_loss {tot / N:.4f}  val_expl {v:.4f}  ({time.time() - t0:.0f}s)")
        if max_seconds and time.time() - t0 > max_seconds:
            log("  (time budget reached, stopping)"); return hist, ep + 1 >= epochs
    return hist, True
