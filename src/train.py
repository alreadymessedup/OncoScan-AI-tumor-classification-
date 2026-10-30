import argparse
import numpy as np
import torch
import torch.nn as nn

from src.data import get_loaders
from src.model import build_model


def main(root, out, epochs=15, bs=32, lr=1e-4):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, _, classes, tr_ds = get_loaders(root, bs)
    model = build_model(len(classes)).to(dev)

    # class weights for imbalanced data
    counts = np.bincount(tr_ds.targets, minlength=len(classes))
    w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = 0.0
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        sched.step()

        model.eval()
        correct = n = 0
        with torch.no_grad():
            for x, y in va:
                pred = model(x.to(dev)).argmax(1).cpu()
                correct += (pred == y).sum().item()
                n += len(y)
        acc = correct / n
        print(f"epoch {ep + 1}/{epochs}: val_acc={acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "classes": classes}, out)
            print(f"  saved {out}")
    print("best val acc:", best)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="e.g. data/brain")
    p.add_argument("--out", required=True, help="e.g. models/brain_model.pt")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    main(a.data, a.out, a.epochs, a.bs, a.lr)
