import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)

from src.data import get_loaders
from src.model import load_checkpoint


def evaluate(model, loader, classes, dev="cpu", prefix="eval"):
    model.eval()
    ys, ps, probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            p = F.softmax(model(x.to(dev)), 1).cpu()
            probs.append(p.numpy())
            ps += p.argmax(1).tolist()
            ys += y.tolist()
    probs = np.concatenate(probs)

    print("Accuracy:", accuracy_score(ys, ps))
    print(classification_report(ys, ps, target_names=classes, digits=4))
    try:
        if len(classes) == 2:
            auc = roc_auc_score(ys, probs[:, 1])
        else:
            auc = roc_auc_score(ys, probs, multi_class="ovr")
        print("ROC-AUC:", round(auc, 4))
    except ValueError as e:
        print("ROC-AUC skipped:", e)

    cm = confusion_matrix(ys, ps)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    plt.savefig(f"{prefix}_confusion_matrix.png", dpi=150)
    print(f"saved {prefix}_confusion_matrix.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_checkpoint(a.model, dev)
    _, _, te, _, _ = get_loaders(a.data)
    evaluate(model, te, classes, dev, prefix=a.model.rsplit("/", 1)[-1].replace(".pt", ""))
