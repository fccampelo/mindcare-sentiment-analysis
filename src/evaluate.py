import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import numpy as np

def plot_confusion(cm, classes, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel='True', xlabel='Pred', title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i,j]}", ha="center", va="center", color="white" if cm[i,j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ytrue", required=True)
    ap.add_argument("--ypred", required=True)
    ap.add_argument("--outdir", default="data/metrics")
    args = ap.parse_args()

    y_true = pd.read_csv(args.ytrue)["label"].astype(int)
    y_pred = pd.read_csv(args.ypred)["label"].astype(int)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "eval_report.json").write_text(json.dumps({
        "accuracy": acc, "precision_macro": precision, "recall_macro": recall, "f1_macro": f1,
        "classification_report": report
    }, indent=2), encoding="utf-8")

    per_class = pd.DataFrame(report).transpose()
    per_class.to_csv(outdir / "eval_report_per_class.csv", index=True)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, classes=[str(c) for c in sorted(set(y_true))], out_path=outdir / "eval_cm.png", title="Confusion Matrix – eval")
    print("✅ Avaliação concluída")
    print(f"Acc: {acc:.4f} | F1_macro: {f1:.4f} → {outdir/ 'eval_report.json'}")

if __name__ == "__main__":
    main()
