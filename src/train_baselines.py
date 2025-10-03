#!/usr/bin/env python3
import argparse
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import joblib

MODELS = {
    "logreg": LogisticRegression(max_iter=200, class_weight="balanced"),
    "linearsvc": LinearSVC(),
    "mnb": MultinomialNB()
}

def build_pipeline(model_name: str):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choices: {list(MODELS.keys())}")
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=2, ngram_range=(1,2))),
        ("clf", MODELS[model_name])
    ])

def plot_confusion(cm: np.ndarray, classes, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label', xlabel='Predicted label', title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/cleaned", help="Folder with train.csv and test.csv")
    ap.add_argument("--model", default="logreg", choices=list(MODELS.keys()))
    ap.add_argument("--out-metrics", default="data/metrics")
    ap.add_argument("--out-figs", default="data/figures")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("train.csv/test.csv not found. Run preprocess.py first.")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    X_train, y_train = train["post_text"].astype(str), train["label"].astype(int)
    X_test, y_test = test["post_text"].astype(str), test["label"].astype(int)

    pipe = build_pipeline(args.model)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    out_metrics = Path(args.out_metrics); out_metrics.mkdir(parents=True, exist_ok=True)
    metrics_json = {
        "model": args.model,
        "accuracy": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "classes": sorted(list(set(y_test))),
        "classification_report": report,
    }
    json_path = out_metrics / f"metrics_{args.model}.json"
    json_path.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    per_class = pd.DataFrame(report).transpose()
    per_class.to_csv(out_metrics / f"metrics_{args.model}_per_class.csv", index=True)

    cm = confusion_matrix(y_test, y_pred)
    out_figs = Path(args.out_figs); out_figs.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, classes=[str(c) for c in sorted(set(y_test))], 
                   out_path=out_figs / f"cm_{args.model}.png", 
                   title=f"Confusion Matrix – {args.model}")

    joblib.dump(pipe, out_metrics / f"model_{args.model}.joblib")

    print("✅ Treino/avaliação concluídos")
    print(f"Acc: {acc:.4f} | P_macro: {precision:.4f} | R_macro: {recall:.4f} | F1_macro: {f1:.4f}")
    print(f"→ Métricas: {json_path}")
    print(f"→ Tabelas:  {out_metrics / f'metrics_{args.model}_per_class.csv'}")
    print(f"→ Figura:   {out_figs / f'cm_{args.model}.png'}")

if __name__ == "__main__":
    main()
