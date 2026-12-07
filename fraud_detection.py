"""Unsupervised credit-card anomaly detection with PyOD's AutoEncoder."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from pyod.models.auto_encoder import AutoEncoder
import torch

SEED = 42

def load_data(csv_path):
    """Use the supplied CSV, or retrieve the assignment's Kaggle dataset."""
    if not csv_path.exists():
        import kagglehub
        folder = Path(kagglehub.dataset_download("whenamancodes/fraud-detection"))
        candidates = list(folder.rglob("creditcard.csv"))
        if not candidates:
            candidates = list(folder.rglob("*.csv"))
        if not candidates:
            raise FileNotFoundError("No CSV found in the Kaggle download.")
        csv_path = candidates[0]
    frame = pd.read_csv(csv_path).dropna()
    if "Class" not in frame.columns:
        raise ValueError("Expected a Class column: 0 = legitimate, 1 = fraud.")
    return frame

def run(args):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(Path(args.csv))
    # Keep the binary labels separate; they are used only for evaluation.
    features = data.drop(columns="Class").select_dtypes(include="number")
    labels = data["Class"].astype(int)
    x_train, x_test, _, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=SEED, stratify=labels)
    # Sample the unlabeled training partition for a quicker CPU experiment.
    x_train = x_train.sample(n=min(args.train_rows, len(x_train)), random_state=SEED)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    test_scaled = scaler.transform(x_test)
    # Set an assumed anomaly rate before evaluating the held-out set.
    model = AutoEncoder(contamination=0.002, epoch_num=args.epochs,
                        batch_size=256, hidden_neuron_list=[64, 32, 16],
                        lr=0.001, preprocessing=False, random_state=SEED,
                        device="cpu", verbose=1)
    model.fit(train_scaled)
    scores = model.decision_function(test_scaled)
    # Apply the fitted PyOD threshold directly to avoid recomputing scores.
    predictions = (scores > model.threshold_).astype(int)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    metrics = {
        "dataset_rows": len(data), "training_rows": len(x_train),
        "test_rows": len(x_test), "test_fraud": int(y_test.sum()),
        "epochs": args.epochs, "threshold": float(model.threshold_),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
        "confusion_matrix": cm.tolist()
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== FRAUD DETECTION RESULTS ===")
    print(json.dumps(metrics, indent=2))
    # Plot reconstruction scores and a confusion matrix for output evidence.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Fraud"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Held-out test results")
    for label, name, color in [(0, "Legitimate", "#3675a8"), (1, "Fraud", "#ca563d")]:
        values = scores[y_test.to_numpy() == label]
        axes[1].hist(np.log1p(values), bins=45, alpha=0.60, color=color,
                     label=name, density=True)
    axes[1].axvline(np.log1p(model.threshold_), color="black",
                    linestyle="--", label="Decision threshold")
    axes[1].set(xlabel="log(1 + reconstruction error)", ylabel="Density",
                title="Reconstruction-error distribution")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"PyOD AutoEncoder | ROC-AUC: {metrics['roc_auc']:.3f} | "
                 f"Recall: {metrics['recall']:.3f}")
    fig.tight_layout()
    fig.savefig(output / "experiment_output.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved experiment output in {output.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="creditcard.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-rows", type=int, default=30000)
    parser.add_argument("--output", default="outputs")
    run(parser.parse_args())
