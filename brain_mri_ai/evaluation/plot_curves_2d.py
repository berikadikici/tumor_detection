from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def plot_curves_2d(y_true, y_prob, save_dir=None):
    if save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = PROJECT_ROOT / "outputs" / "metrics" / f"case_{timestamp}"

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")

    roc_path = save_dir / "roc_curve.png"
    plt.savefig(roc_path)
    plt.close()

    print(f"ROC curve saved to: {roc_path}")

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    pr_path = save_dir / "precision_recall_curve.png"
    plt.savefig(pr_path)
    plt.close()

    print(f"Precision-Recall curve saved to: {pr_path}")