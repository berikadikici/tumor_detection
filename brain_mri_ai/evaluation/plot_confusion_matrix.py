from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def plot_confusion_matrix(confusion_matrix, class_names, save_path=None):
    cm = np.array(confusion_matrix)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = (
            PROJECT_ROOT
            / "outputs"
            / "metrics"
            / f"confusion_matrix_2d_{timestamp}.png"
        )

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_path)
    plt.close()

    print(f"Confusion matrix saved to: {save_path}")