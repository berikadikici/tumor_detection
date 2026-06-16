from pathlib import Path
from datetime import datetime
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def save_metrics_2d(results, save_path=None):
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = (
            PROJECT_ROOT
            / "outputs"
            / "metrics"
            / f"metrics_2d_{timestamp}.json"
        )

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "accuracy": results["accuracy"],
        "precision": results["precision"],
        "recall": results["recall"],
        "f1": results["f1"],
        "class_names": results["class_names"],
        "confusion_matrix": results["confusion_matrix"],
    }

    with open(save_path, "w") as f:
        json.dump(metrics_payload, f, indent=4)

    print(f"Metrics saved to: {save_path}")