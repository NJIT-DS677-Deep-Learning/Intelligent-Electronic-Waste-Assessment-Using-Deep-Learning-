import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = "experiments/wulver/robustness_replication/results"

resnet = pd.read_csv(
    f"{ROOT}/resnet50_full/test_predictions.csv"
)

vit = pd.read_csv(
    f"{ROOT}/vit_full/fraction_100/test_predictions.csv"
)

assert len(resnet) == len(vit) == 2109
assert resnet.sample_index.equals(vit.sample_index)
assert resnet.true_label_id.equals(vit.true_label_id)

y = resnet.true_label_id.to_numpy()
r = resnet.predicted_label_id.to_numpy()
v = vit.predicted_label_id.to_numpy()

rng = np.random.default_rng(42)
n = len(y)
B = 5000

accuracy_diffs = np.empty(B)
f1_diffs = np.empty(B)

for i in range(B):
    idx = rng.integers(0, n, n)

    accuracy_diffs[i] = (
        accuracy_score(y[idx], v[idx])
        - accuracy_score(y[idx], r[idx])
    )

    f1_diffs[i] = (
        f1_score(y[idx], v[idx], average="macro",
                 labels=list(range(23)), zero_division=0)
        - f1_score(y[idx], r[idx], average="macro",
                   labels=list(range(23)), zero_division=0)
    )

results = {
    "comparison": "ViT minus ResNet50",
    "bootstrap_samples": B,
    "seed": 42,
    "accuracy_difference": float(
        accuracy_score(y, v) - accuracy_score(y, r)
    ),
    "accuracy_ci_95": np.quantile(
        accuracy_diffs, [0.025, 0.975]
    ).tolist(),
    "macro_f1_difference": float(
        f1_score(y, v, average="macro",
                 labels=list(range(23)), zero_division=0)
        - f1_score(y, r, average="macro",
                   labels=list(range(23)), zero_division=0)
    ),
    "macro_f1_ci_95": np.quantile(
        f1_diffs, [0.025, 0.975]
    ).tolist()
}

with open(
    f"{ROOT}/paired_bootstrap_results.json",
    "w"
) as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
