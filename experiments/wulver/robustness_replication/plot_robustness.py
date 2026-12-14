from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("experiments/wulver/robustness_replication/results/robustness")
figures = root / "figures"
figures.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(root / "all_robustness_results.csv")

models = {
    "resnet50": "ResNet50",
    "vit": "ViT-B/16",
}

def plot_metric(condition, metric, filename, xlabel):
    plt.figure(figsize=(8, 5))

    for model, label in models.items():
        subset = df[
            (df["model"] == model) &
            (
                (df["condition"] == condition) |
                (df["condition"] == "clean")
            )
        ].sort_values("level")

        plt.plot(
            subset["level"],
            subset[metric] * 100,
            marker="o",
            label=label
        )

    plt.xlabel(xlabel)
    plt.ylabel(metric.replace("_", " ").title() + " (%)")
    plt.title(f"ETID-v2: {condition.title()} Robustness")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures / filename, dpi=300)
    plt.close()

plot_metric(
    "noise",
    "accuracy",
    "robustness_noise_accuracy.png",
    "Gaussian Noise Level"
)

plot_metric(
    "noise",
    "macro_f1",
    "robustness_noise_macro_f1.png",
    "Gaussian Noise Level"
)

plot_metric(
    "rotation",
    "accuracy",
    "robustness_rotation_accuracy.png",
    "Rotation Angle (degrees)"
)

plot_metric(
    "rotation",
    "macro_f1",
    "robustness_rotation_macro_f1.png",
    "Rotation Angle (degrees)"
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, condition, xlabel in [
    (axes[0], "noise", "Gaussian Noise Level"),
    (axes[1], "rotation", "Rotation Angle (degrees)")
]:
    for model, label in models.items():
        subset = df[
            (df["model"] == model) &
            (df["condition"] == condition)
        ].sort_values("level")

        ax.plot(
            subset["level"],
            subset["accuracy_drop_pp"],
            marker="o",
            label=label
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy Degradation (percentage points)")
    ax.set_title(condition.title())
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig(
    figures / "robustness_degradation_comparison.png",
    dpi=300
)
plt.close()

print("Robustness figures created successfully")
for path in sorted(figures.glob("*.png")):
    print(path)
