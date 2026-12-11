#!/usr/bin/env python3
import argparse, json, os, platform, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import transformers
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from transformers import ViTForImageClassification


def parse_arguments():
    p = argparse.ArgumentParser(description="Run one ETID-v2 ViT-B/16 data-scale experiment")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--indices-dir", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--percentage", type=int, required=True, choices=[25, 50, 75, 100])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-name", default="google/vit-base-patch16-224")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_transforms():
    mean = std = [0.5, 0.5, 0.5]
    train = transforms.Compose([
        transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0), ratio=(0.9, 1.1), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    evaluation = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    return train, evaluation


def create_data(args, device):
    train_tf, eval_tf = create_transforms()
    train_base = datasets.ImageFolder(str(args.dataset_root), transform=train_tf)
    eval_base = datasets.ImageFolder(str(args.dataset_root), transform=eval_tf)
    paths = {
        "train": args.indices_dir / f"train_indices_{args.percentage}.npy",
        "validation": args.indices_dir / "validation_indices.npy",
        "test": args.indices_dir / "test_indices.npy"}
    for path in paths.values():
        if not path.exists(): raise FileNotFoundError(f"Missing index file: {path}")
    idx = {name: np.load(path) for name, path in paths.items()}
    subsets = {
        "train": Subset(train_base, idx["train"].tolist()),
        "validation": Subset(eval_base, idx["validation"].tolist()),
        "test": Subset(eval_base, idx["test"].tolist())}
    g = torch.Generator().manual_seed(args.seed)
    common = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=(device.type == "cuda"), drop_last=False)
    loaders = {
        "train": DataLoader(subsets["train"], shuffle=True, generator=g, **common),
        "validation": DataLoader(subsets["validation"], shuffle=False, **common),
        "test": DataLoader(subsets["test"], shuffle=False, **common)}
    return train_base, eval_base, idx, subsets, loaders


def calculate_class_weights(base_dataset, training_indices, num_classes, device):
    labels = np.asarray([label for _, label in base_dataset.samples], dtype=np.int64)
    counts = np.bincount(labels[training_indices], minlength=num_classes)
    if np.any(counts == 0): raise RuntimeError("A class is absent from the training subset")
    weights = len(training_indices) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device), counts, weights


def evaluate_model(model, loader, criterion, device):
    model.eval(); total_loss = 0.0; total = 0; ys = []; preds = []; probs_all = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True); labels = labels.to(device, non_blocking=True)
            logits = model(pixel_values=images).logits
            loss = criterion(logits, labels); probs = torch.softmax(logits, 1); pred = probs.argmax(1)
            n = labels.size(0); total_loss += loss.item() * n; total += n
            ys.extend(labels.cpu().tolist()); preds.extend(pred.cpu().tolist()); probs_all.extend(probs.cpu().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(ys, preds, average="macro", zero_division=0)
    return {"loss": total_loss/total, "accuracy": accuracy_score(ys, preds),
            "precision_macro": precision, "recall_macro": recall, "macro_f1": f1,
            "labels": ys, "predictions": preds, "probabilities": probs_all, "number_of_samples": total}


def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train(); loss_sum = 0.0; correct = 0; total = 0; start = time.time()
    for images, labels in loader:
        images = images.to(device, non_blocking=True); labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(pixel_values=images).logits; loss = criterion(logits, labels)
        if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        n = labels.size(0); loss_sum += loss.item()*n; total += n; correct += (logits.argmax(1)==labels).sum().item()
    return {"loss": loss_sum/total, "accuracy": correct/total, "seconds": time.time()-start, "number_of_samples": total}


def save_predictions(path, test_indices, base_dataset, dataset_root, class_names, metrics):
    ys = np.asarray(metrics["labels"]); preds = np.asarray(metrics["predictions"])
    probs = np.asarray(metrics["probabilities"], dtype=np.float32); conf = probs.max(1); rows = []
    for pos, sample_index in enumerate(test_indices):
        sample_index = int(sample_index); image_path, expected = base_dataset.samples[sample_index]
        y = int(ys[pos]); pred = int(preds[pos])
        if int(expected) != y: raise RuntimeError("Prediction alignment failed")
        rows.append({"prediction_position": pos, "sample_index": sample_index,
                     "relative_path": str(Path(image_path).relative_to(dataset_root)),
                     "true_label_id": y, "true_label_name": class_names[y],
                     "predicted_label_id": pred, "predicted_label_name": class_names[pred],
                     "confidence": float(conf[pos]), "correct": y == pred})
    df = pd.DataFrame(rows); df.to_csv(path, index=False); return df


def main():
    args = parse_arguments(); set_seed(args.seed)
    if not args.dataset_root.exists(): raise FileNotFoundError(args.dataset_root)
    out = args.output_root / f"fraction_{args.percentage}"; ckpt_dir = out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda": raise RuntimeError("CUDA GPU required")
    print(json.dumps({"status":"starting", "percentage":args.percentage, "host":platform.node(),
                      "gpu":torch.cuda.get_device_name(0), "slurm_job_id":os.environ.get("SLURM_JOB_ID", ""),
                      "slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID", "")}, indent=2), flush=True)
    train_base, eval_base, idx, subsets, loaders = create_data(args, device)
    class_names = list(train_base.classes); num_classes = len(class_names)
    if num_classes != 23: raise RuntimeError(f"Expected 23 classes, found {num_classes}")
    class_weights, counts, weights_np = calculate_class_weights(train_base, idx["train"], num_classes, device)
    pd.DataFrame({"class_id":range(num_classes), "class_name":class_names,
                  "training_count":counts, "class_weight":weights_np}).to_csv(out/"class_weights.csv", index=False)
    id2label = dict(enumerate(class_names)); label2id = {v:k for k,v in id2label.items()}
    model = ViTForImageClassification.from_pretrained(args.model_name, num_labels=num_classes,
              id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True).to(device)
    total_parameters = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=True)
    history = []; best_f1 = -1.0; best_accuracy = -1.0; best_epoch = 0; best_path = ckpt_dir/"best_model.pt"
    start = time.time()
    for epoch in range(1, args.epochs+1):
        lr = float(optimizer.param_groups[0]["lr"])
        train_metrics = train_one_epoch(model, loaders["train"], optimizer, criterion, scaler, device)
        val_metrics = evaluate_model(model, loaders["validation"], criterion, device)
        record = {"epoch":epoch, "learning_rate":lr, "train_loss":train_metrics["loss"],
                  "train_accuracy":train_metrics["accuracy"], "validation_loss":val_metrics["loss"],
                  "validation_accuracy":val_metrics["accuracy"],
                  "validation_precision_macro":val_metrics["precision_macro"],
                  "validation_recall_macro":val_metrics["recall_macro"],
                  "validation_macro_f1":val_metrics["macro_f1"], "epoch_seconds":train_metrics["seconds"]}
        history.append(record); pd.DataFrame(history).to_csv(out/"training_history.csv", index=False)
        print(json.dumps(record, indent=2), flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = float(val_metrics["macro_f1"]); best_accuracy = float(val_metrics["accuracy"]); best_epoch = epoch
            torch.save({"epoch":epoch, "model_state_dict":model.state_dict(),
                        "validation_accuracy":best_accuracy, "validation_macro_f1":best_f1,
                        "selection_metric":"validation_macro_f1"}, best_path)
        scheduler.step()
    checkpoint = torch.load(best_path, map_location=device); model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_model(model, loaders["test"], criterion, device)
    report = classification_report(test_metrics["labels"], test_metrics["predictions"], labels=list(range(num_classes)),
                                   target_names=class_names, output_dict=True, zero_division=0)
    matrix = confusion_matrix(test_metrics["labels"], test_metrics["predictions"], labels=list(range(num_classes)))
    pred_df = save_predictions(out/"test_predictions.csv", idx["test"], eval_base, args.dataset_root, class_names, test_metrics)
    result = {"status":"completed", "training_percentage":args.percentage,
              "training_samples":len(subsets["train"]), "validation_samples":len(subsets["validation"]),
              "test_samples":len(subsets["test"]), "epochs":args.epochs, "best_epoch":best_epoch,
              "best_validation_accuracy":best_accuracy, "best_validation_macro_f1":best_f1,
              "test_loss":test_metrics["loss"], "test_accuracy":test_metrics["accuracy"],
              "test_precision_macro":test_metrics["precision_macro"],
              "test_recall_macro":test_metrics["recall_macro"], "test_macro_f1":test_metrics["macro_f1"],
              "correct_test_predictions":int(pred_df["correct"].sum()),
              "incorrect_test_predictions":int((~pred_df["correct"]).sum()),
              "total_parameters":total_parameters, "batch_size":args.batch_size,
              "learning_rate":args.learning_rate, "weight_decay":args.weight_decay, "seed":args.seed,
              "model_name":args.model_name, "selection_metric":"validation_macro_f1",
              "elapsed_minutes":(time.time()-start)/60, "hostname":platform.node(),
              "slurm_job_id":os.environ.get("SLURM_JOB_ID", ""),
              "slurm_array_task_id":os.environ.get("SLURM_ARRAY_TASK_ID", ""),
              "gpu_name":torch.cuda.get_device_name(0), "python_version":platform.python_version(),
              "pytorch_version":torch.__version__, "torchvision_version":torchvision.__version__,
              "transformers_version":transformers.__version__}
    with open(out/"results.json", "w", encoding="utf-8") as f: json.dump(result, f, indent=2)
    pd.DataFrame([result]).to_csv(out/"results.csv", index=False)
    pd.DataFrame(report).transpose().to_csv(out/"classification_report.csv")
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(out/"confusion_matrix.csv")
    print("="*75); print("DATA-SCALE EXPERIMENT COMPLETED"); print("="*75)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
