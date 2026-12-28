"""GPU-ready ResNet-50 transfer-learning trainer for CropEcho Cotton & Paddy disease models.

Designed for 4 GB VRAM GPUs (e.g. RTX 3050 Laptop) using mixed precision (fp16),
class-weighted CrossEntropyLoss, macro-F1 model selection, and honest held-out test metrics.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

REPO = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO / "models"


class SplitCsvDataset(Dataset):
    def __init__(self, rows, class_to_idx, transform=None):
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(REPO / row["path"]) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.class_to_idx[row["label"]]


def load_split_rows(csv_path: Path):
    splits = {"train": [], "val": [], "test": []}
    labels = set()
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            splits[row["split"]].append(row)
            labels.add(row["label"])
    class_names = sorted(labels)
    return splits, class_names


def build_model(num_classes: int):
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def evaluate(model, loader, device, use_amp: bool):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(y.tolist())
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, macro_f1, y_true, y_pred


def train_crop(crop: str, epochs: int, batch_size: int, lr: float, num_workers: int, freeze_epochs: int):
    csv_path = REPO / "datasets" / "prepared" / crop / "split.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {csv_path}. Run prepare_cv_datasets.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\n=== Training {crop.upper()} on {device} (AMP={use_amp}, batch={batch_size}, epochs={epochs}) ===", flush=True)

    splits, class_names = load_split_rows(csv_path)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    print(f"Classes ({len(class_names)}): {class_names}", flush=True)
    print(f"Splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}", flush=True)

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])

    train_loader = DataLoader(
        SplitCsvDataset(splits["train"], class_to_idx, train_tf),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_amp,
    )
    val_loader = DataLoader(
        SplitCsvDataset(splits["val"], class_to_idx, eval_tf),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp,
    )
    test_loader = DataLoader(
        SplitCsvDataset(splits["test"], class_to_idx, eval_tf),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp,
    )

    # Inverse-frequency class weights for imbalanced disease classes
    tr_counts = Counter(r["label"] for r in splits["train"])
    total = sum(tr_counts.values())
    weights_t = torch.tensor(
        [total / (len(class_names) * max(1, tr_counts[c])) for c in class_names],
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights_t)

    model = build_model(len(class_names)).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Stage 1: warm up classifier head, then unfreeze full backbone
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=lr * 5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_pth = MODELS_DIR / f"{crop}_disease_resnet50.pth"
    out_meta = MODELS_DIR / f"{crop}_disease_metadata.json"

    best_val_f1 = -1.0
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        if epoch == freeze_epochs + 1:
            print("Unfreezing full ResNet-50 backbone for fine-tuning...", flush=True)
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - freeze_epochs))

        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(y)
        scheduler.step()

        train_loss = running_loss / max(1, len(splits["train"]))
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device, use_amp)
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})
        print(f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | {elapsed:.0f}s", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "arch": "resnet50",
                "crop": crop,
                "img_size": 224,
                "class_names": class_names,
                "model_state_dict": model.state_dict(),
                "best_val_macro_f1": round(best_val_f1, 4),
            }, out_pth)

    # Final honest evaluation on held-out test set using best checkpoint
    ckpt = torch.load(out_pth, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_f1, y_true, y_pred = evaluate(model, test_loader, device, use_amp)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    print(f"\n[{crop.upper()} TEST] acc={test_acc:.4f} | macro_f1={test_f1:.4f}", flush=True)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0), flush=True)

    meta = {
        "crop": crop,
        "arch": "resnet50",
        "device_used": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "class_names": class_names,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "per_class_test": {c: {k: round(float(v), 4) for k, v in report[c].items()} for c in class_names},
        "history": history,
        "disclaimer": "Prototype research checkpoint trained on South Asian open datasets; requires Indian field validation before agricultural accuracy claims.",
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved checkpoint -> {out_pth}", flush=True)
    print(f"Saved metadata   -> {out_meta}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--crop", choices=["cotton", "paddy"], required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--freeze-epochs", type=int, default=2)
    args = p.parse_args()
    train_crop(args.crop, args.epochs, args.batch_size, args.lr, args.num_workers, args.freeze_epochs)


if __name__ == "__main__":
    main()
