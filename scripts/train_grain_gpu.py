"""Train Model 4 upgrade on RTX 3050 GPU:
1. Wheat Impurity YOLOv8n detector (bark, stone, straw, wheat husk)
2. WheatVision ResNet-50 binary grain defect classifier (healthy vs damaged)
"""
import argparse
import csv
import json
import shutil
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


def train_impurity_yolo(epochs: int, batch_size: int, imgsz: int):
    from ultralytics import YOLO

    data_yaml = REPO / "datasets" / "prepared" / "grain" / "wheat_impurity" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing {data_yaml}. Run prepare_grain_datasets.py first.")

    print(f"\n=== Training WHEAT IMPURITY YOLOv8n (epochs={epochs}, batch={batch_size}, imgsz={imgsz}) ===", flush=True)
    model = YOLO("yolov8n.pt")
    runs_dir = REPO / "datasets" / "yolo_runs"
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=0 if torch.cuda.is_available() else "cpu",
        amp=torch.cuda.is_available(),
        workers=2,
        project=str(runs_dir),
        name="wheat_impurity_v8n",
        exist_ok=True,
        verbose=False,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    dest_pt = MODELS_DIR / "grain_impurity_yolov8n.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best_pt, dest_pt)

    # Honest held-out test split evaluation
    best_model = YOLO(str(dest_pt))
    test_metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch_size,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )
    box = test_metrics.box
    meta = {
        "task": "wheat_impurity_detection",
        "arch": "yolov8n",
        "classes": ["bark", "stone", "straw", "wheat husk"],
        "epochs": epochs,
        "imgsz": imgsz,
        "device_used": "cuda" if torch.cuda.is_available() else "cpu",
        "test_map50": round(float(box.map50), 4),
        "test_map50_95": round(float(box.map), 4),
        "test_precision": round(float(box.mp), 4),
        "test_recall": round(float(box.mr), 4),
        "disclaimer": "Trained on industrial flow Wheat Impurity dataset (Henan Univ.); validate on phone-captured grain photos before field claims.",
    }
    meta_path = MODELS_DIR / "grain_impurity_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[WHEAT IMPURITY TEST] mAP@50={meta['test_map50']:.4f} | mAP@50-95={meta['test_map50_95']:.4f} | P={meta['test_precision']:.4f} | R={meta['test_recall']:.4f}", flush=True)
    print(f"Saved -> {dest_pt} and {meta_path}", flush=True)


class GrainCsvDataset(Dataset):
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


def train_wheatvision_cls(epochs: int, batch_size: int, lr: float):
    csv_path = REPO / "datasets" / "prepared" / "grain" / "wheatvision" / "split.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run prepare_grain_datasets.py first.")

    splits = {"train": [], "val": [], "test": []}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            splits[r["split"]].append(r)
    class_names = sorted({r["label"] for r in splits["train"]})
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\n=== Training WHEATVISION CLASSIFIER on {device} (classes={class_names}, epochs={epochs}) ===", flush=True)
    print(f"Splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}", flush=True)

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])

    train_loader = DataLoader(GrainCsvDataset(splits["train"], class_to_idx, train_tf), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=use_amp)
    val_loader = DataLoader(GrainCsvDataset(splits["val"], class_to_idx, eval_tf), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp)
    test_loader = DataLoader(GrainCsvDataset(splits["test"], class_to_idx, eval_tf), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp)

    counts = Counter(r["label"] for r in splits["train"])
    total = sum(counts.values())
    w = torch.tensor([total / (len(class_names) * max(1, counts[c])) for c in class_names], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w)

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _eval(loader):
        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                yp.extend(logits.argmax(1).cpu().tolist())
                yt.extend(y.tolist())
        acc = sum(a == b for a, b in zip(yt, yp)) / max(1, len(yt))
        return acc, f1_score(yt, yp, average="macro", zero_division=0), yt, yp

    out_pth = MODELS_DIR / "wheatvision_defect_resnet50.pth"
    best_f1 = -1.0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * len(y)
        scheduler.step()
        val_acc, val_f1, _, _ = _eval(val_loader)
        print(f"Epoch {ep:02d}/{epochs} | loss={loss_sum/max(1,len(splits['train'])):.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | {time.time()-t0:.0f}s", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"arch": "resnet50", "class_names": class_names, "model_state_dict": model.state_dict()}, out_pth)

    ckpt = torch.load(out_pth, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_f1, yt, yp = _eval(test_loader)
    rep = classification_report(yt, yp, target_names=class_names, output_dict=True, zero_division=0)
    print(f"\n[WHEATVISION TEST] acc={test_acc:.4f} | macro_f1={test_f1:.4f}", flush=True)
    print(classification_report(yt, yp, target_names=class_names, zero_division=0), flush=True)
    meta = {
        "task": "wheatvision_defect_classification",
        "arch": "resnet50",
        "classes": class_names,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "per_class_test": {c: {k: round(float(v), 4) for k, v in rep[c].items()} for c in class_names},
        "disclaimer": "Trained on CC BY 4.0 WheatVision grouped by original photo stem; validate on local mandi samples before commercial use.",
    }
    meta_path = MODELS_DIR / "wheatvision_defect_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved -> {out_pth} and {meta_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["impurity", "wheatvision", "all"], default="all")
    p.add_argument("--yolo-epochs", type=int, default=20)
    p.add_argument("--yolo-batch", type=int, default=8)
    p.add_argument("--cls-epochs", type=int, default=10)
    p.add_argument("--cls-batch", type=int, default=16)
    args = p.parse_args()
    if args.task in ("impurity", "all"):
        train_impurity_yolo(args.yolo_epochs, args.yolo_batch, 640)
    if args.task in ("wheatvision", "all"):
        train_wheatvision_cls(args.cls_epochs, args.cls_batch, 1e-4)


if __name__ == "__main__":
    main()
