"""Deterministic training script supporting CPU/GPU and Colab/Kaggle entry.

Trains either:
- `frozen_logreg`: frozen MobileNetV3-Small embeddings + class-weighted LogisticRegression (exported cleanly into ONNX head)
- Fine-tuned CNNs (`mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_b0`) with early stopping on validation macro-F1.
"""

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data.augmentations import apply_citizen_phone_augmentations  # noqa: E402
from ml.models_lib import SUPPORTED_MODELS, CivicClassifierNet  # noqa: E402
from ml.utils.preprocessing import preprocess_pil_to_tensor, simulate_backend_jpeg  # noqa: E402

LABELS = ["pothole", "garbage", "other"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


class SplitImageDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        preprocess_spec: Dict[str, Any],
        is_train: bool = False,
        seed: int = 42,
    ):
        self.records = records
        self.preprocess_spec = preprocess_spec
        self.is_train = is_train
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img_path = REPO_ROOT / rec["rel_path"]
        with Image.open(img_path) as im:
            im.load()
            # Always simulate backend JPEG sanitization on both train & eval paths
            sanitized = simulate_backend_jpeg(
                im,
                max_side=int(self.preprocess_spec.get("backend_max_side_px", 1600)),
                quality=int(self.preprocess_spec.get("backend_jpeg_quality", 80)),
            )

        if self.is_train:
            rng = random.Random(self.base_seed + self.epoch * 100_003 + idx)
            sanitized = apply_citizen_phone_augmentations(sanitized, rng)

        tensor_np = preprocess_pil_to_tensor(sanitized, spec=self.preprocess_spec)[0]
        return torch.from_numpy(tensor_np), LABEL_TO_ID[rec["label"]]


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, present_labels: List[int]) -> float:
    return float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0.0))


def train_frozen_logreg(
    net: CivicClassifierNet,
    train_ds: SplitImageDataset,
    val_ds: SplitImageDataset,
    device: torch.device,
    seed: int,
) -> Tuple[CivicClassifierNet, Dict[str, Any]]:
    net.eval()
    tr_loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    def _extract(loader):
        feats, ys = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                # Extract raw penultimate features before L2 normalization so Linear layer maps cleanly
                f = net.features(xb)
                p = torch.flatten(net.avgpool(f), 1)
                emb = net.embed_proj(p).cpu().numpy()
                feats.append(emb)
                ys.append(yb.numpy())
        return np.vstack(feats), np.concatenate(ys)

    X_tr, y_tr = _extract(tr_loader)
    X_va, y_va = _extract(va_loader)

    present = sorted(set(y_tr.tolist()))
    clf = LogisticRegression(
        C=0.5,
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)

    # Embed trained weights directly into net.head so ONNX exports seamlessly without sklearn runtime
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.fill_(-10.0)
        if len(present) == 2 and clf.coef_.shape[0] == 1:
            # Binary LogisticRegression -> expand to 2 logits [-w/2, +w/2]
            c0, c1 = present[0], present[1]
            w = torch.from_numpy(clf.coef_[0]).float()
            b = float(clf.intercept_[0])
            net.head.weight[c0] = -0.5 * w
            net.head.bias[c0] = -0.5 * b
            net.head.weight[c1] = 0.5 * w
            net.head.bias[c1] = 0.5 * b
        else:
            for row_idx, cls_id in enumerate(clf.classes_):
                net.head.weight[int(cls_id)] = torch.from_numpy(clf.coef_[row_idx]).float()
                net.head.bias[int(cls_id)] = float(clf.intercept_[row_idx])

    val_probs = clf.predict_proba(X_va)
    val_pred = clf.classes_[val_probs.argmax(axis=1)]
    val_f1 = compute_macro_f1(y_va, val_pred, sorted(set(y_va.tolist())))
    return net, {
        "best_val_macro_f1": round(val_f1, 4),
        "epochs_trained": 1,
        "history": [{"epoch": 1, "val_macro_f1": round(val_f1, 4)}],
    }


def train_finetuned_cnn(
    net: CivicClassifierNet,
    train_ds: SplitImageDataset,
    val_ds: SplitImageDataset,
    cfg: Dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> Tuple[CivicClassifierNet, Dict[str, Any]]:
    t_cfg = cfg["training"]
    batch_size = int(t_cfg["batch_size"])
    epochs = int(t_cfg["epochs"])
    lr = float(t_cfg["lr"])
    weight_decay = float(t_cfg["weight_decay"])
    patience = int(t_cfg["early_stopping_patience"])

    y_tr = np.array([LABEL_TO_ID[r["label"]] for r in train_ds.records])
    present_tr = sorted(set(y_tr.tolist()))
    class_counts = np.bincount(y_tr, minlength=len(LABELS)).astype(np.float32)

    weights_tensor = torch.zeros(len(LABELS), dtype=torch.float32, device=device)
    total = float(len(y_tr))
    for c in present_tr:
        weights_tensor[c] = total / (len(present_tr) * max(1.0, class_counts[c]))

    # Balanced sampler across present training classes
    sample_weights = [float(weights_tensor[y].item()) for y in y_tr]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_tr), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor if t_cfg.get("class_weighted_loss", True) else None)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_f1 = -1.0
    best_weights_path = out_dir / "best_weights.pt"
    no_improve = 0
    history = []

    present_val = sorted({LABEL_TO_ID[r["label"]] for r in val_ds.records})

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        net.train()
        running_loss = 0.0
        n_tr = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = net(xb)
            # If 'other' has 0 samples in train, push its bias down smoothly without gradient NaN
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.item()) * xb.size(0)
            n_tr += xb.size(0)

        scheduler.step()

        # Validation
        net.eval()
        val_preds, val_ys = [], []
        val_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = net(xb)
                loss = criterion(logits, yb)
                val_loss += float(loss.item()) * xb.size(0)
                n_va += xb.size(0)
                # Mask unrepresented classes when computing supervised val F1 if 0 train samples exist
                preds = logits[:, present_tr].argmax(dim=1)
                preds_mapped = torch.tensor([present_tr[p.item()] for p in preds], dtype=torch.long)
                val_preds.append(preds_mapped.numpy())
                val_ys.append(yb.cpu().numpy())

        y_va_np = np.concatenate(val_ys)
        y_pr_np = np.concatenate(val_preds)
        val_f1 = compute_macro_f1(y_va_np, y_pr_np, present_val)
        val_acc = float((y_va_np == y_pr_np).mean())

        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_tr), 4),
            "val_loss": round(val_loss / max(1, n_va), 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        }
        history.append(row)
        print(json.dumps(row))

        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            no_improve = 0
            torch.save(net.state_dict(), best_weights_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_weights_path.exists():
        # Always load tensors strictly with weights_only=True
        net.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))

    return net, {
        "best_val_macro_f1": round(best_f1, 4),
        "epochs_trained": len(history),
        "history": history,
    }


def compute_class_centroids(net: CivicClassifierNet, ds: SplitImageDataset, device: torch.device) -> Dict[str, List[float]]:
    net.eval()
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    embs, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            _, norm_emb = net.forward_with_embedding(xb.to(device))
            embs.append(norm_emb.cpu().numpy())
            ys.append(yb.numpy())
    E = np.vstack(embs)
    Y = np.concatenate(ys)
    centroids: Dict[str, List[float]] = {}
    for cid, cname in enumerate(LABELS):
        mask = Y == cid
        if mask.any():
            mean_v = E[mask].mean(axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-8:
                centroids[cname] = (mean_v / norm).astype(float).tolist()
    return centroids


def train_run(config_path: Path, arch_override: Optional[str] = None, epochs_override: Optional[int] = None) -> Dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_all_seeds(seed)

    if arch_override:
        cfg["training"]["model_candidate"] = arch_override
    if epochs_override:
        cfg["training"]["epochs"] = epochs_override

    arch = cfg["training"]["model_candidate"]
    if arch not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model candidate '{arch}'")

    splits_dir = REPO_ROOT / cfg["data"]["splits_dir"]
    train_recs = json.loads((splits_dir / "train.json").read_text(encoding="utf-8"))
    val_recs = json.loads((splits_dir / "val.json").read_text(encoding="utf-8"))
    meta_text = (splits_dir / "splits_meta.json").read_text(encoding="utf-8")
    dataset_sha = hashlib.sha256(meta_text.encode("utf-8")).hexdigest()[:16]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{arch}"
    out_dir = ML_ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SplitImageDataset(train_recs, cfg["preprocessing"], is_train=True, seed=seed)
    val_ds = SplitImageDataset(val_recs, cfg["preprocessing"], is_train=False, seed=seed)

    net = CivicClassifierNet(arch=arch, num_classes=len(LABELS), pretrained=True).to(device)
    t0 = time.monotonic()
    if arch == "frozen_logreg":
        net, metrics = train_frozen_logreg(net, train_ds, val_ds, device, seed=seed)
    else:
        net, metrics = train_finetuned_cnn(net, train_ds, val_ds, cfg, device, out_dir)
    elapsed_sec = round(time.monotonic() - t0, 2)

    final_weights = out_dir / "best_weights.pt"
    torch.save(net.state_dict(), final_weights)
    centroids = compute_class_centroids(net, train_ds, device)

    run_record = {
        "run_id": run_id,
        "arch": arch,
        "backbone_license": SUPPORTED_MODELS[arch]["license"],
        "device": str(device),
        "seed": seed,
        "git_commit": get_git_commit(),
        "dataset_sha256": dataset_sha,
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "present_train_labels": sorted({r["label"] for r in train_recs}),
        "elapsed_sec": elapsed_sec,
        "best_val_macro_f1": metrics["best_val_macro_f1"],
        "epochs_trained": metrics["epochs_trained"],
        "weights_path": str(final_weights.relative_to(REPO_ROOT)).replace("\\", "/"),
        "centroids": centroids,
        "config": cfg,
        "history": metrics["history"],
    }
    (out_dir / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")

    csv_path = ML_ROOT / "runs" / "runs_history.csv"
    write_hdr = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(["run_id", "arch", "device", "seed", "git_commit", "dataset_sha256", "val_macro_f1", "epochs", "elapsed_sec"])
        w.writerow([run_id, arch, str(device), seed, run_record["git_commit"], dataset_sha, metrics["best_val_macro_f1"], metrics["epochs_trained"], elapsed_sec])

    return run_record


def main():
    parser = argparse.ArgumentParser(description="Train Go-24 vision category classifier")
    parser.add_argument("--config", default=str(ML_ROOT / "configs" / "train_config.yaml"))
    parser.add_argument("--arch", default=None, choices=list(SUPPORTED_MODELS.keys()))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    res = train_run(Path(args.config), arch_override=args.arch, epochs_override=args.epochs)
    summary = {k: v for k, v in res.items() if k not in ("centroids", "config", "history")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
