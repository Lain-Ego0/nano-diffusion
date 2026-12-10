"""在 CIFAR-10 上训练一个分类器（ResNet-18 适配 32x32），用于评估生成样本的类别一致性。

用法：python scripts/train_classifier.py --epochs 30
输出：checkpoints/classifier_cifar10.pt + outputs/classifier_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classifier import build_classifier  # noqa: E402
from src.data import CLASSES, get_loader  # noqa: E402
from src.utils import set_seed  # noqa: E402


def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    correct = total = 0
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            preds.append(pred.cpu())
            targets.append(y.cpu())
    return correct / total, torch.cat(preds).numpy(), torch.cat(targets).numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(ROOT / "data" / "cifar10"))
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "classifier_cifar10.pt"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    train_loader = get_loader(args.data_dir, train=True, batch_size=args.batch_size, num_workers=args.num_workers)
    test_loader = get_loader(args.data_dir, train=False, batch_size=512, num_workers=args.num_workers)

    model = build_classifier().to(device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    history = []
    best_acc = 0.0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * y.numel()
        scheduler.step()
        acc, _, _ = evaluate(model, test_loader, device)
        loss_epoch = running / len(train_loader.dataset)
        history.append({"epoch": epoch + 1, "train_loss": loss_epoch, "test_acc": acc,
                        "lr": optimizer.param_groups[0]["lr"], "elapsed": time.time() - t0})
        print(f"epoch {epoch+1:3d} | loss {loss_epoch:.4f} | test acc {acc*100:.2f}% | {time.time()-t0:.1f}s")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "acc": acc, "num_classes": 10}, str(out_path))

    # 最终评估：混淆矩阵 + 每类准确率
    ckpt = torch.load(args.out, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    acc, preds, targets = evaluate(model, test_loader, device)
    cm = np.zeros((10, 10), dtype=np.int64)
    for t, pr in zip(targets, preds):
        cm[t, pr] += 1
    per_class = {CLASSES[i]: float(cm[i, i] / cm[i].sum()) for i in range(10)}

    out_json = ROOT / "outputs" / "classifier_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_acc": acc,
                "best_acc": best_acc,
                "num_params": sum(p.numel() for p in model.parameters()),
                "epochs": args.epochs,
                "per_class_acc": per_class,
                "confusion_matrix": cm.tolist(),
                "history": history,
                "elapsed_sec": time.time() - t0,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    np.save(ROOT / "outputs" / "classifier_confusion.npy", cm)
    print(f"[done] 分类器测试准确率 {acc*100:.2f}%（最佳 {best_acc*100:.2f}%），已保存 {args.out}")


if __name__ == "__main__":
    main()
