"""CIFAR-10 数据管线。

数据来自 HuggingFace 官方镜像 uoft-cs/cifar10（原始 CIFAR-10 python 版本的逐字节转换），
经 ``scripts/prepare_data.py`` 解包为 ``data/cifar10/train.pt`` / ``test.pt``
（uint8, [N,3,32,32] + int64 标签），本模块在取数时做随机水平翻转与 [-1,1] 归一化。
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CLASSES_ZH = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]


class CIFAR10Tensor(Dataset):
    """从预处理好的 .pt 文件读取 CIFAR-10，避免每次训练都做 PIL 解码。"""

    def __init__(self, root: str | Path, train: bool, augment: bool = True):
        root = Path(root)
        path = root / ("train.pt" if train else "test.pt")
        if not path.exists():
            raise FileNotFoundError(
                f"{path} 不存在，请先运行: python scripts/prepare_data.py"
            )
        blob = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        self.images = blob["images"]  # uint8 [N,3,32,32]
        self.labels = blob["labels"]  # int64 [N]
        self.augment = augment and train

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int):
        x = self.images[idx]
        if self.augment and random.random() < 0.5:
            x = torch.flip(x, dims=[-1])
        x = x.float().div(127.5).sub(1.0)
        return x, self.labels[idx]


def get_dataset(root: str | Path, train: bool, augment: bool = True) -> CIFAR10Tensor:
    return CIFAR10Tensor(root, train=train, augment=augment)


def get_loader(
    root: str | Path,
    train: bool,
    batch_size: int,
    num_workers: int = 4,
    augment: bool = True,
    shuffle: bool | None = None,
    drop_last: bool | None = None,
) -> DataLoader:
    ds = get_dataset(root, train, augment)
    if shuffle is None:
        shuffle = train
    if drop_last is None:
        drop_last = train
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    if num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ds, **kwargs)


def load_test_tensor(root: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """返回测试集原始 uint8 图像与标签（用于 FID 真实分布、可视化）。"""
    ds = CIFAR10Tensor(root, train=False, augment=False)
    return ds.images, ds.labels


def archive_test_subset(
    root: str | Path,
    out_dir: str | Path,
    per_class: int = 50,
) -> Path:
    """把测试集每个类别的前 per_class 张真实图片导出为 PNG + labels.csv + 张量副本。"""
    from torchvision.utils import save_image

    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    images, labels = load_test_tensor(root)

    counts = {c: 0 for c in range(10)}
    rows, tensors, kept_labels = [], [], []
    for i in range(images.shape[0]):
        y = int(labels[i])
        if counts[y] >= per_class:
            continue
        name = f"{y:02d}_{CLASSES[y]}_{counts[y]:03d}.png"
        save_image(images[i].float() / 255.0, img_dir / name)
        rows.append((name, y, CLASSES[y], CLASSES_ZH[y]))
        tensors.append(images[i])
        kept_labels.append(y)
        counts[y] += 1
        if all(v >= per_class for v in counts.values()):
            break

    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", "class_name", "class_name_zh"])
        w.writerows(rows)

    torch.save(
        {"images": torch.stack(tensors), "labels": torch.tensor(kept_labels, dtype=torch.long)},
        out_dir / "test_subset.pt",
    )
    print(f"[data] 已归档测试子集 {len(rows)} 张 -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "data" / "cifar10"
    train = get_dataset(root, train=True)
    test = get_dataset(root, train=False)
    x, y = train[0]
    print(f"train={len(train)} test={len(test)} sample={x.shape} range=({x.min():.1f},{x.max():.1f}) label={y}")
