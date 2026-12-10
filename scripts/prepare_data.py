"""数据准备：从 HuggingFace 镜像 parquet 解出 CIFAR-10 张量，并归档可检查的测试子集。

步骤
----
1. 下载（多连接并行，见 _tools/pdl.py）:
   https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet
   https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet
2. 解析 parquet -> data/cifar10/train.pt, test.pt
3. 归档 data/cifar10_test_sample/{images/*.png, labels.csv, test_subset.pt}
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import archive_test_subset  # noqa: E402


def convert_parquet(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    table = pq.read_table(str(path))
    print(f"[prepare] {path.name}: {table.num_rows} 行, 列={table.column_names}")
    col_img = "img" if "img" in table.column_names else table.column_names[0]
    imgs = table.column(col_img).to_pylist()
    labels = table.column("label").to_numpy()

    arr = np.empty((len(imgs), 32, 32, 3), dtype=np.uint8)
    for i, item in enumerate(imgs):
        if isinstance(item, dict):
            raw = item.get("bytes") or item.get("path")
            if isinstance(raw, str):
                raw = Path(raw).read_bytes()
        else:
            raw = item
        arr[i] = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    images = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # N,3,32,32
    return images, torch.from_numpy(labels.astype(np.int64))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "cifar10"))
    p.add_argument("--out-dir", default=str(ROOT / "data" / "cifar10"))
    p.add_argument("--archive-per-class", type=int, default=50)
    args = p.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, fname in (("train", "train.parquet"), ("test", "test.parquet")):
        pq_path = raw_dir / fname
        out_path = out_dir / f"{split}.pt"
        if not pq_path.exists():
            raise FileNotFoundError(f"缺少 {pq_path}，请先用 _tools/pdl.py 下载")
        if out_path.exists():
            print(f"[prepare] {out_path.name} 已存在，跳过转换")
        else:
            images, labels = convert_parquet(pq_path)
            torch.save({"images": images, "labels": labels}, out_path)
            print(f"[prepare] 保存 {out_path}  {tuple(images.shape)} {images.dtype}")
        d = torch.load(out_path, map_location="cpu", weights_only=False)
        counts = torch.bincount(d["labels"], minlength=10).tolist()
        print(f"  {split}: {d['images'].shape[0]} 张, 类别分布 {counts}")

    archive_test_subset(out_dir, ROOT / "data" / "cifar10_test_sample", per_class=args.archive_per_class)


if __name__ == "__main__":
    main()
