"""通用工具：随机种子、日志、检查点、采样网格、绘图字体。"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# 随机种子
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
class CSVLogger:
    def __init__(self, path: str | Path, fieldnames: list[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        self._first = not self.path.exists()

    def log(self, **kwargs) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames)
            if self._first:
                w.writeheader()
                self._first = False
            w.writerow({k: kwargs.get(k, "") for k in self.fieldnames})


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# 检查点
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, ema=None, optimizer=None, step=0, config=None, extra=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": step,
        "config": config or {},
    }
    if ema is not None:
        payload["ema"] = ema.state_dict()
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path, device="cuda", use_ema=True):
    """返回 (model, config, step)，模型已切到 eval 模式。"""
    from .unet import UNet

    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = UNet(**cfg.get("model", {}))
    state = ckpt.get("ema", {}).get("ema_model") if use_ema and "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model, cfg, ckpt.get("step", 0)


# --------------------------------------------------------------------------- #
# 采样网格
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_class_grid(
    model,
    diffusion,
    device="cuda",
    steps: int = 50,
    guidance: float = 2.0,
    n_per_class: int = 8,
    num_classes: int = 10,
) -> torch.Tensor:
    """每个类别生成 n_per_class 张图，返回 (10*n, 3, H, W) 的 [0,1] 张量（按类别分块）。"""
    y = torch.arange(num_classes, device=device).repeat_interleave(n_per_class)
    x = diffusion.sample(model, (y.shape[0], 3, model.img_size, model.img_size), y, steps=steps, guidance=guidance)
    return (x.clamp(-1, 1) + 1.0) / 2.0


# --------------------------------------------------------------------------- #
# 绘图字体（Windows 中文字体）
# --------------------------------------------------------------------------- #
def setup_matplotlib_chinese():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimSun"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 160
    return chosen


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return time.time() - self.t0
