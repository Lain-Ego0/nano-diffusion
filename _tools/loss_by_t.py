"""分析训练损失随扩散步数 t 的分布，验证损失量级是否合理。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_test_tensor
from src.diffusion import GaussianDiffusion
from src.utils import load_checkpoint

torch.manual_seed(0)
device = "cuda"
ckpt = sys.argv[1]
model, cfg, step = load_checkpoint(ckpt, device=device, use_ema=True)
print("ckpt step", step, flush=True)
diff = GaussianDiffusion(1000, "cosine", device)

images, labels = load_test_tensor(ROOT / "data" / "cifar10")
idx = torch.randperm(images.shape[0])[:4000]
x0 = images[idx].float().div(127.5).sub(1.0).to(device)
y = labels[idx].to(device)

bins = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 600), (600, 800), (800, 950), (950, 1000)]
print(f"{'t 区间':>12} {'平均损失':>10}")
for lo, hi in bins:
    tt = torch.randint(lo, hi, (x0.shape[0],), device=device)
    noise = torch.randn_like(x0)
    xt = diff.q_sample(x0, tt, noise)
    with torch.no_grad():
        pred = model(xt, tt, y)
    loss = F.mse_loss(pred, noise).item()
    print(f"[{lo:>4},{hi:>4})  {loss:10.4f}", flush=True)

# 均匀 t 的平均损失（等价于训练损失）；必须分批前向，避免显存/内存爆炸
chunk = 256
total, count = 0.0, 0
for i in range(0, 2000, chunk):
    xb = x0[i:i + chunk]
    yb = y[i:i + chunk]
    tt = torch.randint(0, 1000, (xb.shape[0],), device=device)
    noise = torch.randn_like(xb)
    xt = diff.q_sample(xb, tt, noise)
    with torch.no_grad():
        pred = model(xt, tt, yb)
    total += F.mse_loss(pred, noise, reduction="sum").item() * xb.shape[0]
    count += xb.shape[0]
print("uniform-t loss:", round(total / count, 4), flush=True)

# 预测 0 的基线
print("predict-0 baseline:", round((torch.randn(256, 3, 32, 32, device=device) ** 2).mean().item(), 4))
