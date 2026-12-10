"""诊断：数据统计 + 初始损失，排查训练损失异常快速下降的原因。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_loader
from src.diffusion import GaussianDiffusion
from src.unet import UNet

torch.manual_seed(0)
loader = get_loader(ROOT / "data" / "cifar10", train=True, batch_size=8, num_workers=0)
x, y = next(iter(loader))
print("x shape", x.shape, "min/max/mean", x.min().item(), x.max().item(), x.mean().item())
print("per-image std:", [round(v, 3) for v in x.std(dim=(1, 2, 3)).tolist()])
print("labels", y.tolist())

d = GaussianDiffusion(1000, "cosine", "cpu")
model = UNet(base_ch=96)
t = torch.randint(0, 1000, (x.shape[0],))
noise = torch.randn_like(x)
xt = d.q_sample(x, t, noise)
print("abar at t:", [round(d.abar[i].item(), 4) for i in t.tolist()])
print("xt std:", xt.std().item(), "noise std:", noise.std().item())
with torch.no_grad():
    pred = model(xt, t, y)
print("init loss (MSE pred vs noise):", torch.nn.functional.mse_loss(pred, noise).item())
print("baseline loss (predict 0):", (noise**2).mean().item())

# 按 t 分桶的「预测 0」损失
for lo, hi in ((0, 100), (100, 300), (300, 600), (600, 900), (900, 1000)):
    tt = torch.randint(lo, hi, (64,))
    xt = d.q_sample(x.repeat(8, 1, 1, 1), tt)
    n = torch.randn_like(xt)
    xt = d.q_sample(x.repeat(8, 1, 1, 1), tt, n)
    print(f"t in [{lo},{hi})  predict-0 loss = {(n**2).mean().item():.3f}, xt std = {xt.std().item():.3f}")
