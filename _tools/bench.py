"""基准测试：不同 batch size / 精度下的训练迭代速度与显存占用。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.unet import UNet, count_parameters


def bench(bs: int, amp: str, steps: int = 30, base_ch: int = 128, ch_mult=(1, 2, 2, 2), res=32):
    device = "cuda"
    model = UNet(base_ch=base_ch, ch_mult=ch_mult, img_size=res).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    diff = GaussianDiffusion(1000, "cosine", device)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    x = torch.randn(bs, 3, res, res, device=device)
    y = torch.randint(0, 10, (bs,), device=device)
    torch.cuda.reset_peak_memory_stats()
    # warmup
    for _ in range(5):
        with torch.autocast("cuda", dtype=dtype, enabled=amp != "none"):
            loss = diff.p_losses(model, x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        with torch.autocast("cuda", dtype=dtype, enabled=amp != "none"):
            loss = diff.p_losses(model, x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / steps
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"bs={bs:<4} amp={amp:<4} {dt*1000:6.1f} ms/it  {1/dt:5.2f} it/s  "
        f"{bs/dt:6.0f} img/s  peak={mem:.2f} GB"
    )
    del model, opt, x, y
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("params:%.2fM" % (count_parameters(UNet()) / 1e6))
    for bs in (128, 256, 384):
        for amp in ("bf16", "none"):
            bench(bs, amp)
