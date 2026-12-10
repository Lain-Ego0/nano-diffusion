"""单个配置的训练迭代基准（输出即时刷新）。

用法: python bench_one.py --bs 128 --amp bf16 --base-ch 96 [--channels-last] [--compile]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.unet import UNet, count_parameters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--amp", default="bf16")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--base-ch", type=int, default=128)
    p.add_argument("--ch-mult", default="1,2,2,2")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    torch.backends.cudnn.benchmark = True
    ch_mult = tuple(int(v) for v in args.ch_mult.split(","))
    model = UNet(base_ch=args.base_ch, ch_mult=ch_mult).cuda()
    print(f"params {count_parameters(model)/1e6:.2f}M", flush=True)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    diff = GaussianDiffusion(1000, "cosine", "cuda")
    dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    x = torch.randn(args.bs, 3, 32, 32, device="cuda")
    y = torch.randint(0, 10, (args.bs,), device="cuda")
    if args.channels_last:
        x = x.to(memory_format=torch.channels_last)

    def step():
        with torch.autocast("cuda", dtype=dtype, enabled=args.amp != "none"):
            loss = diff.p_losses(model, x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    losses = [step() for _ in range(args.iters)]
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.iters
    print(
        f"bs={args.bs} amp={args.amp} ch={args.base_ch} cl={int(args.channels_last)} "
        f"compile={int(args.compile)} {dt*1000:.1f} ms/it {1/dt:.2f} it/s "
        f"{args.bs/dt:.0f} img/s peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
        f"loss={sum(losses)/len(losses):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
