"""用修复后的采样器重新生成各检查点的样本网格（覆盖训练过程中生成的有缺陷样本）。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion  # noqa: E402
from src.utils import load_checkpoint, sample_class_grid  # noqa: E402

RUN = ROOT / "runs" / "cifar10_cond"
device = "cuda"
ckpts = sorted((RUN / "ckpt").glob("step_*.pt"))
print(f"[regen] {len(ckpts)} 个检查点", flush=True)

for ck in ckpts:
    step = int(ck.stem.split("_")[1])
    model, cfg, _ = load_checkpoint(ck, device=device, use_ema=True)
    diff = GaussianDiffusion(cfg.get("args", {}).get("timesteps", 1000), "cosine", device)
    grid = sample_class_grid(model, diff, device=device, steps=50, guidance=2.0, n_per_class=10)
    save_image(grid, RUN / "samples" / f"step_{step:06d}.png", nrow=10, padding=2)
    torch.save({"images": grid, "step": step}, RUN / "samples" / f"step_{step:06d}.pt")
    print(f"[regen] step {step} done", flush=True)
    del model
    torch.cuda.empty_cache()
print("[regen] all done")
