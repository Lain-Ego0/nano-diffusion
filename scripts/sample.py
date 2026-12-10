"""按类别条件采样并保存图片网格。

示例
----
python scripts/sample.py --ckpt runs/cifar10_cond/ckpt/final.pt --classes 0,1,2,3 --n-per-class 8 \
    --steps 50 --guidance 2.0 --out outputs/samples/demo.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLASSES, CLASSES_ZH  # noqa: E402
from src.diffusion import GaussianDiffusion  # noqa: E402
from src.utils import load_checkpoint, set_seed  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "runs" / "cifar10_cond" / "ckpt" / "final.pt"))
    p.add_argument("--classes", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--n-per-class", type=int, default=8)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--method", default="ddim", choices=["ddim", "ddpm"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "outputs" / "samples" / "conditional_samples.png"))
    p.add_argument("--use-raw", action="store_true", help="使用未做 EMA 的原始权重")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, step = load_checkpoint(args.ckpt, device=device, use_ema=not args.use_raw)
    diffusion = GaussianDiffusion(
        num_timesteps=cfg.get("args", {}).get("timesteps", 1000),
        schedule=cfg.get("args", {}).get("schedule", "cosine"),
        device=device,
    )
    classes = [int(c) for c in args.classes.split(",") if c != ""]
    y = torch.tensor([c for c in classes for _ in range(args.n_per_class)], device=device)
    print(f"[sample] 检查点 step={step}, 类别={classes}, CFG={args.guidance}, {args.method} {args.steps} 步")
    samples = diffusion.sample(
        model,
        (y.shape[0], 3, model.img_size, model.img_size),
        y,
        steps=args.steps,
        guidance=args.guidance,
        method=args.method,
    )
    grid = (samples.clamp(-1, 1) + 1) / 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, out, nrow=args.n_per_class, padding=2)
    print(f"[sample] 已保存 {out}")
    for c in classes:
        print(f"  {c}: {CLASSES[c]} / {CLASSES_ZH[c]}")


if __name__ == "__main__":
    main()
