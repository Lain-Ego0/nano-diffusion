"""训练类别条件扩散模型（CIFAR-10，32x32）。

示例
----
python scripts/train.py --out-dir runs/cifar10_cond --steps 60000 --batch-size 256
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_loader  # noqa: E402
from src.diffusion import GaussianDiffusion  # noqa: E402
from src.ema import EMA  # noqa: E402
from src.unet import UNet, count_parameters  # noqa: E402
from src.utils import (  # noqa: E402
    CSVLogger,
    append_jsonl,
    sample_class_grid,
    save_checkpoint,
    set_seed,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="训练条件扩散模型（CIFAR-10）")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "cifar10"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "cifar10_cond"))
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--base-ch", type=int, default=128)
    p.add_argument("--ch-mult", default="1,2,2,2")
    p.add_argument("--num-res-blocks", type=int, default=2)
    p.add_argument("--attn-res", default="16")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--p-uncond", type=float, default=0.1, help="CFG 训练时的类别丢弃概率")
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--schedule", default="cosine", choices=["cosine", "linear"])
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--sample-steps", type=int, default=50)
    p.add_argument("--sample-guidance", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--channels-last", action="store_true", default=True)
    p.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-seconds", type=float, default=0.0, help="训练时间上限（0 表示不限）")
    p.add_argument("--resume", default="")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)

    ch_mult = tuple(int(v) for v in args.ch_mult.split(","))
    attn_res = tuple(int(v) for v in args.attn_res.split(",") if v)

    model_cfg = dict(
        in_ch=3,
        base_ch=args.base_ch,
        ch_mult=ch_mult,
        num_res_blocks=args.num_res_blocks,
        attn_resolutions=attn_res,
        dropout=args.dropout,
        num_classes=10,
        temb_dim=512,
        img_size=32,
    )
    model = UNet(**model_cfg).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = count_parameters(model)

    diffusion = GaussianDiffusion(num_timesteps=args.timesteps, schedule=args.schedule, device=device)
    ema = EMA(model, decay=args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt.get("step", 0)
        print(f"[resume] 从 {args.resume} 恢复，step={start_step}")

    loader = get_loader(
        args.data_dir, train=True, batch_size=args.batch_size, num_workers=args.num_workers, augment=True
    )
    data_iter = iter(loader)

    run_config = {
        "args": vars(args),
        "model": model_cfg,
        "num_params": n_params,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    logger = CSVLogger(out_dir / "log.csv", ["step", "loss", "lr", "imgs_per_sec", "elapsed", "vram_gb"])
    print(f"[init] device={run_config['device']} params={n_params/1e6:.2f}M steps={args.steps} bs={args.batch_size}")

    use_amp = args.amp != "none" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16")) if use_amp else None

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        progress = min(1.0, max(0.0, progress))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cos)

    t_start = time.time()
    loss_window: list[float] = []
    step = start_step

    def save(step_no: int, tag: str):
        save_checkpoint(
            out_dir / "ckpt" / f"{tag}.pt",
            model=model,
            ema=ema,
            optimizer=optimizer,
            step=step_no,
            config=run_config,
        )

    def do_sample(step_no: int):
        t0 = time.time()
        grid = sample_class_grid(
            ema.ema_model,
            diffusion,
            device=device,
            steps=args.sample_steps,
            guidance=args.sample_guidance,
            n_per_class=10,
            num_classes=10,
        )
        save_image(grid, out_dir / "samples" / f"step_{step_no:06d}.png", nrow=10, padding=2)
        torch.save({"images": grid, "step": step_no}, out_dir / "samples" / f"step_{step_no:06d}.pt")
        print(f"[sample] step={step_no} 采样 100 张耗时 {time.time()-t0:.1f}s")

    while step < args.steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)
        x = x.to(device, non_blocking=True)
        if args.channels_last:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)

        lr = lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast("cuda", dtype=amp_dtype):
                loss = diffusion.p_losses(model, x, y, p_uncond=args.p_uncond)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        else:
            loss = diffusion.p_losses(model, x, y, p_uncond=args.p_uncond)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        ema.update(model)
        loss_window.append(loss.item())
        step += 1

        if step % args.log_every == 0:
            elapsed = time.time() - t_start
            avg_loss = sum(loss_window) / len(loss_window)
            loss_window.clear()
            ips = args.batch_size / (elapsed / max(step - start_step, 1))
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            logger.log(step=step, loss=avg_loss, lr=lr, imgs_per_sec=ips, elapsed=elapsed, vram_gb=vram)
            print(
                f"step {step:6d}/{args.steps} | loss {avg_loss:.4f} | lr {lr:.2e} | "
                f"{ips:7.1f} img/s | {elapsed/60:5.1f} min | vram {vram:.2f} GB"
            )

        if step % args.sample_every == 0 or step == args.steps:
            save(step, tag=f"step_{step:06d}")
            save(step, tag="latest")
            do_sample(step)

        if args.max_seconds and (time.time() - t_start) > args.max_seconds:
            print(f"[stop] 达到时间上限 {args.max_seconds}s，提前结束于 step={step}")
            break

    save(step, tag="final")
    append_jsonl(out_dir / "summary.jsonl", {"step": step, "seconds": time.time() - t_start})
    print(f"[done] 训练结束 step={step}，总耗时 {(time.time()-t_start)/60:.1f} 分钟")
    print(f"[done] 检查点目录: {out_dir/'ckpt'}")


if __name__ == "__main__":
    main()
