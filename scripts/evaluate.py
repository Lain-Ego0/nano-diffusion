"""定量评估：FID、条件准确率、DDIM 步数/CFG 尺度/训练检查点消融、采样速度。

用法示例
--------
python scripts/evaluate.py --mode all --ckpt runs/cifar10_cond/ckpt/final.pt
python scripts/evaluate.py --mode sweeps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classifier import build_classifier  # noqa: E402
from src.data import CLASSES, CLASSES_ZH, load_test_tensor  # noqa: E402
from src.diffusion import GaussianDiffusion  # noqa: E402
from src.fid import FID  # noqa: E402
from src.utils import load_checkpoint, sample_class_grid, set_seed  # noqa: E402


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def load_classifier(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_classifier()
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model, float(ckpt.get("acc", 0.0))


def load_real_test(data_dir):
    images, labels = load_test_tensor(data_dir)
    x = images.float().div(127.5).sub(1.0)
    return x, labels


def balanced_labels(n: int, device, num_classes: int = 10) -> torch.Tensor:
    y = torch.arange(num_classes, device=device).repeat(n // num_classes + 1)[:n]
    return y


@torch.no_grad()
def generate(
    model,
    diffusion,
    y: torch.Tensor,
    device,
    steps: int = 50,
    guidance: float = 2.0,
    method: str = "ddim",
    batch_size: int = 256,
    x_init: torch.Tensor | None = None,
) -> torch.Tensor:
    outs = []
    img_size = model.img_size
    for i in range(0, y.shape[0], batch_size):
        yb = y[i : i + batch_size]
        xb = None if x_init is None else x_init[i : i + batch_size]
        outs.append(
            diffusion.sample(
                model,
                (yb.shape[0], 3, img_size, img_size),
                yb,
                steps=steps,
                guidance=guidance,
                method=method,
                x_init=xb,
            )
        )
    return torch.cat(outs, 0)


@torch.no_grad()
def classifier_probs(classifier, images, device, batch_size: int = 512) -> torch.Tensor:
    probs = []
    for i in range(0, images.shape[0], batch_size):
        probs.append(classifier(images[i : i + batch_size].to(device)).softmax(1).cpu())
    return torch.cat(probs, 0)


def conditional_accuracy(probs: torch.Tensor, y: torch.Tensor):
    pred = probs.argmax(1)
    acc = (pred.cpu() == y.cpu()).float().mean().item()
    conf = probs.max(1).values.mean().item()
    cm = np.zeros((10, 10), dtype=np.int64)
    for t, p in zip(y.cpu().numpy(), pred.numpy()):
        cm[t, p] += 1
    per_class = {CLASSES[i]: float(cm[i, i] / max(1, cm[i].sum())) for i in range(10)}
    return acc, conf, cm.tolist(), per_class


def fid_from_samples(fid: FID, fake: torch.Tensor, real_stats) -> float:
    mu, sigma = fid.compute_stats(fake)
    return fid.fid_from_stats(real_stats[0], real_stats[1], mu, sigma)


def time_generation(model, diffusion, device, n: int, steps: int, guidance: float, method="ddim") -> float:
    y = balanced_labels(n, device)
    torch.cuda.synchronize()
    t0 = time.time()
    generate(model, diffusion, y, device, steps=steps, guidance=guidance, method=method)
    torch.cuda.synchronize()
    return time.time() - t0


# --------------------------------------------------------------------------- #
# 各项评估
# --------------------------------------------------------------------------- #
def eval_final(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results):
    n = args.n_fid
    print(f"[eval] 主配置：生成 {n} 张（DDIM {args.steps} 步, CFG={args.guidance}）")
    y = balanced_labels(n, device)
    t0 = time.time()
    fake = generate(model, diffusion, y, device, steps=args.steps, guidance=args.guidance)
    gen_time = time.time() - t0
    fid_val = fid_from_samples(fid, fake, real_stats)
    probs = classifier_probs(classifier, fake.clamp(-1, 1), device)
    acc, conf, cm, per_class = conditional_accuracy(probs, y)
    print(f"[eval] FID={fid_val:.3f} | 条件准确率={acc*100:.2f}% | 平均置信度={conf:.3f}")

    results["final"] = {
        "n": n,
        "steps": args.steps,
        "guidance": args.guidance,
        "fid": fid_val,
        "cond_acc": acc,
        "mean_confidence": conf,
        "per_class_acc": per_class,
        "gen_time_sec": gen_time,
        "samples_per_sec": n / gen_time,
    }
    np.save(out_dir / "confusion_final.npy", np.array(cm))

    # 保存 10x10 条件生成网格 + 256 张样本供作图
    grid = (fake[:100].clamp(-1, 1) + 1) / 2
    save_image(grid, out_dir / "samples_final_10x10.png", nrow=10, padding=2)
    torch.save({"images": fake[:256], "labels": y[:256]}, out_dir / "samples_256.pt")
    np.save(out_dir / "class_dist_generated.npy", probs.argmax(1).numpy())


def eval_uncond(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results):
    n = args.n_uncond
    print(f"[eval] 无条件采样 {n} 张（类别取空 token, CFG=1）")
    y = torch.full((n,), model.null_index, device=device, dtype=torch.long)
    fake = generate(model, diffusion, y, device, steps=args.steps, guidance=1.0)
    fid_val = fid_from_samples(fid, fake, real_stats)
    probs = classifier_probs(classifier, fake.clamp(-1, 1), device)
    pred = probs.argmax(1)
    counts = torch.bincount(pred, minlength=10).float()
    dist = (counts / counts.sum()).tolist()
    # 类别分布均匀性：与均匀分布的 KL 散度
    counts_np = counts.detach().cpu().numpy().astype(np.float64)
    p = np.clip(counts_np / counts_np.sum(), 1e-8, None)
    kl = float(np.sum(p * np.log(p / (1.0 / 10.0))))
    print(f"[eval] 无条件 FID={fid_val:.3f} | 类别分布KL={kl:.3f}")
    results["uncond"] = {"n": n, "fid": fid_val, "class_dist": dist, "kl_to_uniform": kl}
    save_image((fake[:100].clamp(-1, 1) + 1) / 2, out_dir / "samples_uncond_10x10.png", nrow=10, padding=2)


def eval_guidance_sweep(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results):
    print("[eval] CFG 尺度消融")
    n = args.n_sweep
    row = []
    for w in args.guidances:
        y = balanced_labels(n, device)
        t0 = time.time()
        fake = generate(model, diffusion, y, device, steps=args.steps, guidance=w)
        dt = time.time() - t0
        fid_val = fid_from_samples(fid, fake, real_stats)
        probs = classifier_probs(classifier, fake.clamp(-1, 1), device)
        acc, conf, cm, per_class = conditional_accuracy(probs, y)
        row.append(
            {
                "guidance": w,
                "fid": fid_val,
                "cond_acc": acc,
                "mean_confidence": conf,
                "time_sec": dt,
                "class_dist": torch.bincount(probs.argmax(1), minlength=10).float().div(n).tolist(),
            }
        )
        print(f"  w={w:<4} FID={fid_val:7.3f} | acc={acc*100:5.2f}% | conf={conf:.3f} | {dt:.1f}s")
    results["guidance_sweep"] = row

    # 同一初始噪声下的引导强度可视化（保证可比）
    y = balanced_labels(8 * 6, device)
    x_init = torch.randn(48, 3, model.img_size, model.img_size, device=device)
    tiles = []
    for w in [0.0, 1.0, 2.0, 3.0, 5.0]:
        g = generate(model, diffusion, y, device, steps=args.steps, guidance=w, x_init=x_init)
        tiles.append((g.clamp(-1, 1) + 1) / 2)
    save_image(torch.cat(tiles, 0), out_dir / "grid_guidance_sweep.png", nrow=8, padding=2)
    torch.save(
        {"images": torch.cat(tiles, 0), "labels": y.cpu(), "guidances": [0.0, 1.0, 2.0, 3.0, 5.0]},
        out_dir / "grid_guidance_sweep.pt",
    )


def eval_ddim_sweep(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results):
    print("[eval] DDIM 采样步数消融")
    n = args.n_sweep
    row = []
    for s in args.ddim_steps:
        y = balanced_labels(n, device)
        t0 = time.time()
        fake = generate(model, diffusion, y, device, steps=s, guidance=args.guidance)
        torch.cuda.synchronize()
        dt = time.time() - t0
        fid_val = fid_from_samples(fid, fake, real_stats)
        probs = classifier_probs(classifier, fake.clamp(-1, 1), device)
        acc, conf, _, _ = conditional_accuracy(probs, y)
        row.append({"steps": s, "fid": fid_val, "cond_acc": acc, "mean_confidence": conf, "time_sec": dt})
        print(f"  steps={s:<4} FID={fid_val:7.3f} | acc={acc*100:5.2f}% | {dt:.1f}s")
    results["ddim_sweep"] = row

    # 固定噪声下的不同步数可视化
    y = balanced_labels(48, device)
    x_init = torch.randn(48, 3, model.img_size, model.img_size, device=device)
    tiles = []
    for s in [10, 20, 50, 100, 250]:
        g = generate(model, diffusion, y, device, steps=s, guidance=args.guidance, x_init=x_init)
        tiles.append((g.clamp(-1, 1) + 1) / 2)
    save_image(torch.cat(tiles, 0), out_dir / "grid_ddim_steps.png", nrow=8, padding=2)
    torch.save(
        {"images": torch.cat(tiles, 0), "labels": y.cpu(), "steps": [10, 20, 50, 100, 250]},
        out_dir / "grid_ddim_steps.pt",
    )


def eval_ddpm_vs_ddim(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results):
    n = 512
    y = balanced_labels(n, device)
    out = {}
    for method, steps in (("ddpm", 1000), ("ddim", 50)):
        t0 = time.time()
        fake = generate(model, diffusion, y, device, steps=steps, guidance=args.guidance, method=method)
        torch.cuda.synchronize()
        dt = time.time() - t0
        fid_val = fid_from_samples(fid, fake, real_stats)
        probs = classifier_probs(classifier, fake.clamp(-1, 1), device)
        acc, _, _, _ = conditional_accuracy(probs, y)
        out[method] = {"n": n, "steps": steps, "fid": fid_val, "cond_acc": acc, "time_sec": dt,
                       "sec_per_image": dt / n}
        print(f"  {method.upper():5s} steps={steps:<4} FID={fid_val:7.3f} | acc={acc*100:5.2f}% | {dt:.1f}s")
        if method == "ddpm":
            save_image((fake[:100].clamp(-1, 1) + 1) / 2, out_dir / "samples_ddpm_10x10.png", nrow=10, padding=2)
    results["ddpm_vs_ddim"] = out


def eval_ckpt_sweep(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results):
    ckpts = sorted((ROOT / "runs" / "cifar10_cond" / "ckpt").glob("step_*.pt"))
    if not ckpts:
        ckpts = sorted((ROOT / "runs").glob("*/ckpt/step_*.pt"))
    print(f"[eval] 检查点消融：{len(ckpts)} 个")
    n = 1024
    y = balanced_labels(n, device)
    row = []
    for ck in ckpts:
        m, _, step = load_checkpoint(ck, device=device, use_ema=True)
        fake = generate(m, diffusion, y, device, steps=args.steps, guidance=args.guidance)
        fid_val = fid_from_samples(fid, fake, real_stats)
        probs = classifier_probs(classifier, fake.clamp(-1, 1), device)
        acc, conf, _, _ = conditional_accuracy(probs, y)
        row.append({"step": int(step), "ckpt": ck.name, "fid": fid_val, "cond_acc": acc,
                    "mean_confidence": conf})
        print(f"  step={step:<6} FID={fid_val:7.3f} | acc={acc*100:5.2f}%")
        del m
        torch.cuda.empty_cache()
    results["ckpt_sweep"] = row


def eval_speed(args, model, diffusion, device, results):
    print("[eval] 采样速度")
    timings = {}
    for method, steps in (("ddim", 10), ("ddim", 20), ("ddim", 50), ("ddim", 100), ("ddpm", 1000)):
        dt = time_generation(model, diffusion, device, n=256, steps=steps, guidance=args.guidance, method=method)
        timings[f"{method}_{steps}"] = {"n": 256, "sec": dt, "ms_per_image": dt / 256 * 1000}
        print(f"  {method}_{steps}: {dt:.2f}s / 256 张 = {dt/256*1000:.1f} ms/张")
    results["speed"] = timings


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "runs" / "cifar10_cond" / "ckpt" / "final.pt"))
    p.add_argument("--classifier", default=str(ROOT / "checkpoints" / "classifier_cifar10.pt"))
    p.add_argument("--data-dir", default=str(ROOT / "data" / "cifar10"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "eval"))
    p.add_argument("--mode", default="all",
                   choices=["all", "final", "uncond", "sweeps", "speed", "ckpts", "grid"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--n-fid", type=int, default=10000)
    p.add_argument("--n-sweep", type=int, default=4000)
    p.add_argument("--n-uncond", type=int, default=2000)
    p.add_argument("--guidances", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    p.add_argument("--ddim-steps", type=int, nargs="+", default=[10, 20, 50, 100, 250])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] 加载检查点 {args.ckpt}")
    model, cfg, step = load_checkpoint(args.ckpt, device=device, use_ema=True)
    diffusion = GaussianDiffusion(
        num_timesteps=cfg.get("args", {}).get("timesteps", 1000),
        schedule=cfg.get("args", {}).get("schedule", "cosine"),
        device=device,
    )
    print(f"[eval] 模型参数量 {sum(p.numel() for p in model.parameters())/1e6:.2f}M, step={step}")

    classifier, clf_acc = load_classifier(args.classifier, device)
    print(f"[eval] 分类器测试准确率 {clf_acc*100:.2f}%")

    fid = FID(device=device)
    real_x, real_y = load_real_test(args.data_dir)
    cache = out_dir / "real_stats.npz"
    if cache.exists():
        d = np.load(cache)
        real_stats = (d["mu"], d["sigma"])
        print("[eval] 载入缓存的真实图像 FID 统计量")
    else:
        print(f"[eval] 计算真实测试集（{real_x.shape[0]} 张）FID 统计量")
        real_stats = fid.compute_stats(real_x)
        np.savez(cache, mu=real_stats[0], sigma=real_stats[1])

    results_path = out_dir / "metrics.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    results["clf_test_acc"] = clf_acc
    results["ckpt_step"] = int(step)

    def dump():
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    mode = args.mode
    if mode in ("all", "final"):
        eval_final(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results)
        dump()
    if mode in ("all", "uncond"):
        eval_uncond(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results)
        dump()
    if mode in ("all", "sweeps"):
        eval_guidance_sweep(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results)
        dump()
        eval_ddim_sweep(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results)
        dump()
        eval_ddpm_vs_ddim(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results)
        dump()
    if mode in ("all", "speed"):
        eval_speed(args, model, diffusion, device, results)
        dump()
    if mode in ("all", "ckpts"):
        eval_ckpt_sweep(args, model, diffusion, device, fid, real_stats, classifier, out_dir, results)
        dump()
    if mode in ("all", "grid"):
        grid = sample_class_grid(model, diffusion, device=device, steps=args.steps,
                                 guidance=args.guidance, n_per_class=10)
        save_image(grid, out_dir / "samples_final_10x10.png", nrow=10, padding=2)
        torch.save({"images": grid, "n_per_class": 10}, out_dir / "grid_class_10x10.pt")
        print("[eval] 已保存类别条件生成网格")

    dump()
    print(f"[done] 评估结果写入 {results_path}")


if __name__ == "__main__":
    main()
