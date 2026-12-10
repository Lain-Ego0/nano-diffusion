"""生成实验报告全部图表（读取训练日志/评估结果/检查点）。

用法: python scripts/make_figures.py [--figs 1,2,3]
输出: outputs/figures/figXX_*.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLASSES, CLASSES_ZH, load_test_tensor  # noqa: E402
from src.diffusion import GaussianDiffusion  # noqa: E402
from src.utils import load_checkpoint, setup_matplotlib_chinese  # noqa: E402

FIG = ROOT / "outputs" / "figures"
EVAL = ROOT / "outputs" / "eval"
RUN = ROOT / "runs" / "cifar10_cond"
FIG.mkdir(parents=True, exist_ok=True)


def grid(images, rows, cols, row_labels=None, col_labels=None, cell=1.5, title=None,
         fname=None, fontsize=9):
    """把 (N,3,H,W) 的 [0,1] 图像画成 rows x cols 网格。"""
    images = images.cpu()
    fig, axes = plt.subplots(rows, cols, figsize=(cols * cell + (1.2 if row_labels else 0),
                                                 rows * cell + (0.6 if title else 0.2)))
    axes = np.atleast_2d(axes)
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            idx = r * cols + c
            if idx < images.shape[0]:
                img = images[idx].permute(1, 2, 0).numpy()
                ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
            if r == 0 and col_labels is not None:
                ax.set_title(col_labels[c], fontsize=fontsize)
    if row_labels is not None:
        for r, lab in enumerate(row_labels[:rows]):
            axes[r, 0].set_ylabel(lab, fontsize=fontsize, rotation=0, ha="right", va="center")
    if title:
        fig.suptitle(title, fontsize=fontsize + 2)
    fig.tight_layout()
    if fname:
        fig.savefig(FIG / fname, bbox_inches="tight")
        print(f"  -> {FIG / fname}")
    plt.close(fig)


def load_json(path, default=None):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return default


# --------------------------------------------------------------------------- #
# 1. 噪声调度
# --------------------------------------------------------------------------- #
def fig_schedule():
    print("[fig] 01 噪声调度")
    cos = GaussianDiffusion(1000, "cosine", "cpu")
    lin = GaussianDiffusion(1000, "linear", "cpu")
    t = np.arange(1000)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(t, cos.abar.numpy(), label="余弦调度")
    axes[0].plot(t, lin.abar.numpy(), label="线性调度")
    axes[0].set_xlabel("扩散步数 t")
    axes[0].set_ylabel(r"$\bar{\alpha}_t$")
    axes[0].set_title(r"信号保留系数 $\bar{\alpha}_t$")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].semilogy(t, cos.betas.numpy(), label="余弦调度")
    axes[1].semilogy(t, lin.betas.numpy(), label="线性调度")
    axes[1].set_xlabel("扩散步数 t")
    axes[1].set_ylabel(r"$\beta_t$")
    axes[1].set_title(r"每步噪声强度 $\beta_t$")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig01_schedule.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. 前向加噪过程
# --------------------------------------------------------------------------- #
def fig_forward():
    print("[fig] 02 前向加噪过程")
    images, labels = load_test_tensor(ROOT / "data" / "cifar10")
    diff = GaussianDiffusion(1000, "cosine", "cpu")
    picked = []
    for c in (0, 3, 6, 9):
        idx = int(torch.nonzero(labels == c)[0])
        picked.append(images[idx].float() / 127.5 - 1.0)
    x0 = torch.stack(picked)
    ts = [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999]
    frames = diff.q_sample_trajectory(x0, ts)
    tiles = []
    for f in frames:
        tiles.append((f.clamp(-1, 1) + 1) / 2)
    grid(torch.stack(tiles, dim=1).flatten(0, 1), 4, len(ts),
         row_labels=[f"{CLASSES_ZH[c]} (x0→xT)" for c in (0, 3, 6, 9)],
         col_labels=[f"t={t}" for t in ts], cell=1.1, fname="fig02_forward.png", fontsize=7,
         title="前向扩散过程 $q(x_t|x_0)$：同一噪声轨迹逐步加噪")


# --------------------------------------------------------------------------- #
# 3. 数据集样例
# --------------------------------------------------------------------------- #
def fig_dataset():
    print("[fig] 03 数据集样例")
    images, labels = load_test_tensor(ROOT / "data" / "cifar10")
    tiles = []
    for c in range(10):
        idx = torch.nonzero(labels == c).flatten()[:10]
        tiles.append(images[idx].float() / 255.0)
    grid(torch.cat(tiles), 10, 10, row_labels=[f"{i} {CLASSES_ZH[i]}" for i in range(10)],
         cell=0.95, fname="fig03_dataset.png", fontsize=9,
         title="CIFAR-10 测试集样例（每类 10 张，32×32）")


# --------------------------------------------------------------------------- #
# 4. 网络结构示意图
# --------------------------------------------------------------------------- #
def fig_architecture():
    print("[fig] 04 网络结构示意图")
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.45, 10.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f0fe", ec="#3b6fb6", fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(p1, p2, color="#555", ls="-", lw=1.3):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, lw=lw,
                                     ls=ls, color=color))

    def skip(y):
        ax.add_patch(FancyArrowPatch((2.65, y), (8.3, y), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, ls="--", color="#888",
                                     connectionstyle="arc3,rad=0.06"))

    # ---- 条件分支（顶部） ----
    box(2.95, 9.3, 2.25, 0.85, "时间 t\n正弦编码 + MLP", fc="#fff4e5", ec="#c98a2b", fs=7.8)
    box(5.5, 9.3, 2.25, 0.85, "类别 y\nEmbedding 查表", fc="#fff4e5", ec="#c98a2b", fs=7.8)
    box(3.5, 8.15, 3.6, 0.85, "temb = 时间嵌入 + 类别嵌入 (512d)",
        fc="#ffe9cc", ec="#c98a2b", fs=7.9, bold=True)
    arrow((4.05, 9.3), (4.35, 9.0), color="#c98a2b")
    arrow((6.6, 9.3), (6.25, 9.0), color="#c98a2b")
    ax.text(5.3, 7.82, "注入每个 ResBlock 的 AdaGN 调制", fontsize=7.4, color="#c98a2b", ha="center")

    # ---- 编码器 ----
    box(0.55, 8.05, 2.1, 0.9, "输入 x_t\n3×32×32", fc="#f0f0f0", ec="#666", fs=8)
    box(0.55, 6.35, 2.1, 1.35, "32×32×96\nResBlock×2", fc="#dff2e4", ec="#3c8d5a")
    box(0.55, 4.25, 2.1, 1.35, "16×16×192\nResBlock×2 + Attn", fc="#dff2e4", ec="#3c8d5a", fs=8)
    box(0.55, 2.15, 2.1, 1.35, "8×8×192\nResBlock×2", fc="#dff2e4", ec="#3c8d5a")
    box(0.55, 0.05, 2.1, 1.35, "4×4×192\nResBlock×2", fc="#dff2e4", ec="#3c8d5a")

    for y_top in (6.35, 4.25, 2.15):
        arrow((1.6, y_top), (1.6, y_top - 0.75))
        ax.text(1.75, y_top - 0.37, "↓ /2", fontsize=7.6, color="#3c8d5a", va="center")
    arrow((1.6, 8.05), (1.6, 7.7))

    # ---- 中间层 ----
    box(3.9, 0.05, 2.8, 1.35, "Mid: ResBlock + Attn + ResBlock\n(4×4×192)",
        fc="#fde2e4", ec="#c0455c", fs=7.9, bold=True)
    arrow((2.65, 0.72), (3.9, 0.72), color="#c0455c")

    # ---- 解码器 ----
    box(8.3, 0.05, 2.2, 1.35, "4×4×192\nResBlock×3 + Skip", fc="#e7e0f7", ec="#6a4fb3", fs=8)
    box(8.3, 2.15, 2.2, 1.35, "8×8×192\nResBlock×3 + Skip", fc="#e7e0f7", ec="#6a4fb3", fs=8)
    box(8.3, 4.25, 2.2, 1.35, "16×16×192\nResBlock×3 + Skip", fc="#e7e0f7", ec="#6a4fb3", fs=8)
    box(8.3, 6.35, 2.2, 1.35, "32×32×96\nResBlock×3 + Skip", fc="#e7e0f7", ec="#6a4fb3", fs=8)
    arrow((6.7, 0.72), (8.3, 0.72), color="#6a4fb3")
    for y, y_next in ((0.05, 2.15), (2.15, 4.25), (4.25, 6.35)):
        arrow((9.4, y + 1.38), (9.4, y_next - 0.03), color="#6a4fb3")
        ax.text(9.55, y_next - 0.35, "↑ ×2", fontsize=7.6, color="#6a4fb3", va="center")

    # ---- 输出 ----
    box(8.3, 8.05, 2.2, 0.9, "输出噪声预测\n3×32×32（零初始化）", fc="#f0f0f0", ec="#666", fs=7.8)
    arrow((9.4, 7.7), (9.4, 8.05), color="#6a4fb3")

    # ---- 跳连 ----
    for y in (7.02, 4.92, 2.82):
        skip(y)
    # 最底层跳连绕过中间层
    ax.add_patch(FancyArrowPatch((2.65, 0.72), (8.3, 0.72), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.0, ls="--", color="#888",
                                 connectionstyle="arc3,rad=-0.35"))
    ax.text(5.35, 5.95, "跳连：通道拼接", fontsize=7.8, color="#777", ha="center")

    # ---- 标注 ----
    ax.text(0.5, 9.95, "编码器", fontsize=10, fontweight="bold", color="#3c8d5a")
    ax.text(11.0, 2.5, "解码器", fontsize=10, fontweight="bold", color="#6a4fb3",
            rotation=90, va="center")
    ax.text(0.2, -0.4, "说明：解码器每级取 num_res_blocks+1 个同分辨率跳连；16×16 层含 4 头自注意力；总参数量 22.84M",
            fontsize=8, color="#444")
    ax.set_title("条件 U-Net 结构（base=96，通道倍数 1-2-2-2，4 个分辨率层级）", fontsize=12)
    fig.savefig(FIG / "fig04_architecture.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 5. 训练损失曲线
# --------------------------------------------------------------------------- #
def fig_loss():
    print("[fig] 05 训练损失曲线")
    path = RUN / "log.csv"
    if not path.exists():
        print("  跳过（无 log.csv）")
        return
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    steps = np.array([int(r["step"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    lr = np.array([float(r["lr"]) for r in rows])
    # EMA 平滑
    smooth = np.copy(loss)
    for i in range(1, len(smooth)):
        smooth[i] = 0.9 * smooth[i - 1] + 0.1 * smooth[i]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(steps, loss, lw=0.6, alpha=0.35, color="#8ecae6", label="原始损失（每 50 步均值）")
    ax.plot(steps, smooth, lw=1.8, color="#1f6fb2", label="EMA 平滑")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("MSE 噪声预测损失")
    ax.set_title("训练损失曲线（CIFAR-10 类别条件扩散模型）")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(steps, lr, lw=1.2, ls="--", color="#e07a5f", label="学习率")
    ax2.set_ylabel("学习率", color="#e07a5f")
    ax2.tick_params(axis="y", colors="#e07a5f")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig05_loss.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 5b. 损失随扩散步数 t 的分布
# --------------------------------------------------------------------------- #
def fig_loss_by_t():
    print("[fig] 05b 分步数损失分布")
    ckpt = RUN / "ckpt" / "final.pt"
    if not ckpt.exists():
        print("  跳过（无 final.pt）")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, _ = load_checkpoint(ckpt, device=device, use_ema=True)
    diff = GaussianDiffusion(1000, "cosine", device)
    images, labels = load_test_tensor(ROOT / "data" / "cifar10")
    idx = torch.randperm(images.shape[0])[:2048]
    x0 = images[idx].float().div(127.5).sub(1.0).to(device)
    y = labels[idx].to(device)

    ts = np.arange(0, 1000, 50)
    losses = []
    floor = []
    x0_var = float((x0 ** 2).mean().item())
    for t0 in ts:
        tt = torch.full((128,), int(t0), device=device, dtype=torch.long)
        xb, yb = x0[:128], y[:128]
        noise = torch.randn_like(xb)
        xt = diff.q_sample(xb, tt, noise)
        with torch.no_grad():
            pred = model(xt, tt, yb)
        losses.append(torch.nn.functional.mse_loss(pred, noise).item())
        abar = float(diff.abar[t0].item())
        # 「预测 eps = x_t」这一平凡解的损失，用来解释训练初期损失为何下降很快
        floor.append(abar * x0_var + (1.0 - np.sqrt(1.0 - abar)) ** 2)

    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    ax.plot(ts, losses, "o-", color="#1f6fb2", label="训练后模型的平均损失")
    ax.plot(ts, floor, "--", color="#e07a5f", label="平凡解 eps_hat = x_t 的损失下界")
    ax.set_xlabel("扩散步数 t")
    ax.set_ylabel("MSE 噪声预测损失")
    ax.set_title("损失随扩散步数的分布（CIFAR-10 测试集，batch=128）")
    ax.grid(alpha=0.3)
    ax.legend()
    ax2 = ax.twinx()
    ax2.plot(ts, [float(diff.abar[t].item()) for t in ts], ":", color="#3c8d5a", label="abar_t")
    ax2.set_ylabel("abar_t（信号保留系数）", color="#3c8d5a")
    ax2.tick_params(axis="y", colors="#3c8d5a")
    fig.tight_layout()
    fig.savefig(FIG / "fig05b_loss_by_t.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 6. 训练过程样本演进
# --------------------------------------------------------------------------- #
def fig_progress():
    print("[fig] 06 训练过程样本演进")
    ckpts = sorted((RUN / "samples").glob("step_*.pt"))
    if len(ckpts) < 2:
        print("  跳过（样本不足）")
        return
    sel = ckpts[:: max(1, len(ckpts) // 6)][:6]
    rows = []
    for ck in sel:
        d = torch.load(ck, map_location="cpu", weights_only=False)
        imgs = d["images"]  # 100 = 10 类 × 10
        tiles = imgs[::10]  # 每类第一张
        rows.append((int(d["step"]), tiles))
    grid(torch.cat([r[1] for r in rows]), len(rows), 10,
         row_labels=[f"step {r[0]}" for r in rows],
         col_labels=[CLASSES_ZH[i] for i in range(10)],
         cell=0.95, fname="fig06_progress.png", fontsize=8,
         title="训练过程中条件生成样本的演进（每行一个检查点，每列一个类别）")


# --------------------------------------------------------------------------- #
# 7. 最终条件生成网格
# --------------------------------------------------------------------------- #
def fig_class_grid():
    print("[fig] 07 条件生成网格")
    path = EVAL / "grid_class_10x10.pt"
    if not path.exists():
        print("  跳过（无 grid_class_10x10.pt）")
        return
    d = torch.load(path, map_location="cpu", weights_only=False)
    imgs = d["images"]
    grid(imgs, 10, 10, row_labels=[f"{i} {CLASSES_ZH[i]}" for i in range(10)],
         cell=0.95, fname="fig07_class_grid.png", fontsize=9,
         title="类别条件生成结果（DDIM 50 步，CFG w=2，每类 10 张）")


# --------------------------------------------------------------------------- #
# 8/9. CFG 引导
# --------------------------------------------------------------------------- #
def fig_guidance():
    print("[fig] 08/09 CFG 引导")
    path = EVAL / "grid_guidance_sweep.pt"
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=False)
        imgs, ws = d["images"], d["guidances"]
        tiles = torch.stack([imgs[i * 48:(i + 1) * 48][:8] for i in range(len(ws))])
        grid(tiles.flatten(0, 1), len(ws), 8, row_labels=[f"w={w}" for w in ws],
             col_labels=[CLASSES_ZH[i] for i in range(8)], cell=1.05,
             fname="fig08_guidance_grid.png", fontsize=8,
             title="同一初始噪声下，不同 CFG 引导强度 w 的条件生成结果")
    metrics = load_json(EVAL / "metrics.json")
    if metrics and "guidance_sweep" in metrics:
        rows = metrics["guidance_sweep"]
        w = [r["guidance"] for r in rows]
        fid = [r["fid"] for r in rows]
        acc = [r["cond_acc"] * 100 for r in rows]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        color1 = "#1f6fb2"
        ax.plot(w, fid, "o-", color=color1, label="FID（越低越好）")
        ax.set_xlabel("CFG 引导强度 w")
        ax.set_ylabel("FID", color=color1)
        ax.tick_params(axis="y", colors=color1)
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(w, acc, "s--", color="#c0455c", label="条件准确率")
        ax2.set_ylabel("条件准确率 / %", color="#c0455c")
        ax2.tick_params(axis="y", colors="#c0455c")
        ax2.set_ylim(0, 100)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="center right")
        ax.set_title("CFG 引导强度对生成质量与类别一致性的影响")
        fig.tight_layout()
        fig.savefig(FIG / "fig09_guidance_metrics.png", bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------- #
# 10/11. DDIM 步数
# --------------------------------------------------------------------------- #
def fig_ddim():
    print("[fig] 10/11 DDIM 步数")
    path = EVAL / "grid_ddim_steps.pt"
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=False)
        imgs, steps = d["images"], d["steps"]
        tiles = torch.stack([imgs[i * 48:(i + 1) * 48][:8] for i in range(len(steps))])
        grid(tiles.flatten(0, 1), len(steps), 8, row_labels=[f"T'={s}" for s in steps],
             col_labels=[CLASSES_ZH[i] for i in range(8)], cell=1.05,
             fname="fig10_ddim_steps.png", fontsize=8,
             title="同一初始噪声下，不同 DDIM 采样步数的生成结果")
    metrics = load_json(EVAL / "metrics.json")
    if metrics and "ddim_sweep" in metrics:
        rows = metrics["ddim_sweep"]
        steps = [r["steps"] for r in rows]
        fid = [r["fid"] for r in rows]
        acc = [r["cond_acc"] * 100 for r in rows]
        tps = [r["n"] / r["time_sec"] if "n" in r else 0 for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
        ax = axes[0]
        ax.plot(steps, fid, "o-", color="#1f6fb2", label="FID")
        ax.set_xlabel("DDIM 采样步数")
        ax.set_ylabel("FID", color="#1f6fb2")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(steps, acc, "s--", color="#c0455c", label="条件准确率")
        ax2.set_ylabel("条件准确率 / %", color="#c0455c")
        ax2.set_ylim(0, 100)
        ax.set_xscale("log")
        ax.set_title("生成质量 vs 采样步数")
        time_sec = [r["time_sec"] for r in rows]
        axes[1].plot(steps, time_sec, "o-", color="#3c8d5a")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("DDIM 采样步数")
        axes[1].set_ylabel("生成 4000 张耗时 / s")
        axes[1].grid(alpha=0.3)
        axes[1].set_title("采样耗时 vs 步数")
        fig.tight_layout()
        fig.savefig(FIG / "fig11_ddim_metrics.png", bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------- #
# 12. 检查点质量
# --------------------------------------------------------------------------- #
def fig_ckpt():
    print("[fig] 12 检查点质量")
    metrics = load_json(EVAL / "metrics.json")
    if not metrics or "ckpt_sweep" not in metrics:
        print("  跳过")
        return
    rows = metrics["ckpt_sweep"]
    steps = [r["step"] for r in rows]
    fid = [r["fid"] for r in rows]
    acc = [r["cond_acc"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(steps, fid, "o-", color="#1f6fb2", label="FID")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("FID", color="#1f6fb2")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(steps, acc, "s--", color="#c0455c", label="条件准确率")
    ax2.set_ylabel("条件准确率 / %", color="#c0455c")
    ax2.set_ylim(0, 100)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    ax.set_title("生成质量随训练进度的变化")
    fig.tight_layout()
    fig.savefig(FIG / "fig12_ckpt_quality.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 13. 混淆矩阵
# --------------------------------------------------------------------------- #
def fig_confusion():
    print("[fig] 13 混淆矩阵")
    gen_path = EVAL / "confusion_final.npy"
    clf_path = ROOT / "outputs" / "classifier_confusion.npy"
    if not gen_path.exists():
        print("  跳过（无生成混淆矩阵）")
        return
    gen_cm = np.load(gen_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    cmats = [("分类器在真实测试集上的混淆矩阵", None)]
    if clf_path.exists():
        cmats[0] = ("分类器在真实测试集上的混淆矩阵", np.load(clf_path))
    cmats.append(("条件生成样本的分类混淆矩阵", gen_cm))
    for ax, (title, cm) in zip(axes, cmats):
        if cm is None:
            ax.axis("off")
            continue
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels([CLASSES_ZH[i] for i in range(10)], rotation=45, fontsize=8)
        ax.set_yticklabels([CLASSES_ZH[i] for i in range(10)], fontsize=8)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{title}\n(对角均值 {acc*100:.1f}%)", fontsize=10)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实/条件类别")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG / "fig13_confusion.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 14. 反向去噪过程
# --------------------------------------------------------------------------- #
def fig_reverse():
    print("[fig] 14 反向去噪过程")
    ckpt = RUN / "ckpt" / "final.pt"
    if not ckpt.exists():
        print("  跳过（无 final.pt）")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, _ = load_checkpoint(ckpt, device=device, use_ema=True)
    diff = GaussianDiffusion(1000, "cosine", device)
    y = torch.tensor([3], device=device)  # 类别：猫
    targets = [999, 900, 800, 700, 600, 500, 400, 300, 200, 0]
    frames_all = []

    def cb(t, x):
        frames_all.append((int(t), x[0].detach().cpu()))

    diff.ddim_sample(model, (1, 3, 32, 32), y, steps=50, guidance=2.0, callback=cb)
    # 取与目标步数最接近的实际采样步
    picked = [min(frames_all, key=lambda f: abs(f[0] - tt)) for tt in targets]
    labels = [f"t={t}" for t, _ in picked]
    frames = (torch.stack([f[1] for f in picked]).clamp(-1, 1) + 1) / 2
    grid(frames, 1, len(targets), col_labels=labels, cell=1.35,
         fname="fig14_reverse.png", fontsize=8,
         title="反向去噪轨迹（条件：猫；DDIM 50 步，CFG w=2）")


# --------------------------------------------------------------------------- #
# 15. 类别分布
# --------------------------------------------------------------------------- #
def fig_class_dist():
    print("[fig] 15 类别分布")
    metrics = load_json(EVAL / "metrics.json")
    if not metrics:
        return
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    x = np.arange(10)
    width = 0.27
    series = []
    if "guidance_sweep" in metrics:
        for row in metrics["guidance_sweep"]:
            if row["guidance"] in (0.0, 2.0, 5.0):
                series.append((f"w={row['guidance']}", row["class_dist"]))
    if "uncond" in metrics:
        series.append(("无条件（空 token）", metrics["uncond"]["class_dist"]))
    if not series:
        return
    for i, (name, dist) in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, dist, width, label=name)
    ax.axhline(0.1, ls="--", color="k", lw=1, label="均匀分布 (0.1)")
    ax.set_xticks(x)
    ax.set_xticklabels([CLASSES_ZH[i] for i in range(10)])
    ax.set_ylabel("生成样本被分类器判为各类别的比例")
    ax.set_title("生成样本的预测类别分布（CFG 使条件分布更集中）")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig15_class_dist.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 16. 采样速度
# --------------------------------------------------------------------------- #
def fig_speed():
    print("[fig] 16 采样速度")
    metrics = load_json(EVAL / "metrics.json")
    if not metrics or "speed" not in metrics:
        return
    items = list(metrics["speed"].items())
    labels = [k.replace("ddim_", "DDIM ").replace("ddpm_", "DDPM ").replace("_", " ") for k, _ in items]
    ms = [v["ms_per_image"] for _, v in items]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bars = ax.bar(labels, ms, color="#1f6fb2")
    for b, v in zip(bars, ms):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("单张图像采样耗时 / ms")
    ax.set_title("采样耗时对比（RTX 4070 Ti SUPER, batch 256）")
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=20, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig16_speed.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 17. 真实 vs 生成
# --------------------------------------------------------------------------- #
def fig_real_fake():
    print("[fig] 17 真实/生成对比")
    path = EVAL / "grid_class_10x10.pt"
    if not path.exists():
        print("  跳过")
        return
    d = torch.load(path, map_location="cpu", weights_only=False)
    fake = d["images"][::10][:10]
    images, labels = load_test_tensor(ROOT / "data" / "cifar10")
    real = torch.stack([images[torch.nonzero(labels == c).flatten()[0]].float() / 255.0 for c in range(10)])
    tiles = torch.cat([real, fake], 0)
    grid(tiles, 2, 10, row_labels=["真实图像", "生成图像"],
         col_labels=[CLASSES_ZH[i] for i in range(10)], cell=1.15,
         fname="fig17_real_vs_fake.png", fontsize=9,
         title="真实测试集（上）与生成样本（下）对比")


# --------------------------------------------------------------------------- #
# 18. FID 基线对比
# --------------------------------------------------------------------------- #
def fig_baseline():
    print("[fig] 18 文献基线对比")
    metrics = load_json(EVAL / "metrics.json") or {}
    ours = metrics.get("final", {}).get("fid")
    if ours is None:
        print("  跳过")
        return
    methods = ["DDPM\n(800k步训练, 1000步采样)", "DDIM\n(800k步训练, 50步采样)",
               "Improved DDPM\n(800k步训练)", "本实验\n(条件生成, CFG=2)"]
    fids = [3.17, 4.16, 2.94, ours]
    colors = ["#9ecae1", "#9ecae1", "#9ecae1", "#c0455c"]
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    bars = ax.bar(methods, fids, color=colors)
    for b, v in zip(bars, fids):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("FID ↓")
    ax.set_title("与文献报告的 CIFAR-10 FID 对比（注意训练预算相差一个数量级以上）")
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig18_baseline.png", bbox_inches="tight")
    plt.close(fig)


ALL = {
    1: fig_schedule, 2: fig_forward, 3: fig_dataset, 4: fig_architecture, 5: fig_loss,
    55: fig_loss_by_t,
    6: fig_progress, 7: fig_class_grid, 8: fig_guidance, 10: fig_ddim, 12: fig_ckpt,
    13: fig_confusion, 14: fig_reverse, 15: fig_class_dist, 16: fig_speed,
    17: fig_real_fake, 18: fig_baseline,
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--figs", default="", help="逗号分隔的图号，默认全部")
    args = p.parse_args(argv)
    font = setup_matplotlib_chinese()
    print(f"[fig] 中文字体: {font}")
    wanted = [int(x) for x in args.figs.split(",") if x] if args.figs else sorted(ALL)
    for k in wanted:
        fn = ALL.get(k)
        if fn:
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                print(f"  [警告] 图 {k} 生成失败: {e}")


if __name__ == "__main__":
    main()
