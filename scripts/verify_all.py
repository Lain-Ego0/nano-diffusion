"""交付前自检：核对数据、模型、指标、图表、报告是否齐全，并打印关键结果。

用法: python scripts/verify_all.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKS = [
    ("环境依赖", ["env/Scripts/python.exe", "requirements.txt"]),
    ("数据集", ["data/cifar10/train.pt", "data/cifar10/test.pt"]),
    ("归档测试集", ["data/cifar10_test_sample/labels.csv", "data/cifar10_test_sample/test_subset.pt"]),
    ("分类器", ["checkpoints/classifier_cifar10.pt", "outputs/classifier_metrics.json"]),
    ("模型权重", ["runs/cifar10_cond/ckpt/final.pt", "runs/cifar10_cond/log.csv"]),
    ("评估指标", ["outputs/eval/metrics.json"]),
    ("报告", ["report/实验报告.md", "report/实验报告.docx"]),
    ("源码", ["src/unet.py", "src/diffusion.py", "src/fid.py", "src/data.py",
              "scripts/train.py", "scripts/evaluate.py", "scripts/make_figures.py"]),
]
FIGURES = [
    "fig01_schedule.png", "fig02_forward.png", "fig03_dataset.png", "fig04_architecture.png",
    "fig05_loss.png", "fig05b_loss_by_t.png", "fig06_progress.png", "fig07_class_grid.png",
    "fig08_guidance_grid.png", "fig09_guidance_metrics.png", "fig10_ddim_steps.png",
    "fig11_ddim_metrics.png", "fig12_ckpt_quality.png", "fig13_confusion.png",
    "fig14_reverse.png", "fig15_class_dist.png", "fig16_speed.png", "fig17_real_vs_fake.png",
    "fig18_baseline.png",
]


def check_group(name, items):
    missing = [i for i in items if not (ROOT / i).exists()]
    status = "OK  " if not missing else "缺失"
    print(f"[{status}] {name:<10} {len(items)-len(missing)}/{len(items)}")
    for m in missing:
        print(f"         - 缺少 {m}   完整路径 {ROOT / m}")
    return len(missing)


def main():
    print(f"项目根目录: {ROOT}\n" + "=" * 66)
    missing = sum(check_group(n, items) for n, items in CHECKS)
    missing += check_group("图表", [f"outputs/figures/{f}" for f in FIGURES])

    print("\n" + "=" * 66)
    log = ROOT / "runs" / "cifar10_cond" / "log.csv"
    if log.exists():
        rows = list(csv.DictReader(open(log, encoding="utf-8")))
        last = rows[-1]
        print(f"训练: {last['step']} 步, 用时 {float(last['elapsed'])/60:.1f} 分钟, "
              f"最终损失 {float(last['loss']):.4f}")
        print(f"      吞吐 {float(last['imgs_per_sec']):.0f} img/s, 显存 {float(last['vram_gb']):.2f} GB")
    metrics_path = ROOT / "outputs" / "eval" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        fin = m.get("final", {})
        print(f"主结果: FID={fin.get('fid')}, 条件准确率={fin.get('cond_acc')}, "
              f"分类器准确率={m.get('clf_test_acc')}")
        for key, label in (("guidance_sweep", "CFG 扫描"), ("ddim_sweep", "DDIM 扫描"),
                           ("ckpt_sweep", "检查点扫描"), ("ddpm_vs_ddim", "DDPM/DDIM 对比")):
            print(f"  {label}: {'有' if key in m else '缺'}")
        if "speed" in m:
            sp = m["speed"]
            if "ddim_50" in sp and "ddpm_1000" in sp:
                print(f"  加速比 DDIM50 / DDPM1000 = {sp['ddpm_1000']['sec']/sp['ddim_50']['sec']:.1f}×")
    docx = ROOT / "report" / "实验报告.docx"
    if docx.exists():
        from docx import Document

        d = Document(str(docx))
        print(f"报告: {len(d.paragraphs)} 段, {len(d.tables)} 表, {docx.stat().st_size/1e6:.2f} MB")
    print("=" * 66)
    print("全部检查通过" if missing == 0 else f"有 {missing} 项缺失")
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
