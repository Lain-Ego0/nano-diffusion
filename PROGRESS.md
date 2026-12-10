# 项目进度与续跑说明（供中断后恢复）

更新：2026-12-10 01:10

## 当前状态

| 项 | 状态 |
| --- | --- |
| 环境 | 已完成：venv `env/`，torch 2.9.1+cu126，GPU RTX 4070 Ti SUPER 验证通过 |
| 数据 | 已完成：`data/cifar10/{train,test}.pt`，测试子集 500 张已归档 |
| 评估用分类器 | 已完成：`checkpoints/classifier_cifar10.pt`，测试准确率 88.28% |
| 扩散模型训练 | **进行中**：从 step 8000 恢复，目标 40000 步（`runs/cifar10_cond/`） |
| 图表 | 已生成 fig01~fig05；其余需训练完成后的检查点 |
| 报告 | `report/实验报告.md` 已完成主体，`report/实验报告.docx` 已能生成（数值待填） |

## 恢复训练的命令（若进程再次中断）

```powershell
.\env\Scripts\python.exe scripts\train.py --out-dir runs\cifar10_cond `
  --resume runs\cifar10_cond\ckpt\step_XXXXXX.pt --steps 40000 --max-seconds 5400 `
  --batch-size 128 --lr 2e-4 --warmup 1000 --base-ch 96 --ch-mult 1,2,2,2 `
  --num-res-blocks 2 --attn-res 16 --dropout 0.1 --p-uncond 0.1 --ema-decay 0.9999 `
  --save-every 4000 --sample-every 4000 --num-workers 4 --log-every 100 --amp bf16
```

选择 `ckpt/` 下已有的最大 step 检查点作为 `--resume`。

## 训练完成后的步骤

```powershell
.\env\Scripts\python.exe scripts\evaluate.py --mode all        # 约 25 分钟
.\env\Scripts\python.exe scripts\make_figures.py               # 生成全部图表
.\env\Scripts\python.exe scripts\build_report.py               # 填充数值并生成 docx
```

## ⚠ 内存安全红线（2026-12-10 00:58 事故记录）

* **事故**：`_tools/loss_by_t.py` 一次性把 10000 张 32×32 图送进 U-Net 做前向，
  中间激活约数百 GB；16GB 显存溢出后 Windows WDDM 回退到共享内存，吃光 47GB 系统内存，机器卡死。
  训练进程连带被杀（当时 step 11700，最后检查点 step 8000）。
* **规则**：任何 GPU 前向/反向的 batch 上限 **512**（评估脚本内部已按 256/512/64 分批）；
  不要写 `model(x_big)` 这类一次性大 batch 操作；诊断脚本务必显式分批。
* 已修复：`loss_by_t.py` 改为 256 一张的分批前向。
