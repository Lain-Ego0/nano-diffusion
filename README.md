# nano-diffusion · 条件式扩散生成（CIFAR-10）：从零实现 DDPM / DDIM / CFG

> 深度学习技术课程「困难」题目 2：**条件式扩散生成：自行实现扩散模型，依据指定条件生成图片**
>
> 本项目不依赖 `diffusers` 等现成扩散库，扩散过程（前向加噪、ELBO 训练目标、DDPM 采样、
> DDIM 采样、无分类器引导 CFG）与条件 U-Net 全部从零实现，包含完整的数据下载、训练、
> 定量/定性评估、图表与实验报告。

---

## 1. 项目结构

```
nano-diffusion/
├── README.md                     # 本文件
├── requirements.txt              # 依赖与安装命令
├── configs/                      # 训练配置快照（运行时自动写入 runs/）
├── src/                          # 核心实现
│   ├── unet.py                   # 条件 U-Net（时间嵌入 + 类别嵌入 + AdaGN + 自注意力）
│   ├── diffusion.py              # 前向过程 / 损失 / DDPM / DDIM / CFG
│   ├── ema.py                    # 指数滑动平均
│   ├── classifier.py             # ResNet-18 分类器（评估生成类别一致性）
│   ├── fid.py                    # FID（Inception-V3 特征 + Fréchet 距离）
│   ├── data.py                   # CIFAR-10 张量数据集、数据加载、测试子集归档
│   └── utils.py                  # 种子、日志、检查点、采样网格、中文字体
├── scripts/
│   ├── prepare_data.py           # parquet -> .pt，归档测试子集
│   ├── train.py                  # 训练扩散模型
│   ├── train_classifier.py       # 训练评估用分类器
│   ├── sample.py                 # 按类别采样生成图片
│   ├── evaluate.py               # FID / 条件准确率 / CFG / DDIM / 检查点消融
│   └── make_figures.py           # 生成全部报告图表
├── _tools/                       # 辅助脚本（多连接下载、基准测试、诊断）
├── data/
│   ├── raw/cifar10/*.parquet     # 原始下载文件
│   ├── cifar10/{train,test}.pt   # 解析后的 uint8 张量
│   └── cifar10_test_sample/      # 归档的测试集子集（500 张 PNG + labels.csv）
├── checkpoints/                  # 分类器权重
├── runs/smoke/                   # 训练冒烟测试
├── runs/cifar10_cond/            # 正式训练：log.csv、ckpt/、samples/
├── outputs/
│   ├── eval/                     # 评估指标 JSON、混淆矩阵、采样网格
│   └── figures/                  # 报告图表 PNG
├── wheels/                       # 离线 CUDA wheel（可删除，约 2.5GB）
└── report/                       # 实验报告（Markdown + docx）
```

## 2. 硬件与软件环境

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER（16 GB，sm_89） |
| 驱动 / CUDA | 621.40 / CUDA 12.6（wheel 自带 runtime） |
| 系统 | Windows 11 |
| Python | 3.12.14（venv） |
| PyTorch | 2.9.1+cu126，torchvision 0.24.1+cu126 |
| 其他 | numpy 2.5.5、matplotlib 3.11.2、pyarrow 26.0.1、scipy 1.18.1、pandas 3.1.2 |

安装（国内网络实测可用）：

```powershell
# 1) 创建虚拟环境（用任意 Python 3.12 均可）
python -m venv env
.\env\Scripts\python.exe -m pip install --upgrade pip

# 2) 安装 CUDA 版 PyTorch（Windows 下 PyPI 的 torch 是 CPU 版！）
.\env\Scripts\python.exe -m pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 `
    --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu126

# 3) 其余依赖
.\env\Scripts\python.exe -m pip install matplotlib tqdm pyarrow pandas scipy `
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

验证：

```powershell
.\env\Scripts\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2.9.1+cu126 True NVIDIA GeForce RTX 4070 Ti SUPER
```

## 3. 数据准备

CIFAR-10 官方发布页在国内访问很慢，本项目通过 HuggingFace 官方镜像
[`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10)（官方 python 版本的逐字节转换）
下载 parquet，再解析为张量。多连接下载器见 `_tools/pdl.py`。

```powershell
# 下载（train 119.7MB + test 23.9MB）
.\env\Scripts\python.exe _tools\pdl.py `
  https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet `
  -o data\raw\cifar10\train.parquet -c 8
.\env\Scripts\python.exe _tools\pdl.py `
  https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet `
  -o data\raw\cifar10\test.parquet -c 6

# 解析 + 归档测试子集
.\env\Scripts\python.exe scripts\prepare_data.py
```

## 4. 训练

```powershell
# 4.1 评估用分类器（约 10 分钟，测试准确率 88.3%）
.\env\Scripts\python.exe scripts\train_classifier.py --epochs 30

# 4.2 条件扩散模型（正式实验：40000 步上限，按显存/时间自动截断）
.\env\Scripts\python.exe scripts\train.py `
  --out-dir runs\cifar10_cond --steps 40000 --max-seconds 6600 `
  --batch-size 128 --lr 2e-4 --base-ch 96 --ch-mult 1,2,2,2 --num-res-blocks 2 `
  --attn-res 16 --dropout 0.1 --p-uncond 0.1 --ema-decay 0.9999 `
  --save-every 4000 --sample-every 4000 --num-workers 4 --amp bf16
```

训练日志：`runs/cifar10_cond/log.csv`；检查点：`runs/cifar10_cond/ckpt/`；
每 4000 步的 100 张条件样本：`runs/cifar10_cond/samples/`。

## 5. 采样与评估

```powershell
# 指定类别生成（例如 0 飞机、3 猫、7 马，每类 8 张）
.\env\Scripts\python.exe scripts\sample.py --classes 0,3,7 --n-per-class 8 `
  --steps 50 --guidance 2.0 --out outputs\samples\demo.png

# 完整定量评估（FID、条件准确率、CFG/DDIM/检查点消融、采样速度）
.\env\Scripts\python.exe scripts\evaluate.py --mode all

# 生成报告图表
.\env\Scripts\python.exe scripts\make_figures.py
```

## 6. 复现清单

| 产物 | 路径 |
| --- | --- |
| 扩散模型最终权重（含 EMA） | `runs/cifar10_cond/ckpt/final.pt` |
| 训练日志 | `runs/cifar10_cond/log.csv` |
| 评估指标 | `outputs/eval/metrics.json` |
| 图表 | `outputs/figures/fig01~fig18*.png` |
| 测试集（归档） | `data/cifar10_test_sample/` |
| 实验报告 | `report/实验报告.docx` |

## 7. 实验结果摘要

| 项目 | 结果 |
| --- | --- |
| 训练规模 | 40,000 步（训练集 5 万张，约 102 个 epoch），83.9 分钟，814 img/s，显存 5.19 GB |
| 模型 | 从零实现的条件 U-Net，22.84 M 参数（base=96，1-2-2-2，4 个分辨率层级） |
| **FID** | **10.81**（6000 张条件样本 vs CIFAR-10 测试集 10000 张；DDIM 50 步，CFG w=2） |
| **条件准确率** | **96.68%**（生成样本经 ResNet-18 分类器判断与条件一致的 top-1，分类器自身准确率 88.28%） |
| 无条件生成 | FID 19.59，预测类别分布与均匀分布的 KL = 0.110 |
| CFG 消融 | w=0 → 10.0% 准确率（随机水平）；w=2 → 96.6%/FID 15.6；w=5 → 99.8% 但 FID 升到 20.4（过引导） |
| DDIM 消融 | 10/20/50/100 步 → FID 24.0/19.4/15.6/13.6，准确率 92.7%/95.3%/96.5%/97.1% |
| 采样速度 | DDIM 50 步 54.6 ms/张；DDPM 1000 步 1094 ms/张 → **快 20.0 倍** |
| 训练进度 | 4k→40k 步：条件准确率 73.1%→96.0%，FID 37.2→22.9（仍未饱和） |

两个影响最大的 bug（均已在报告中记录并被修复）：

1. **采样缺少 `clip_denoised`**：高噪声步的 x̂₀ 误差被 1/√ᾱ_t 放大数百倍并沿采样链累积，
   修复前生成样本 std≈274（完全饱和噪声）、FID 为负；加入 [-1,1] 裁剪后样本类别清晰可辨。
2. **FID 的矩阵平方根实现**：两个对称半正定矩阵的乘积一般不对称，不能用 `eigh` 近似，
   否则 FID 可能为负；改用 `scipy.linalg.sqrtm`。

完整分析与图表见 `report/实验报告.docx`（42 页，19 张图、24 张表）。

## 8. 参考文献

1. Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. arXiv:2006.11239
2. Song, Meng, Ermon. *Denoising Diffusion Implicit Models*. ICLR 2021. arXiv:2010.02502
3. Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021. arXiv:2102.09672
4. Dhariwal, Nichol. *Diffusion Models Beat GANs on Image Synthesis*. NeurIPS 2021. arXiv:2105.05233
5. Ho, Salimans. *Classifier-Free Diffusion Guidance*. NeurIPS Workshop 2021. arXiv:2207.12598
6. Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR 2021. arXiv:2011.13456
7. Sohl-Dickstein et al. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*. ICML 2015.
8. Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022. arXiv:2112.10752
9. Heusel et al. *GANs Trained by a Two-Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS 2017.（FID）
10. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. 2009.（CIFAR-10）
