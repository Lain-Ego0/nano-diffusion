"""U-Net 骨干网络（从零实现，风格参考 ADM / DDPM）。

结构特点
--------
* 正弦位置编码 + MLP 得到时间嵌入 temb；
* 可学习的类别嵌入 class_emb 与 temb 相加，实现「时间 + 类别」双条件注入；
* 残差块使用 AdaGN（GroupNorm + 由 temb 预测的 scale/shift）注入条件；
* 在低分辨率层插入多头自注意力（默认 16x16）；
* 编码器-解码器对称结构，跳连采用通道拼接；
* 输出层零初始化，保证训练初期模型输出接近 0。

额外类别索引 ``num_classes``（= 真实类别数）作为 CFG 的「空条件」token。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 时间嵌入
# --------------------------------------------------------------------------- #
def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """与 Transformer 相同的正弦位置编码，用于表示扩散步数 t。"""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


# --------------------------------------------------------------------------- #
# 基础模块
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    """带 AdaGN 条件注入的残差块。"""

    def __init__(self, in_ch: int, out_ch: int, temb_dim: int, dropout: float = 0.0, groups: int = 32):
        super().__init__()
        assert in_ch % groups == 0 and out_ch % groups == 0
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Sequential(nn.SiLU(), nn.Linear(temb_dim, out_ch * 2))
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        # AdaGN: h * (1 + scale) + shift，条件信息由 temb 预测
        scale, shift = self.temb_proj(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """空间自注意力块（多头，使用 PyTorch 融合算子 SDPA）。"""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 32):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.reshape(b, 3, self.num_heads, c // self.num_heads, h * w).unbind(1)
        # (B, heads, C/heads, N) -> (B, heads, N, C/heads)
        q, k, v = (t.transpose(-1, -2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


# --------------------------------------------------------------------------- #
# U-Net
# --------------------------------------------------------------------------- #
class UNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 128,
        ch_mult: tuple[int, ...] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (16,),
        dropout: float = 0.1,
        num_classes: int = 10,
        temb_dim: int = 512,
        img_size: int = 32,
        num_heads: int = 4,
        groups: int = 32,
    ):
        super().__init__()
        self.num_classes = num_classes          # 真实类别数
        self.null_index = num_classes           # CFG 空条件 token
        self.img_size = img_size
        self.base_ch = base_ch

        # 条件嵌入
        self.class_emb = nn.Embedding(num_classes + 1, temb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, temb_dim),
            nn.SiLU(),
            nn.Linear(temb_dim, temb_dim),
        )
        self.init_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        # ---------------- 编码器 ----------------
        self.encoder = nn.ModuleList()
        ch = base_ch
        ds = img_size
        for i, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            level = nn.ModuleList()
            for _ in range(num_res_blocks):
                level.append(ResBlock(ch, out_ch, temb_dim, dropout, groups))
                ch = out_ch
                if ds in attn_resolutions:
                    level.append(AttnBlock(ch, num_heads, groups))
            if i != len(ch_mult) - 1:
                level.append(Downsample(ch))
                ds //= 2
            self.encoder.append(level)

        # ---------------- 中间层 ----------------
        self.mid = nn.ModuleList(
            [
                ResBlock(ch, ch, temb_dim, dropout, groups),
                AttnBlock(ch, num_heads, groups),
                ResBlock(ch, ch, temb_dim, dropout, groups),
            ]
        )

        # ---------------- 解码器 ----------------
        self.decoder = nn.ModuleList()
        for i in reversed(range(len(ch_mult))):
            out_ch = base_ch * ch_mult[i]
            level = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                level.append(ResBlock(ch + out_ch, out_ch, temb_dim, dropout, groups))
                ch = out_ch
                if ds in attn_resolutions:
                    level.append(AttnBlock(ch, num_heads, groups))
            if i != 0:
                level.append(Upsample(ch))
                ds *= 2
            self.decoder.append(level)

        # ---------------- 输出层 ----------------
        self.final_norm = nn.GroupNorm(groups, ch)
        self.final_conv = nn.Conv2d(ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) 噪声输入；t: (B,) 整数步数；y: (B,) 类别索引（含 null）。"""
        temb = self.time_mlp(timestep_embedding(t, self.base_ch))
        temb = temb + self.class_emb(y)

        h = self.init_conv(x)
        skips: list[torch.Tensor] = []
        n_levels = len(self.encoder)
        for li, level in enumerate(self.encoder):
            for block in level:
                if isinstance(block, ResBlock):
                    h = block(h, temb)
                    skips.append(h)
                elif isinstance(block, Downsample):
                    # 与 ADM 一致：下采样前的特征也作为跳连，解码端每层用 num_res_blocks+1 个跳连
                    skips.append(h)
                    h = block(h)
                else:
                    h = block(h)
            if li == n_levels - 1:
                skips.append(h)

        for block in self.mid:
            h = block(h, temb) if isinstance(block, ResBlock) else block(h)

        for level in self.decoder:
            for block in level:
                if isinstance(block, ResBlock):
                    skip = skips.pop()
                    h = block(torch.cat([h, skip], dim=1), temb)
                else:
                    h = block(h)

        return self.final_conv(F.silu(self.final_norm(h)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 快速自检
    net = UNet(base_ch=64, ch_mult=(1, 2, 2), num_res_blocks=1, attn_resolutions=(16,))
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    y = torch.tensor([1, 9])
    out = net(x, t, y)
    print("output:", out.shape, "params:", f"{count_parameters(net)/1e6:.2f}M")
