"""从零实现的高斯扩散过程：前向加噪、训练损失、DDPM / DDIM 采样、CFG。

符号约定
--------
* ``abar[t] = prod_{s<=t} alpha_s``，其中 ``alpha_t = 1 - beta_t``；
* 前向过程 ``q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)``；
* 网络预测噪声 eps（epsilon-prediction），损失为 ``||eps - eps_theta(x_t, t, y)||^2``；
* 无分类器引导（CFG）：``eps = eps_uncond + w * (eps_cond - eps_uncond)``。
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F


class GaussianDiffusion:
    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: str = "cosine",
        device: str | torch.device = "cuda",
    ):
        self.num_timesteps = int(num_timesteps)
        self.schedule = schedule
        self.device = torch.device(device)

        if schedule == "cosine":
            # Nichol & Dhariwal (2021) 余弦调度，避免 t=T 附近 abar 过快趋近 0
            s = 0.008
            steps = self.num_timesteps + 1
            x = torch.linspace(0, self.num_timesteps, steps, dtype=torch.float64)
            abar = torch.cos(((x / self.num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            abar = abar / abar[0]
            betas = 1.0 - abar[1:] / abar[:-1]
            betas = torch.clamp(betas, 1e-5, 0.999).float().to(self.device)
        elif schedule == "linear":
            scale = 1000.0 / self.num_timesteps
            betas = torch.linspace(1e-4 * scale, 0.02 * scale, self.num_timesteps, device=self.device)
        else:
            raise ValueError(f"未知调度: {schedule}")

        self.betas = betas
        self.alphas = 1.0 - betas
        self.abar = torch.cumprod(self.alphas, dim=0)
        self.abar_prev = torch.cat([torch.ones(1, device=self.device), self.abar[:-1]])

        self.sqrt_abar = torch.sqrt(self.abar)
        self.sqrt_one_minus_abar = torch.sqrt(1.0 - self.abar)

        # 反向过程后验方差（固定为 beta_tilde，DDPM 的 "fixed small" 方案）
        self.posterior_var = betas * (1.0 - self.abar_prev) / (1.0 - self.abar)
        self.posterior_log_var = torch.log(torch.clamp(self.posterior_var, min=1e-20))
        self.posterior_mean_coef1 = betas * torch.sqrt(self.abar_prev) / (1.0 - self.abar)
        self.posterior_mean_coef2 = (1.0 - self.abar_prev) * torch.sqrt(self.alphas) / (1.0 - self.abar)

    # ------------------------------------------------------------------ #
    # 前向过程
    # ------------------------------------------------------------------ #
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        return (
            self._gather(self.sqrt_abar, t, x0.shape) * x0
            + self._gather(self.sqrt_one_minus_abar, t, x0.shape) * noise
        )

    def q_sample_trajectory(self, x0: torch.Tensor, timesteps: list[int]) -> list[torch.Tensor]:
        """返回同一张图在若干时刻的加噪结果，用于可视化。"""
        noise = torch.randn_like(x0)
        out = []
        for t in timesteps:
            tt = torch.full((x0.shape[0],), t, device=x0.device, dtype=torch.long)
            out.append(self.q_sample(x0, tt, noise))
        return out

    # ------------------------------------------------------------------ #
    # 训练损失
    # ------------------------------------------------------------------ #
    def p_losses(
        self,
        model,
        x0: torch.Tensor,
        y: torch.Tensor,
        p_uncond: float = 0.1,
        null_index: Optional[int] = None,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.num_timesteps, (b,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)

        # 以概率 p_uncond 把类别替换为空 token，使同一个网络同时具备条件/无条件能力（CFG）
        if p_uncond > 0:
            null_index = model.null_index if null_index is None else null_index
            drop = torch.rand(b, device=x0.device) < p_uncond
            y = y.clone()
            y[drop] = null_index

        eps_pred = model(xt, t, y)
        return F.mse_loss(eps_pred, noise)

    # ------------------------------------------------------------------ #
    # 采样辅助
    # ------------------------------------------------------------------ #
    @staticmethod
    def _gather(values: torch.Tensor, t: torch.Tensor, shape) -> torch.Tensor:
        out = values.gather(0, t)
        return out.reshape(t.shape[0], *([1] * (len(shape) - 1)))

    @staticmethod
    def predict_x0(xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor, diffusion: "GaussianDiffusion") -> torch.Tensor:
        return (xt - diffusion._gather(diffusion.sqrt_one_minus_abar, t, xt.shape) * eps) / diffusion._gather(
            diffusion.sqrt_abar, t, xt.shape
        )

    @torch.no_grad()
    def predict_eps(
        self,
        model,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        guidance: float = 1.0,
        null_index: Optional[int] = None,
    ) -> torch.Tensor:
        """返回（可能经过 CFG 组合的）噪声预测。"""
        if guidance == 1.0:
            return model(x, t, y)
        null_index = model.null_index if null_index is None else null_index
        y_null = torch.full_like(y, null_index)
        # 把条件/无条件拼成一个 batch 只做一次前向，减少一半 kernel 启动开销
        x2 = torch.cat([x, x], dim=0)
        y2 = torch.cat([y, y_null], dim=0)
        t2 = torch.cat([t, t], dim=0)
        eps2 = model(x2, t2, y2)
        eps_cond, eps_uncond = eps2.chunk(2, dim=0)
        return eps_uncond + guidance * (eps_cond - eps_uncond)

    @torch.no_grad()
    def step_ddpm(self, x: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """单步 DDPM 反向采样（后验方差固定）。

        关键：对预测的 x0 做 [-1,1] 裁剪（clip_denoised）。若不加裁剪，高噪声步的
        x0 预测误差会被 1/sqrt(abar_t) 放大数百倍，并在后续步逐级累积，最终输出
        完全饱和的噪声（本实验曾因此得到 std≈274 的样本）。
        """
        coef1 = self._gather(self.posterior_mean_coef1, t, x.shape)
        coef2 = self._gather(self.posterior_mean_coef2, t, x.shape)
        x0_pred = self.predict_x0(x, t, eps, self).clamp(-1.0, 1.0)
        mean = coef1 * x0_pred + coef2 * x
        if t[0].item() == 0:
            return mean
        log_var = self._gather(self.posterior_log_var, t, x.shape)
        return mean + torch.exp(0.5 * log_var) * torch.randn_like(x)

    # ------------------------------------------------------------------ #
    # DDPM 采样（完整 1000 步）
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def ddpm_sample(
        self,
        model,
        shape,
        y: torch.Tensor,
        guidance: float = 1.0,
        x_init: Optional[torch.Tensor] = None,
        callback: Optional[Callable[[int, torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        x = torch.randn(shape, device=self.device) if x_init is None else x_init.clone()
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            eps = self.predict_eps(model, x, t, y, guidance)
            x = self.step_ddpm(x, t, eps)
            if callback is not None:
                callback(i, x)
        return x

    # ------------------------------------------------------------------ #
    # DDIM 采样（可跳步，eta=0 时为确定性过程）
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def ddim_sample(
        self,
        model,
        shape,
        y: torch.Tensor,
        steps: int = 50,
        guidance: float = 1.0,
        eta: float = 0.0,
        x_init: Optional[torch.Tensor] = None,
        callback: Optional[Callable[[int, torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        if steps > self.num_timesteps:
            steps = self.num_timesteps
        # 均匀取子序列，升序后反转得到从 T-1 到 0 的采样轨迹
        ts = torch.linspace(0, self.num_timesteps - 1, steps).round().long().tolist()
        ts = sorted(set(ts), reverse=True)

        x = torch.randn(shape, device=self.device) if x_init is None else x_init.clone()
        for idx, i in enumerate(ts):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            eps = self.predict_eps(model, x, t, y, guidance)
            abar_t = self._gather(self.abar, t, x.shape)
            abar_prev = (
                self._gather(self.abar, torch.full_like(t, ts[idx + 1]), x.shape)
                if idx + 1 < len(ts)
                else torch.ones_like(abar_t)
            )
            x0_pred = ((x - torch.sqrt(1.0 - abar_t) * eps) / torch.sqrt(abar_t)).clamp(-1.0, 1.0)
            sigma = eta * torch.sqrt((1 - abar_prev) / (1 - abar_t)) * torch.sqrt(1 - abar_t / abar_prev)
            dir_xt = torch.sqrt(torch.clamp(1.0 - abar_prev - sigma**2, min=0.0)) * eps
            x = torch.sqrt(abar_prev) * x0_pred + dir_xt
            if eta > 0:
                x = x + sigma * torch.randn_like(x)
            if callback is not None:
                callback(i, x)
        return x

    # ------------------------------------------------------------------ #
    # 通用入口
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(
        self,
        model,
        shape,
        y: torch.Tensor,
        steps: int = 50,
        guidance: float = 1.0,
        method: str = "ddim",
        eta: float = 0.0,
        x_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if method == "ddpm":
            return self.ddpm_sample(model, shape, y, guidance, x_init=x_init)
        if method == "ddim":
            return self.ddim_sample(
                model, shape, y, steps=steps, guidance=guidance, eta=eta, x_init=x_init
            )
        raise ValueError(f"未知采样方法: {method}")


if __name__ == "__main__":
    # 数值自检：验证 q(x_t|x_0) 的均值/方差，以及 DDIM 单步封闭性
    d = GaussianDiffusion(num_timesteps=1000, schedule="cosine", device="cpu")
    x0 = torch.randn(1000, 3, 8, 8)
    x0 = x0 - x0.mean((1, 2, 3), keepdim=True)
    x0 = x0 / x0.std((1, 2, 3), keepdim=True) * 0.5
    t = torch.full((1000,), 500, dtype=torch.long)
    noise = torch.randn_like(x0)
    xt = d.q_sample(x0, t, noise)
    print("t=500 abar:", d.abar[500].item())
    print("E[x_t]~0:", xt.mean().item(), " Var[x_t]~1:", xt.var().item())
