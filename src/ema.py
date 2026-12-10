"""指数滑动平均（EMA）：训练时维护一份平滑权重用于采样，显著提升生成质量。"""

from __future__ import annotations

import copy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, warmup_steps: int = 2000):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        # 训练初期用较小衰减，避免 EMA 权重被随机初始化拖住
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        if self.num_updates > self.warmup_steps:
            d = self.decay
        # 用 foreach 融合操作，减少 kernel 启动开销（每步都要更新 2000 万参数）
        ema_params = list(self.ema_model.parameters())
        src_params = [p.detach() for p in model.parameters()]
        torch._foreach_mul_(ema_params, d)
        torch._foreach_add_(ema_params, src_params, alpha=1.0 - d)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)

    def state_dict(self):
        return {"ema_model": self.ema_model.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, sd):
        self.ema_model.load_state_dict(sd["ema_model"])
        self.num_updates = sd.get("num_updates", 0)
