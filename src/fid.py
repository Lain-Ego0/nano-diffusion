"""FID（Fréchet Inception Distance）实现。

遵循 pytorch-fid 的约定：Inception-V3 预训练权重（torchvision，与 pytorch-fid
使用的 inception_v3_google-1a9a5a14 相同），输入从 [-1,1] 映射回 [0,1]，
双线性插值到 299x299，不做 ImageNet 均值方差归一化，取 avgpool 后的 2048 维特征。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import Inception_V3_Weights, inception_v3


class InceptionFeatureExtractor(torch.nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        self.model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        self.model.fc = torch.nn.Identity()  # 只取全局池化后的 2048 维特征
        self.model.eval()
        self.model.to(device)
        self.device = device
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images 取值范围 [-1,1]，返回 (N,2048)。"""
        x = (images.clamp(-1, 1) + 1.0) / 2.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        feats = self.model(x)
        if feats.ndim > 2:
            feats = feats.flatten(1)
        return feats


def _sqrtm(sigma: np.ndarray) -> np.ndarray:
    """矩阵平方根。

    注意：FID 需要 (Σ1 Σ2)^{1/2}，而两个对称半正定矩阵的乘积一般不对称，
    不能用 eigh（只读下三角）近似，否则会得到复特征值、FID 甚至为负。
    这里使用 scipy.linalg.sqrtm，失败时回退到 eigh 的特征值裁剪版本。
    """
    try:
        from scipy.linalg import sqrtm

        covmean = sqrtm(sigma.astype(np.float64))
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        return covmean
    except Exception:  # noqa: BLE001
        vals, vecs = np.linalg.eigh((sigma + sigma.T) / 2.0)
        vals = np.clip(vals, 0, None)
        return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


class FID:
    def __init__(self, device="cuda", batch_size: int = 64):
        self.device = device
        self.batch_size = batch_size
        self.extractor = InceptionFeatureExtractor(device)

    @torch.no_grad()
    def compute_features(self, images: torch.Tensor) -> np.ndarray:
        feats = []
        for i in range(0, images.shape[0], self.batch_size):
            batch = images[i : i + self.batch_size].to(self.device)
            feats.append(self.extractor(batch).cpu().numpy())
        return np.concatenate(feats, axis=0)

    def compute_stats(self, images: torch.Tensor):
        feats = self.compute_features(images)
        mu = feats.mean(axis=0)
        sigma = np.cov(feats, rowvar=False)
        return mu, sigma

    @staticmethod
    def fid_from_stats(mu1, sigma1, mu2, sigma2) -> float:
        diff = mu1 - mu2
        covmean = _sqrtm(sigma1 @ sigma2)
        # 数值误差可能产生极小虚部
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        tr_covmean = np.trace(covmean)
        return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)
