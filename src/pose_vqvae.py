"""Vendored pure-PyTorch PoseVQVAE matching `VIPL-VISMOD/UniPose`'s `best_MPJPE.ckpt`.

Architecture (22-joint SMPL-H body, 2048 codes, code_dim=256, 80 tokens/pose):
  - `TokenHMREncoder` (`input_dim=6, hidden_dim=512, output_dim=256, num_joints=22, upsample_step=2, downsample_step=1`)
  - `TokenHMRDecoder` (`input_dim=256, hidden_dim=512, output_dim=6, num_joints=22, upsample_step=2, downsample_step=1`)
  - `QuantizeEMAReset` (`nb_code=2048, code_dim=256, mu=0.99`)

Differences from upstream `posegpt/models/pose_vqvae.py`:
  - Removes gated `BodyModel('cache/smpl_models/smplh/SMPLH_NEUTRAL.npz')` (unused by `encode`/`decode`).
  - Removes hardcoded `.cuda()` calls so CPU, CUDA, and Intel XPU all work natively.
  - Always executes PyTorch3D row-major `rotation_6d_to_matrix` in `torch.float32` (since
    `torch.cross` is unsupported in `bfloat16` on CUDA/XPU).
  - Preserves exact `state_dict` parameter and buffer names for 100% compatibility with
    `pose_vqvae/best_MPJPE.ckpt`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def torch_rotation_6d_to_matrix(d6: Tensor) -> Tensor:
    """PyTorch3D row-major 6D rotation `(..., 6)` -> `(..., 3, 3)` SO(3) matrix in float32."""
    d6_f32 = d6.to(torch.float32)
    a1, a2 = d6_f32[..., :3], d6_f32[..., 3:]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def torch_matrix_to_rotation_6d(matrix: Tensor) -> Tensor:
    """PyTorch3D row-major `(..., 3, 3)` SO(3) matrix -> `(..., 6)` (drops the last row)."""
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


class _Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class ResConv1DBlock(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_state: int,
        dilation: int = 1,
        activation: str = "silu",
        norm: Optional[str] = None,
    ) -> None:
        super().__init__()
        padding = dilation
        self.norm = norm
        if norm == "LN":
            self.norm1: nn.Module = nn.LayerNorm(n_in)
            self.norm2: nn.Module = nn.LayerNorm(n_in)
        elif norm == "GN":
            self.norm1 = nn.GroupNorm(num_groups=32, num_channels=n_in, eps=1e-6, affine=True)
            self.norm2 = nn.GroupNorm(num_groups=32, num_channels=n_in, eps=1e-6, affine=True)
        elif norm == "BN":
            self.norm1 = nn.BatchNorm1d(num_features=n_in, eps=1e-6, affine=True)
            self.norm2 = nn.BatchNorm1d(num_features=n_in, eps=1e-6, affine=True)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        if activation == "relu":
            self.activation1: nn.Module = nn.ReLU()
            self.activation2: nn.Module = nn.ReLU()
        elif activation == "silu":
            self.activation1 = _Swish()
            self.activation2 = _Swish()
        elif activation == "gelu":
            self.activation1 = nn.GELU()
            self.activation2 = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")

        self.conv1 = nn.Conv1d(n_in, n_state, 3, 1, padding, dilation)
        self.conv2 = nn.Conv1d(n_state, n_in, 1, 1, 0)

    def forward(self, x: Tensor) -> Tensor:
        x_orig = x
        if self.norm == "LN":
            x = self.norm1(x.transpose(-2, -1))
            x = self.activation1(x.transpose(-2, -1))
        else:
            x = self.norm1(x)
            x = self.activation1(x)

        x = self.conv1(x)

        if self.norm == "LN":
            x = self.norm2(x.transpose(-2, -1))
            x = self.activation2(x.transpose(-2, -1))
        else:
            x = self.norm2(x)
            x = self.activation2(x)

        x = self.conv2(x)
        return x + x_orig


class Resnet1D(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_depth: int,
        dilation_growth_rate: int = 1,
        reverse_dilation: bool = True,
        activation: str = "relu",
        norm: Optional[str] = None,
    ) -> None:
        super().__init__()
        blocks = [
            ResConv1DBlock(
                n_in,
                n_in,
                dilation=dilation_growth_rate**depth,
                activation=activation,
                norm=norm,
            )
            for depth in range(n_depth)
        ]
        if reverse_dilation:
            blocks = blocks[::-1]
        self.model = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class TokenHMREncoder(nn.Module):
    """1D Conv + ResNet1D pose encoder mapping `(B, 22, 6)` -> `(B, 256, 80)`."""

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 512,
        output_dim: int = 256,
        upsample_step: int = 2,
        downsample_step: int = 1,
        num_joints: int = 22,
    ) -> None:
        super().__init__()
        encoder_layers: list[nn.Module] = []

        encoder_layers.append(nn.Conv1d(input_dim, hidden_dim, 3, 1, 1))
        encoder_layers.append(nn.ReLU())

        # Make initial token count a multiple of 10 (for num_joints=22 -> 40)
        encoder_layers.append(nn.Upsample(((num_joints * 2) // 10) * 10))
        encoder_layers.append(nn.Conv1d(hidden_dim, hidden_dim, 3, 1, 1))
        encoder_layers.append(nn.ReLU())

        for _ in range(upsample_step):  # 40 -> 80 -> 160
            encoder_layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
            encoder_layers.append(nn.Conv1d(hidden_dim, hidden_dim, 3, 1, 1))
            encoder_layers.append(nn.ReLU())

        for _ in range(downsample_step):  # 160 -> 80
            encoder_layers.append(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1))
            encoder_layers.append(
                Resnet1D(hidden_dim, n_depth=2, dilation_growth_rate=3, activation="relu", norm=None)
            )

        encoder_layers.append(nn.Conv1d(hidden_dim, output_dim, 3, 1, 1))
        self.encoder = nn.Sequential(*encoder_layers)

    def preprocess(self, x: Tensor) -> Tensor:
        # (B, num_joints, 6) -> (B, 6, num_joints)
        return x.permute(0, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.encoder(self.preprocess(x))


class TokenHMRDecoder(nn.Module):
    """1D Conv + ResNet1D pose decoder mapping `(B, 256, 80)` -> `(B, 22, 6)`."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 512,
        output_dim: int = 6,
        upsample_step: int = 2,
        downsample_step: int = 1,
        num_joints: int = 22,
    ) -> None:
        super().__init__()
        num_tokens = (((num_joints * 2) // 10) * 10) * (2**upsample_step) / (2**downsample_step)
        decoder_layers: list[nn.Module] = []

        decoder_layers.append(nn.Conv1d(input_dim, hidden_dim, 3, 1, 1))
        decoder_layers.append(nn.ReLU())

        for size in list(np.linspace(num_joints, num_tokens, 4, endpoint=False, dtype=int)[::-1]):
            decoder_layers.append(nn.Upsample(int(size)))
            decoder_layers.append(nn.Conv1d(hidden_dim, hidden_dim, 3, 1, 1))
            decoder_layers.append(nn.ReLU())

        for _ in range(downsample_step):
            decoder_layers.append(
                Resnet1D(
                    hidden_dim,
                    n_depth=2,
                    dilation_growth_rate=3,
                    reverse_dilation=True,
                    activation="relu",
                    norm=None,
                )
            )
            decoder_layers.append(nn.Conv1d(hidden_dim, hidden_dim, 3, 1, 1))

        decoder_layers.append(nn.Conv1d(hidden_dim, output_dim, 3, 1, 1))
        self.decoder = nn.Sequential(*decoder_layers)
        self.token_num = int(num_tokens)

    def postprocess(self, x: Tensor) -> Tensor:
        # (B, 6, num_joints) -> (B, num_joints, 6)
        return x.permute(0, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.postprocess(self.decoder(x))


class QuantizeEMAReset(nn.Module):
    """Device-agnostic EMA codebook quantizer matching upstream `QuantizeEMAReset` buffer layout."""

    def __init__(self, nb_code: int = 2048, code_dim: int = 256, mu: float = 0.99) -> None:
        super().__init__()
        self.nb_code = nb_code
        self.code_dim = code_dim
        self.mu = mu
        self.register_buffer("codebook", torch.zeros(self.nb_code, self.code_dim))

    def preprocess(self, x: Tensor) -> Tensor:
        # (B, C, T) -> (B * T, C)
        x = x.permute(0, 2, 1).contiguous()
        return x.view(-1, x.shape[-1])

    def quantize(self, x: Tensor) -> Tensor:
        # Compute L2 distances in float32 for numerical stability across CPU/CUDA/XPU.
        x_f32 = x.to(torch.float32)
        cb_f32 = self.codebook.to(device=x.device, dtype=torch.float32)
        k_w = cb_f32.t()
        distance = (
            torch.sum(x_f32**2, dim=-1, keepdim=True)
            - 2.0 * torch.matmul(x_f32, k_w)
            + torch.sum(k_w**2, dim=0, keepdim=True)
        )
        _, code_idx = torch.min(distance, dim=-1)
        return code_idx

    def dequantize(self, code_idx: Tensor) -> Tensor:
        return F.embedding(code_idx, self.codebook)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        n, _, t = x.shape
        x_flat = self.preprocess(x)
        code_idx = self.quantize(x_flat)
        x_d = self.dequantize(code_idx)
        x_d = x_d.view(n, t, -1).permute(0, 2, 1).contiguous()
        return x_d, code_idx.view(n, t)


class PoseVQVAE(nn.Module):
    """Pure-PyTorch UniPose 22-joint Pose VQ-VAE (2048 codes, 80 tokens/pose)."""

    def __init__(
        self,
        num_joints: int = 22,
        nb_code: int = 2048,
        code_dim: int = 256,
        hidden_dim: int = 512,
        upsample_step: int = 2,
        downsample_step: int = 1,
        mu: float = 0.99,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.encoder = TokenHMREncoder(
            input_dim=6,
            hidden_dim=hidden_dim,
            output_dim=code_dim,
            upsample_step=upsample_step,
            downsample_step=downsample_step,
            num_joints=num_joints,
        )
        self.decoder = TokenHMRDecoder(
            input_dim=code_dim,
            hidden_dim=hidden_dim,
            output_dim=6,
            upsample_step=upsample_step,
            downsample_step=downsample_step,
            num_joints=num_joints,
        )
        self.quantizer = QuantizeEMAReset(nb_code=nb_code, code_dim=code_dim, mu=mu)
        self.codebook_size = int(self.quantizer.nb_code)
        self.token_num = int(self.decoder.token_num)

    @torch.no_grad()
    def encode(self, body_pose_rotmat: Tensor) -> Tensor:
        """Encode `(B, 22, 3, 3)` (or `(22, 3, 3)`) AMASS rotation matrices -> `(B, 80)` token IDs."""
        if body_pose_rotmat.ndim == 3:
            body_pose_rotmat = body_pose_rotmat.unsqueeze(0)
        if body_pose_rotmat.ndim != 4 or body_pose_rotmat.shape[1:] != (self.num_joints, 3, 3):
            raise ValueError(
                f"Expected body_pose_rotmat shape (B, {self.num_joints}, 3, 3), got {tuple(body_pose_rotmat.shape)}."
            )

        param = next(self.parameters())
        rotmat = body_pose_rotmat.to(device=param.device, dtype=param.dtype)
        body_pose_6d = torch_matrix_to_rotation_6d(rotmat)  # (B, 22, 6)
        bs = body_pose_6d.shape[0]
        x_encoder = self.encoder(body_pose_6d)  # (B, 256, 80)
        x_flat = self.quantizer.preprocess(x_encoder)  # (B * 80, 256)
        code_idx = self.quantizer.quantize(x_flat)  # (B * 80,)
        return code_idx.view(bs, self.token_num).to(torch.long)

    @torch.no_grad()
    def decode(self, code_idx: Tensor) -> Tensor:
        """Decode `(B, 80)` (or `(80,)`) token IDs -> `(B, 22, 3, 3)` float32 AMASS rotation matrices."""
        if code_idx.ndim == 1:
            code_idx = code_idx.unsqueeze(0)
        if code_idx.ndim != 2 or code_idx.shape[1] != self.token_num:
            raise ValueError(
                f"Expected code_idx shape (B, {self.token_num}), got {tuple(code_idx.shape)}."
            )

        param = next(self.parameters())
        idx = code_idx.to(device=param.device, dtype=torch.long).clamp(0, self.codebook_size - 1)
        x_d = self.quantizer.dequantize(idx)  # (B, 80, 256)
        x_d = x_d.permute(0, 2, 1).contiguous()  # (B, 256, 80)
        pred_body_pose_6d = self.decoder(x_d)  # (B, 22, 6)
        return torch_rotation_6d_to_matrix(pred_body_pose_6d)  # float32 (B, 22, 3, 3)

    def forward(self, body_pose_rotmat: Tensor) -> dict[str, Tensor]:
        """Full encode -> quantize -> decode round-trip returning `pred_body_pose_rotmat` & `code_idx`."""
        if body_pose_rotmat.ndim == 3:
            body_pose_rotmat = body_pose_rotmat.unsqueeze(0)
        param = next(self.parameters())
        rotmat = body_pose_rotmat.to(device=param.device, dtype=param.dtype)
        body_pose_6d = torch_matrix_to_rotation_6d(rotmat)
        x_encoder = self.encoder(body_pose_6d)
        x_quantized, code_idx = self.quantizer(x_encoder)
        pred_6d = self.decoder(x_quantized)
        pred_rotmat = torch_rotation_6d_to_matrix(pred_6d)
        return {
            "pred_body_pose_rotmat": pred_rotmat,
            "pred_body_pose_6d": pred_6d.to(torch.float32),
            "code_idx": code_idx.to(torch.long),
        }


def extract_pose_vqvae_state_dict(raw_checkpoint: dict) -> dict[str, Tensor]:
    """Normalize a `best_MPJPE.ckpt` Lightning checkpoint or raw state_dict for `PoseVQVAE`."""
    state_dict = raw_checkpoint.get("state_dict", raw_checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError("Invalid PoseVQVAE checkpoint format: expected dict with state_dict.")

    cleaned: dict[str, Tensor] = {}
    for k, v in state_dict.items():
        key = k[len("model."):] if k.startswith("model.") else k
        if "loss" in key or key.startswith("body_model."):
            continue
        cleaned[key] = v
    return cleaned


def load_pose_vqvae(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> PoseVQVAE:
    """Instantiate `PoseVQVAE` and load weights from `best_MPJPE.ckpt` without SMPL-H model files."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"PoseVQVAE checkpoint not found at {path}. "
            "Run './uni-pose-ctl download-models' to fetch pose_vqvae/best_MPJPE.ckpt."
        )

    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    cleaned_sd = extract_pose_vqvae_state_dict(raw)

    model = PoseVQVAE()
    missing, unexpected = model.load_state_dict(cleaned_sd, strict=False)
    if missing:
        raise RuntimeError(
            f"Missing required PoseVQVAE weights when loading {path}: {missing[:10]}"
        )
    if unexpected:
        # Unexpected non-body_model keys are logged for visibility but non-fatal if benign.
        print(f"[pose_vqvae] Ignored {len(unexpected)} extra checkpoint keys (e.g. {unexpected[:3]}).", flush=True)

    model.to(device=device, dtype=dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model
