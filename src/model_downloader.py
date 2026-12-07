"""Model weight downloader for UniPose (`L-yiheng/UniPose`, `liuhaotian/llava-v1.6-mistral-7b`,
and Google Drive `pose_vqvae/best_MPJPE.ckpt`).

All three weight sources are ungated and publicly accessible without a Hugging Face token.
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import Optional

UNIPOSE_ADAPTER_REPO = os.environ.get("UNIPOSE_ADAPTER_REPO", "L-yiheng/UniPose")
LLAVA_BASE_REPO = os.environ.get("UNIPOSE_BASE_REPO", "liuhaotian/llava-v1.6-mistral-7b")
POSE_VQVAE_GDRIVE_ID = os.environ.get(
    "UNIPOSE_VQVAE_GDRIVE_ID",
    "1S0khLj-45asaGFqAYYrw_iQ0hniqjL5j",
)
DEFAULT_MODELS_DIR = Path(os.environ.get("UNIPOSE_MODELS_DIR", "/data/models"))
POSE_VQVAE_REL_PATH = Path("pose_vqvae") / "best_MPJPE.ckpt"
MIN_VQVAE_BYTES = 1_000_000  # best_MPJPE.ckpt is ~143 MiB; guard against HTML error pages.


def is_local_cache_only() -> bool:
    return os.environ.get("LOCAL_CACHE", "false").lower() in ("1", "true", "yes")


def get_pose_vqvae_path(models_dir: str | Path = DEFAULT_MODELS_DIR) -> Path:
    return Path(models_dir) / POSE_VQVAE_REL_PATH


def _validate_vqvae_file(path: Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < MIN_VQVAE_BYTES:
        return False
    with open(path, "rb") as f:
        head = f.read(64).lstrip()
    if head.startswith(b"<") or b"<!DOCTYPE" in head or b"<html" in head.lower():
        return False
    return True


def download_pose_vqvae(
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    local_files_only: Optional[bool] = None,
) -> Path:
    """Download `pose_vqvae/best_MPJPE.ckpt` (~143 MiB) from Google Drive into `/data/models/`."""
    if local_files_only is None:
        local_files_only = is_local_cache_only()

    target = get_pose_vqvae_path(models_dir)
    if _validate_vqvae_file(target):
        return target

    if local_files_only:
        raise FileNotFoundError(
            f"PoseVQVAE checkpoint missing at {target} while LOCAL_CACHE=true. "
            "Run './uni-pose-ctl download-models' first."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".ckpt.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    t0 = time.perf_counter()
    print(
        f"[unipose-download] Downloading pose_vqvae/best_MPJPE.ckpt "
        f"(Google Drive ID {POSE_VQVAE_GDRIVE_ID}) -> {target}...",
        flush=True,
    )

    downloaded = False
    try:
        import gdown

        out = gdown.download(id=POSE_VQVAE_GDRIVE_ID, output=str(tmp_path), quiet=False)
        downloaded = out is not None and _validate_vqvae_file(tmp_path)
    except Exception as exc:
        print(f"[unipose-download] gdown attempt failed ({exc}); trying direct usercontent URL...", flush=True)

    if not downloaded:
        url = (
            f"https://drive.usercontent.google.com/download"
            f"?id={POSE_VQVAE_GDRIVE_ID}&export=download&confirm=t"
        )
        urllib.request.urlretrieve(url, str(tmp_path))
        if not _validate_vqvae_file(tmp_path):
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(
                f"Downloaded file for Google Drive ID {POSE_VQVAE_GDRIVE_ID} is invalid or truncated."
            )

    tmp_path.replace(target)
    size_mb = target.stat().st_size / (1024**2)
    print(
        f"[unipose-download] Saved {target} ({size_mb:.1f} MiB) in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return target


def download_unipose_adapter(local_files_only: Optional[bool] = None) -> Path:
    """Download `L-yiheng/UniPose` LoRA adapter + `non_lora_trainables.bin` + tokenizer."""
    from huggingface_hub import snapshot_download

    if local_files_only is None:
        local_files_only = is_local_cache_only()

    t0 = time.perf_counter()
    print(f"[unipose-download] Ensuring Hugging Face adapter {UNIPOSE_ADAPTER_REPO}...", flush=True)
    path = Path(
        snapshot_download(
            repo_id=UNIPOSE_ADAPTER_REPO,
            local_files_only=local_files_only,
        )
    )
    print(f"[unipose-download] Adapter ready at {path} in {time.perf_counter() - t0:.2f}s.", flush=True)
    return path


def download_base_mistral(local_files_only: Optional[bool] = None) -> Path:
    """Download `liuhaotian/llava-v1.6-mistral-7b` safetensors & configs (skips training_args.bin)."""
    from huggingface_hub import snapshot_download

    if local_files_only is None:
        local_files_only = is_local_cache_only()

    t0 = time.perf_counter()
    print(f"[unipose-download] Ensuring base model {LLAVA_BASE_REPO} (safetensors/configs)...", flush=True)
    path = Path(
        snapshot_download(
            repo_id=LLAVA_BASE_REPO,
            allow_patterns=["*.safetensors", "*.json", "tokenizer.model"],
            ignore_patterns=["*.bin", "*.h5", "*.msgpack"],
            local_files_only=local_files_only,
        )
    )
    print(f"[unipose-download] Base model ready at {path} in {time.perf_counter() - t0:.2f}s.", flush=True)
    return path


def download_all_models(
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    local_files_only: Optional[bool] = None,
) -> dict[str, Path]:
    """Download all required text-to-pose / pose-edit weights (skips CLIP & TokenHMR vision models)."""
    vqvae_path = download_pose_vqvae(models_dir=models_dir, local_files_only=local_files_only)
    adapter_dir = download_unipose_adapter(local_files_only=local_files_only)
    base_dir = download_base_mistral(local_files_only=local_files_only)
    return {
        "pose_vqvae": vqvae_path,
        "adapter_dir": adapter_dir,
        "base_dir": base_dir,
    }


if __name__ == "__main__":
    download_all_models(local_files_only=False)
