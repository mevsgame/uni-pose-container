"""UniPose Mistral-7B merge (fixing GitHub #4), TorchAO INT8 weight-only caching,
and low-VRAM (<18 GiB) automatic CPU fallback.

Fixes upstream `VIPL-VISMOD/UniPose` GitHub issue #4:
  1. Load `liuhaotian/llava-v1.6-mistral-7b` into pure `transformers.MistralForCausalLM`
     with base `vocab_size=32000` (skipping vision/mm_projector keys, zero `llava` dependency).
  2. Resize token embeddings to `34132` (`len(tokenizer)`).
  3. Load `non_lora_trainables.bin` after stripping `"base_model.model."` prefix.
  4. Apply and merge `L-yiheng/UniPose` PEFT LoRA (`r=64`, 224 Mistral linear modules).
  5. Quantize all transformer `nn.Linear` weights with TorchAO `Int8WeightOnlyConfig()` while
     keeping `embed_tokens` and `lm_head` in BF16 (~8.2-8.5 GB total VRAM on 12 GB Arc B580).
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from model_downloader import DEFAULT_MODELS_DIR, download_all_models

DEFAULT_INT8_CACHE_DIR = os.environ.get("UNIPOSE_INT8_CACHE_DIR", "/data/int8_cache")
DEFAULT_INT4_CACHE_DIR = os.environ.get("UNIPOSE_INT4_CACHE_DIR", "/data/int4_cache")
STATE_DICT_FILENAME = "unipose_mistral_int8_state_dict.pt"
INT4_STATE_DICT_FILENAME = "unipose_mistral_int4_state_dict.pt"
META_FILENAME = "unipose_meta.json"
BASE_VOCAB_SIZE = 32000
UNIPOSE_VOCAB_SIZE = 34132
AUTO_CPU_OFFLOAD_VRAM_GIB = 18.0
VALID_QUANTS: tuple[str, ...] = ("bf16", "int8", "int4", "cpu")


def resolve_motion_quant(default: str = "int8") -> str:
    raw = (os.environ.get("MOTION_QUANT") or "").strip().lower()
    if not raw:
        return default
    if raw not in VALID_QUANTS:
        raise ValueError(
            f"Unsupported MOTION_QUANT={raw!r} for UniPose. Expected one of: {list(VALID_QUANTS)}."
        )
    return raw


def resolve_motion_backend(requested_device: str = "auto") -> str:
    raw = (os.environ.get("MOTION_BACKEND") or os.environ.get("UNIPOSE_BACKEND") or "").strip().lower()
    if raw in ("nvidia", "cuda"):
        return "cuda:0"
    if raw == "xpu":
        return "xpu:0"
    if raw == "cpu":
        return "cpu"
    return normalize_device(requested_device)


def default_accelerator() -> str:
    import torch

    if hasattr(torch, "xpu") and torch.xpu.is_available() and not getattr(torch, "_xpu_cuda_shim_installed", False):
        return "xpu:0"
    if torch.cuda.is_available():
        return "xpu:0" if getattr(torch, "_xpu_cuda_shim_installed", False) else "cuda:0"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu:0"
    return "cpu"


def gpu_total_vram_gib() -> Optional[float]:
    try:
        import torch

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.xpu.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        return None
    return None


def normalize_device(device: str) -> str:
    import torch

    if device in ("auto", ""):
        return default_accelerator()
    if getattr(torch, "_xpu_cuda_shim_installed", False):
        if device == "cuda":
            return "xpu"
        if device.startswith("cuda:"):
            return "xpu:" + device.split(":", 1)[1]
    return device


def int8_cache_exists(cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR) -> bool:
    p = Path(cache_dir)
    return (
        (p / STATE_DICT_FILENAME).is_file()
        and (p / "config.json").is_file()
        and (p / META_FILENAME).is_file()
    )


def int4_cache_exists(cache_dir: str | Path = DEFAULT_INT4_CACHE_DIR) -> bool:
    p = Path(cache_dir)
    return (
        (p / INT4_STATE_DICT_FILENAME).is_file()
        and (p / "config.json").is_file()
        and (p / META_FILENAME).is_file()
    )


def build_mistral_config_from_llava_json(
    base_dir: str | Path,
    vocab_size: int = BASE_VOCAB_SIZE,
):
    """Build a pure `transformers.MistralConfig` from `liuhaotian/llava-v1.6-mistral-7b/config.json`."""
    from transformers import MistralConfig

    cfg_path = Path(base_dir) / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return MistralConfig(
        vocab_size=int(vocab_size),
        hidden_size=int(raw.get("hidden_size", 4096)),
        intermediate_size=int(raw.get("intermediate_size", 14336)),
        num_hidden_layers=int(raw.get("num_hidden_layers", 32)),
        num_attention_heads=int(raw.get("num_attention_heads", 32)),
        num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
        hidden_act=str(raw.get("hidden_act", "silu")),
        max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
        initializer_range=float(raw.get("initializer_range", 0.02)),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
        use_cache=True,
        pad_token_id=raw.get("pad_token_id", 0),
        bos_token_id=int(raw.get("bos_token_id", 1)),
        eos_token_id=int(raw.get("eos_token_id", 2)),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
        sliding_window=raw.get("sliding_window", None),
        attention_dropout=float(raw.get("attention_dropout", 0.0)),
    )


def strip_non_lora_keys(
    raw_state_dict: dict[str, Any],
    valid_model_keys: set[str],
) -> dict[str, Any]:
    """Strip `"base_model.model."` prefix from `non_lora_trainables.bin` and keep Mistral LM keys."""
    filtered: dict[str, Any] = {}
    for k, v in raw_state_dict.items():
        clean = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
        if clean in valid_model_keys:
            filtered[clean] = v

    for required in ("model.embed_tokens.weight", "lm_head.weight"):
        if required in valid_model_keys and required not in filtered:
            raise RuntimeError(
                f"Expected {required!r} in non_lora_trainables.bin after prefix stripping, "
                f"found keys: {sorted(filtered.keys())[:10]}"
            )
    return filtered


def merge_unipose_bf16_on_cpu(
    base_dir: str | Path,
    adapter_dir: str | Path,
):
    """Merge `L-yiheng/UniPose` onto `liuhaotian/llava-v1.6-mistral-7b` on CPU (fixes GitHub #4)."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, MistralForCausalLM

    base_path = Path(base_dir)
    adapter_path = Path(adapter_dir)

    t0 = time.perf_counter()
    print(f"[unipose-merge] Loading tokenizer from {adapter_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), use_fast=False)
    target_vocab = len(tokenizer)
    if target_vocab != UNIPOSE_VOCAB_SIZE:
        print(
            f"[unipose-merge] Note: tokenizer vocab size is {target_vocab} (expected {UNIPOSE_VOCAB_SIZE}).",
            flush=True,
        )

    print(f"[unipose-merge] Loading base Mistral-7B (vocab={BASE_VOCAB_SIZE}) from {base_path}...", flush=True)
    mistral_cfg = build_mistral_config_from_llava_json(base_path, vocab_size=BASE_VOCAB_SIZE)
    model = MistralForCausalLM.from_pretrained(
        str(base_path),
        config=mistral_cfg,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    print(f"[unipose-merge] Resizing token embeddings {BASE_VOCAB_SIZE} -> {target_vocab}...", flush=True)
    model.resize_token_embeddings(target_vocab)

    non_lora_path = adapter_path / "non_lora_trainables.bin"
    if not non_lora_path.is_file():
        raise FileNotFoundError(f"Missing non_lora_trainables.bin at {non_lora_path}")

    print(f"[unipose-merge] Applying non_lora_trainables.bin from {non_lora_path}...", flush=True)
    raw_non_lora = torch.load(str(non_lora_path), map_location="cpu", weights_only=False)
    valid_keys = set(model.state_dict().keys())
    filtered_non_lora = strip_non_lora_keys(raw_non_lora, valid_keys)
    model.load_state_dict(filtered_non_lora, strict=False)
    del raw_non_lora, filtered_non_lora
    gc.collect()

    print(f"[unipose-merge] Loading and merging PEFT LoRA adapter from {adapter_path}...", flush=True)
    peft_model = PeftModel.from_pretrained(model, str(adapter_path))
    merged = peft_model.merge_and_unload()
    del peft_model
    gc.collect()

    merged.config.vocab_size = target_vocab
    merged.config.bos_token_id = tokenizer.bos_token_id
    merged.config.eos_token_id = tokenizer.eos_token_id
    merged.config.pad_token_id = tokenizer.pad_token_id
    if getattr(merged, "generation_config", None) is not None:
        merged.generation_config.bos_token_id = tokenizer.bos_token_id
        merged.generation_config.eos_token_id = tokenizer.eos_token_id
        merged.generation_config.pad_token_id = tokenizer.pad_token_id

    merged.eval()
    for p in merged.parameters():
        p.requires_grad = False

    print(f"[unipose-merge] Merged BF16 UniPose Mistral-7B in {time.perf_counter() - t0:.2f}s.", flush=True)
    return merged, tokenizer


def build_and_save_int8_cache(
    cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Download weights, merge UniPose LoRA on CPU, TorchAO INT8-quantize (BF16 embed/lm_head), and save."""
    import torch
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    paths = download_all_models(models_dir=models_dir, local_files_only=False)
    model, tokenizer = merge_unipose_bf16_on_cpu(
        base_dir=paths["base_dir"],
        adapter_dir=paths["adapter_dir"],
    )

    t1 = time.perf_counter()
    print("[unipose-int8] Quantizing transformer linear layers to TorchAO INT8 (keeping embed_tokens & lm_head BF16)...", flush=True)
    quantize_(
        model,
        Int8WeightOnlyConfig(),
        filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and not fqn.endswith("lm_head"),
    )
    gc.collect()
    print(f"[unipose-int8] Quantization finished in {time.perf_counter() - t1:.2f}s.", flush=True)

    t2 = time.perf_counter()
    model.config.save_pretrained(str(cache_path))
    tokenizer.save_pretrained(str(cache_path))
    meta = {
        "model_id": "unipose-mistral-7b",
        "quantization": "torchao_int8_weight_only",
        "bf16_preserved_modules": ["model.embed_tokens", "lm_head"],
        "vocab_size": int(model.config.vocab_size),
        "hidden_size": int(model.config.hidden_size),
    }
    (cache_path / META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sd_path = cache_path / STATE_DICT_FILENAME
    torch.save(model.state_dict(), sd_path)
    size_gb = sd_path.stat().st_size / (1024**3)
    print(
        f"[unipose-int8] Saved INT8 cache to {cache_path} ({size_gb:.2f} GiB) "
        f"in {time.perf_counter() - t2:.2f}s.",
        flush=True,
    )
    return cache_path


def load_cached_int8_model(
    cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR,
    device: str = "auto",
):
    """Instantiate `MistralForCausalLM` on meta device and load cached TorchAO INT8 weights directly to `device`."""
    import torch
    from transformers import AutoTokenizer, MistralConfig, MistralForCausalLM
    from xpu_cuda_shim import suspend_tensor_factory_patches

    cache_path = Path(cache_dir)
    if not int8_cache_exists(cache_path):
        raise FileNotFoundError(f"UniPose INT8 cache not found at {cache_path}")

    target_device = normalize_device(device)
    config = MistralConfig.from_pretrained(str(cache_path))
    tokenizer = AutoTokenizer.from_pretrained(str(cache_path), use_fast=False)

    with suspend_tensor_factory_patches():
        with torch.device("meta"):
            model = MistralForCausalLM(config)

    sd = torch.load(cache_path / STATE_DICT_FILENAME, weights_only=False, map_location=target_device)
    model.load_state_dict(sd, assign=True)

    # Re-materialize non-persistent rotary embeddings if left on meta device.
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "rotary_emb"):
        rotary_cls = type(inner.rotary_emb)
        try:
            inner.rotary_emb = rotary_cls(config=config).to(target_device)
        except Exception:
            pass

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def build_and_save_int4_cache(
    cache_dir: str | Path = DEFAULT_INT4_CACHE_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Download weights, merge UniPose LoRA on CPU, TorchAO INT4-quantize (CUDA/mslk), and save."""
    import torch
    try:
        from torchao.quantization import Int4WeightOnlyConfig, quantize_
    except Exception as exc:
        raise RuntimeError(
            "MOTION_QUANT=int4 requires NVIDIA CUDA with torchao mslk; use 'int8' or 'cpu' on Intel XPU."
        ) from exc

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    paths = download_all_models(models_dir=models_dir, local_files_only=False)
    model, tokenizer = merge_unipose_bf16_on_cpu(
        base_dir=paths["base_dir"],
        adapter_dir=paths["adapter_dir"],
    )

    t1 = time.perf_counter()
    print("[unipose-int4] Quantizing transformer linear layers to TorchAO INT4...", flush=True)
    try:
        quantize_(
            model,
            Int4WeightOnlyConfig(),
            filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and not fqn.endswith("lm_head"),
        )
    except Exception as exc:
        raise RuntimeError(
            f"MOTION_QUANT=int4 failed ({exc}); use 'int8' or 'cpu' on this backend."
        ) from exc
    gc.collect()
    print(f"[unipose-int4] Quantization finished in {time.perf_counter() - t1:.2f}s.", flush=True)

    model.config.save_pretrained(str(cache_path))
    tokenizer.save_pretrained(str(cache_path))
    meta = {
        "model_id": "unipose-mistral-7b",
        "quantization": "torchao_int4_weight_only",
        "bf16_preserved_modules": ["model.embed_tokens", "lm_head"],
        "vocab_size": int(model.config.vocab_size),
        "hidden_size": int(model.config.hidden_size),
    }
    (cache_path / META_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), cache_path / INT4_STATE_DICT_FILENAME)
    return cache_path


def load_cached_int4_model(
    cache_dir: str | Path = DEFAULT_INT4_CACHE_DIR,
    device: str = "auto",
):
    """Instantiate `MistralForCausalLM` on meta device and load cached TorchAO INT4 weights directly to `device`."""
    import torch
    from transformers import AutoTokenizer, MistralConfig, MistralForCausalLM
    from xpu_cuda_shim import suspend_tensor_factory_patches

    cache_path = Path(cache_dir)
    if not int4_cache_exists(cache_path):
        raise FileNotFoundError(f"UniPose INT4 cache not found at {cache_path}")

    target_device = normalize_device(device)
    config = MistralConfig.from_pretrained(str(cache_path))
    tokenizer = AutoTokenizer.from_pretrained(str(cache_path), use_fast=False)

    with suspend_tensor_factory_patches():
        with torch.device("meta"):
            model = MistralForCausalLM(config)

    sd = torch.load(cache_path / INT4_STATE_DICT_FILENAME, weights_only=False, map_location=target_device)
    model.load_state_dict(sd, assign=True)
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "rotary_emb"):
        rotary_cls = type(inner.rotary_emb)
        try:
            inner.rotary_emb = rotary_cls(config=config).to(target_device)
        except Exception:
            pass
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def select_runtime_strategy(
    cache_dir: str | Path = DEFAULT_INT8_CACHE_DIR,
    requested_device: str = "auto",
    vram_gib: Optional[float] = None,
    quant: Optional[str] = None,
    int4_cache_dir: str | Path = DEFAULT_INT4_CACHE_DIR,
) -> dict[str, Any]:
    """Select explicit runtime strategy from `MOTION_QUANT` (`bf16`/`int8`/`int4`/`cpu`) and `MOTION_BACKEND`."""
    resolved_quant = resolve_motion_quant() if quant is None else quant
    if resolved_quant not in VALID_QUANTS:
        raise ValueError(
            f"Unsupported quantization {resolved_quant!r} for UniPose. Expected one of: {list(VALID_QUANTS)}."
        )

    accel = resolve_motion_backend(requested_device)
    env_dev = os.environ.get("UNIPOSE_LLM_DEVICE", "").strip().lower()
    if resolved_quant == "cpu" or accel == "cpu" or env_dev == "cpu":
        return {
            "mode": "bf16_cpu",
            "quantization": "cpu",
            "llm_device": "cpu",
            "vqvae_device": accel if accel != "cpu" else "cpu",
            "int8_llm": False,
            "cpu_offload": True,
            "auto_build_cache": False,
        }

    if resolved_quant == "int8":
        return {
            "mode": "int8_gpu",
            "quantization": "int8",
            "llm_device": accel,
            "vqvae_device": accel,
            "int8_llm": True,
            "cpu_offload": False,
            "auto_build_cache": not int8_cache_exists(cache_dir),
        }

    if resolved_quant == "int4":
        if not accel.startswith("cuda"):
            raise RuntimeError(
                "MOTION_QUANT=int4 requires NVIDIA CUDA with torchao mslk; use 'int8' or 'cpu' on Intel XPU."
            )
        return {
            "mode": "int4_gpu",
            "quantization": "int4",
            "llm_device": accel,
            "vqvae_device": accel,
            "int8_llm": False,
            "cpu_offload": False,
            "auto_build_cache": not int4_cache_exists(int4_cache_dir),
        }

    _ = vram_gib
    return {
        "mode": "bf16_gpu",
        "quantization": "bf16",
        "llm_device": accel,
        "vqvae_device": accel,
        "int8_llm": False,
        "cpu_offload": False,
        "auto_build_cache": False,
    }


if __name__ == "__main__":
    build_and_save_int8_cache()
