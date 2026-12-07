"""Modern `transformers.MistralForCausalLM` inference engine for UniPose (text-to-pose & pose-edit).

Implements UniPose's exact 80-token bidirectional-mask parallel pose decoding loop directly on
`transformers.MistralForCausalLM` — without `llava`, `transformers==4.37.2`, or gated SMPL-H files:
  1. Format `mistral_instruct` prompt (`[INST] ... [/INST]`).
  2. Autoregressively decode until `<pose_id_2048>` (token ID 34048) is emitted.
  3. Append the 80 learned `<pose_query_0..79>` embeddings (`embed_tokens.weight[-80:]`).
  4. Execute a single forward pass with a 4D additive float attention mask that is causal on the
     prefix + `<pose_id_2048>` and unmasked (bidirectional) across the 80x80 pose-query block.
  5. Slice logits at `[:, -80:, 32000:34048]` and run greedy argmax (`temperature == 0`) or seeded
     `temperature` / `top_p` / `top_k` sampling to obtain 80 VQ codebook indices in `[0, 2048)`.
  6. Decode via `PoseVQVAE.decode()` -> `(1, 22, 3, 3)` AMASS rotations -> `Rx(-90 deg)` bridge ->
     canonical 1-frame `float32` SMPL-H pose (`+Y` up, `+Z` forward, right-handed meters).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from int8_model import (
    DEFAULT_INT4_CACHE_DIR,
    DEFAULT_INT8_CACHE_DIR,
    build_and_save_int4_cache,
    build_and_save_int8_cache,
    load_cached_int4_model,
    load_cached_int8_model,
    merge_unipose_bf16_on_cpu,
    resolve_motion_quant,
    select_runtime_strategy,
)
from model_downloader import DEFAULT_MODELS_DIR, download_all_models, download_pose_vqvae
from pose_vqvae import PoseVQVAE, load_pose_vqvae
from smplh_skeleton import (
    HandPoseMode,
    SkeletonMode,
    canonical_to_amass_rot_mats,
    canonicalize_unipose_sample,
    get_skeleton_spec,
)

DEFAULT_MODEL = "unipose-mistral-7b"
AVAILABLE_MODELS: tuple[str, ...] = ("unipose-mistral-7b",)

POSE_CODEBOOK_OFFSET = 32000
POSE_CODEBOOK_SIZE = 2048
POSE_BEGIN_TOKEN_ID = POSE_CODEBOOK_OFFSET + POSE_CODEBOOK_SIZE  # 34048 (<pose_id_2048>)
POSE_END_TOKEN_ID = POSE_BEGIN_TOKEN_ID + 1                      # 34049 (<pose_id_2049>)
POSE_QUERY_START_ID = 34052                                      # <pose_query_0> .. <pose_query_79>
NUM_POSE_TOKENS = 80
UNIPOSE_VOCAB_SIZE = 34132

TEXT_TO_POSE_TEMPLATE = "Could you generate the SMPL pose from the description: {prompt}?"
POSE_EDIT_TEMPLATE = "Adjust the SMPL pose {pose} according to the following description: {prompt}."


def format_pose_tokens_string(
    code_indices: Sequence[int] | np.ndarray | torch.Tensor,
    codebook_size: int = POSE_CODEBOOK_SIZE,
) -> str:
    """Format 80 codebook indices `[0..2047]` as `<pose_id_2048><pose_id_i0>...<pose_id_2049>`."""
    if isinstance(code_indices, torch.Tensor):
        flat = code_indices.detach().cpu().reshape(-1).tolist()
    elif isinstance(code_indices, np.ndarray):
        flat = code_indices.reshape(-1).tolist()
    else:
        flat = list(code_indices)
    mid = "".join(f"<pose_id_{int(idx)}>" for idx in flat)
    return f"<pose_id_{codebook_size}>{mid}<pose_id_{codebook_size + 1}>"


def build_text_to_pose_prompt(prompt: str) -> str:
    """Wrap a user text prompt in UniPose's finetuned `mistral_instruct` text2pose template."""
    cleaned = prompt.strip()
    user_msg = TEXT_TO_POSE_TEMPLATE.format(prompt=cleaned)
    return f"[INST] {user_msg} [/INST]"


def build_pose_edit_prompt(
    prompt: str,
    code_indices: Sequence[int] | np.ndarray | torch.Tensor,
) -> str:
    """Wrap source pose tokens + edit instruction in UniPose's finetuned `pose_edit` template."""
    cleaned = prompt.strip()
    pose_str = format_pose_tokens_string(code_indices)
    user_msg = POSE_EDIT_TEMPLATE.format(pose=pose_str, prompt=cleaned)
    return f"[INST] {user_msg} [/INST]"


def build_bidirectional_pose_mask(
    prefix_len: int,
    num_pose_tokens: int = NUM_POSE_TOKENS,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Build `(1, 1, total_len, total_len)` additive float mask matching `PoseGPTFullMask`.

    Layout along sequence length (`total_len = prefix_len + 1 + num_pose_tokens`):
      - `0 .. prefix_len - 1`: prompt + any generated prefix tokens (strictly causal)
      - `prefix_len`: `<pose_id_2048>` pose-begin token (strictly causal; does NOT see queries)
      - `prefix_len + 1 .. total_len - 1`: 80 `<pose_query_0..79>` embeddings (attend to all
        `0 .. prefix_len` AND bidirectionally across the entire `80 x 80` query block).
    """
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}.")
    if num_pose_tokens < 1:
        raise ValueError(f"num_pose_tokens must be >= 1, got {num_pose_tokens}.")

    total_len = prefix_len + 1 + num_pose_tokens
    min_val = torch.finfo(dtype).min
    mask = torch.full((total_len, total_len), min_val, dtype=dtype, device=device)
    # Lower-triangular causal region (0.0 = allowed to attend)
    causal = torch.tril(torch.ones((total_len, total_len), dtype=torch.bool, device=device))
    mask.masked_fill_(causal, 0.0)
    # Unmask the 80x80 bidirectional pose-query block at the bottom-right corner
    q_start = prefix_len + 1
    mask[q_start:, q_start:] = 0.0
    return mask.unsqueeze(0).unsqueeze(0)


def sample_pose_code_indices(
    pose_logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Select codebook indices in `[0, C)` from pose logits `(B, 80, C)`.

    - `temperature <= 0.0`: deterministic greedy argmax.
    - `temperature > 0.0`: seeded `temperature` / `top_k` / `top_p` multinomial sampling
      computed in float32 on CPU for cross-backend (CPU/CUDA/XPU) seed reproducibility.
    """
    if pose_logits.ndim != 3:
        raise ValueError(f"Expected pose_logits shape (B, T, C), got {tuple(pose_logits.shape)}.")

    logits = pose_logits.detach().to(device="cpu", dtype=torch.float32)
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1).to(torch.long)

    logits = logits / float(temperature)
    vocab = logits.shape[-1]

    if top_k is not None and int(top_k) > 0 and int(top_k) < vocab:
        k = int(top_k)
        kth_vals = torch.topk(logits, k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth_vals, float("-inf"))

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > float(top_p)
        # Shift right so the first token pushing cumulative prob >= top_p is always kept
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove_mask = torch.zeros_like(sorted_remove).scatter(-1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove_mask, float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    # Guard against NaN/all-zero rows
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    row_sums = probs.sum(dim=-1, keepdim=True)
    probs = torch.where(row_sums > 0.0, probs / torch.clamp(row_sums, min=1e-12), torch.full_like(probs, 1.0 / vocab))

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)

    bs, num_tok, _ = probs.shape
    sampled = torch.multinomial(probs.reshape(-1, vocab), num_samples=1, generator=gen)
    return sampled.view(bs, num_tok).to(torch.long)


class UniPoseEngine:
    """Self-contained UniPose text-to-pose and pose-edit engine."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        skeleton_mode: Optional[SkeletonMode] = None,
        hand_pose_mode: Optional[HandPoseMode] = None,
        cache_dir: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
        llm: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        pose_vqvae: Optional[PoseVQVAE] = None,
        device: str = "auto",
    ) -> None:
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(f"Unsupported model {model_name!r}. Available: {list(AVAILABLE_MODELS)}")

        self.model_id = model_name
        resolved_skeleton = skeleton_mode or os.environ.get("UNIPOSE_SKELETON") or "smplh_22"
        resolved_hand = hand_pose_mode or os.environ.get("UNIPOSE_HAND_POSE_MODE") or "identity"
        self.skeleton = get_skeleton_spec(resolved_skeleton)  # type: ignore[arg-type]
        self.hand_pose_mode: HandPoseMode = resolved_hand  # type: ignore[assignment]
        self.cache_dir = Path(cache_dir or DEFAULT_INT8_CACHE_DIR)
        self.models_dir = Path(models_dir or DEFAULT_MODELS_DIR)
        self.requested_device = device

        self.llm: Optional[Any] = llm
        self.tokenizer: Optional[Any] = tokenizer
        self.pose_vqvae: Optional[PoseVQVAE] = pose_vqvae

        self.int8_llm: bool = False
        self.quantization: str = resolve_motion_quant()
        self.llm_device: str = "cpu"
        self.vqvae_device: str = "cpu"
        self.device: str = "cpu"
        self.backend: str = "cpu"
        self.gpu_name: str = "CPU"

        if self.llm is not None and self.pose_vqvae is not None:
            self._sync_device_metadata()

    @property
    def is_loaded(self) -> bool:
        return self.llm is not None and self.tokenizer is not None and self.pose_vqvae is not None

    def _sync_device_metadata(self) -> None:
        try:
            llm_dev = str(next(self.llm.parameters()).device)
        except Exception:
            llm_dev = "cpu"
        try:
            vq_dev = str(next(self.pose_vqvae.parameters()).device)
        except Exception:
            vq_dev = "cpu"

        self.llm_device = llm_dev
        self.vqvae_device = vq_dev
        primary = llm_dev if not llm_dev.startswith("cpu") else vq_dev
        self.device = primary
        if primary.startswith("xpu"):
            self.backend = "xpu"
            self.gpu_name = self._detect_gpu_name("xpu")
        elif primary.startswith("cuda"):
            self.backend = "cuda"
            self.gpu_name = self._detect_gpu_name("cuda")
        else:
            self.backend = "cpu"
            self.gpu_name = "CPU"

    @staticmethod
    def _detect_gpu_name(backend: str) -> str:
        try:
            if backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                return str(torch.xpu.get_device_name(0))
            if backend == "cuda" and torch.cuda.is_available():
                return str(torch.cuda.get_device_name(0))
        except Exception:
            pass
        return backend.upper()

    def load(self, status_cb: Optional[Callable[[str, str], None]] = None) -> None:
        """Install XPU shim if needed, load Mistral LLM (INT8/INT4 cache or BF16), and load PoseVQVAE."""
        if self.is_loaded:
            return

        def _report(stage: str, message: str) -> None:
            if status_cb is not None:
                status_cb(stage, message)

        from xpu_cuda_shim import install_xpu_cuda_shim

        install_xpu_cuda_shim()
        strategy = select_runtime_strategy(
            cache_dir=self.cache_dir,
            requested_device=self.requested_device,
            quant=self.quantization,
        )
        self.int8_llm = bool(strategy["int8_llm"])
        self.quantization = str(strategy["quantization"])
        self.llm_device = str(strategy["llm_device"])
        self.vqvae_device = str(strategy["vqvae_device"])

        if strategy["mode"] in ("int8_gpu", "int8_cpu"):
            _report("downloading", "Downloading UniPose weights (PoseVQVAE, adapter, Mistral-7B)...")
            vqvae_path = download_pose_vqvae(models_dir=self.models_dir)
            if strategy.get("auto_build_cache"):
                _report("quantizing", "Building TorchAO INT8 cache on CPU (one-time)...")
                build_and_save_int8_cache(cache_dir=self.cache_dir, models_dir=self.models_dir)
            _report("loading_model", f"Loading INT8 Mistral-7B and PoseVQVAE onto {self.llm_device}...")
            self.llm, self.tokenizer = load_cached_int8_model(
                cache_dir=self.cache_dir,
                device=self.llm_device,
            )
        elif strategy["mode"] == "int4_gpu":
            int4_dir = Path(DEFAULT_INT4_CACHE_DIR)
            _report("downloading", "Downloading UniPose weights (PoseVQVAE, adapter, Mistral-7B)...")
            vqvae_path = download_pose_vqvae(models_dir=self.models_dir)
            if strategy.get("auto_build_cache"):
                _report("quantizing", "Building TorchAO INT4 cache on CPU (one-time)...")
                build_and_save_int4_cache(cache_dir=int4_dir, models_dir=self.models_dir)
            _report("loading_model", f"Loading INT4 Mistral-7B and PoseVQVAE onto {self.llm_device}...")
            self.llm, self.tokenizer = load_cached_int4_model(
                cache_dir=int4_dir,
                device=self.llm_device,
            )
        else:
            _report("downloading", "Downloading UniPose weights (PoseVQVAE, adapter, Mistral-7B)...")
            paths = download_all_models(models_dir=self.models_dir)
            vqvae_path = paths["pose_vqvae"]
            _report("loading_model", f"Merging and loading BF16 Mistral-7B onto {self.llm_device}...")
            self.llm, self.tokenizer = merge_unipose_bf16_on_cpu(
                base_dir=paths["base_dir"],
                adapter_dir=paths["adapter_dir"],
            )
            if self.llm_device != "cpu":
                self.llm.to(self.llm_device)

        _report("loading_model", f"Loading PoseVQVAE onto {self.vqvae_device}...")
        self.pose_vqvae = load_pose_vqvae(
            ckpt_path=vqvae_path,
            device=self.vqvae_device,
            dtype=torch.float32,
        )
        self._sync_device_metadata()
        _report("ready", "Ready")

    def vram_stats(self) -> tuple[float, float, str]:
        """Return `(allocated_mb, total_mb, gpu_name)`."""
        try:
            if self.backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                alloc = torch.xpu.memory_allocated(0) / (1024**2)
                total = torch.xpu.get_device_properties(0).total_memory / (1024**2)
                return float(alloc), float(total), self.gpu_name
            if self.backend == "cuda" and torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated(0) / (1024**2)
                total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
                return float(alloc), float(total), self.gpu_name
        except Exception:
            pass
        return 0.0, 0.0, self.gpu_name

    def _embed_tokens_module(self):
        if hasattr(self.llm, "get_input_embeddings"):
            return self.llm.get_input_embeddings()
        return self.llm.model.embed_tokens

    @torch.no_grad()
    def _generate_pose_codes_single(
        self,
        prompt_text: str,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 0,
        seed: Optional[int] = None,
        max_prefix_tokens: int = 32,
    ) -> torch.Tensor:
        """Run prefix decoding until `<pose_id_2048>` then single-pass 80-token bidirectional decode."""
        assert self.llm is not None and self.tokenizer is not None

        embed_tokens = self._embed_tokens_module()
        llm_dev = embed_tokens.weight.device
        embed_dtype = embed_tokens.weight.dtype

        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device=llm_dev, dtype=torch.long)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        eos_token_id = getattr(self.tokenizer, "eos_token_id", 2)
        prefix_ids = input_ids
        found_pose_begin = False

        # Autoregressively decode until `<pose_id_2048>` is emitted (typically step 0).
        past_key_values = None
        cur_input = prefix_ids
        for _ in range(max_prefix_tokens):
            out = self.llm(
                input_ids=cur_input,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            next_logits = out.logits[:, -1, :]
            next_tok = int(torch.argmax(next_logits, dim=-1).item())
            past_key_values = getattr(out, "past_key_values", None)

            if next_tok == POSE_BEGIN_TOKEN_ID:
                found_pose_begin = True
                break
            if eos_token_id is not None and next_tok == int(eos_token_id):
                break

            tok_tensor = torch.tensor([[next_tok]], device=llm_dev, dtype=torch.long)
            prefix_ids = torch.cat([prefix_ids, tok_tensor], dim=1)
            cur_input = tok_tensor if past_key_values is not None else prefix_ids

        # If the LLM ended before emitting <pose_id_2048>, anchor right after the original prompt.
        if not found_pose_begin:
            prefix_ids = input_ids

        prefix_len = int(prefix_ids.shape[1])
        pose_begin_tensor = torch.tensor([[POSE_BEGIN_TOKEN_ID]], device=llm_dev, dtype=torch.long)
        prefix_with_begin = torch.cat([prefix_ids, pose_begin_tensor], dim=1)  # (1, prefix_len + 1)

        prefix_embeds = embed_tokens(prefix_with_begin)  # (1, prefix_len + 1, H)
        pose_query_embeds = embed_tokens.weight[-NUM_POSE_TOKENS:].unsqueeze(0)  # (1, 80, H)
        full_embeds = torch.cat([prefix_embeds, pose_query_embeds], dim=1)  # (1, total_len, H)

        total_len = full_embeds.shape[1]
        attn_mask_4d = build_bidirectional_pose_mask(
            prefix_len=prefix_len,
            num_pose_tokens=NUM_POSE_TOKENS,
            dtype=embed_dtype,
            device=llm_dev,
        )
        position_ids = torch.arange(total_len, device=llm_dev, dtype=torch.long).unsqueeze(0)

        pose_out = self.llm(
            inputs_embeds=full_embeds,
            attention_mask=attn_mask_4d,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        # Slice the 80 pose-query output positions to the 2048 valid VQ codebook logits [32000..34048).
        pose_logits = pose_out.logits[
            :,
            -NUM_POSE_TOKENS:,
            POSE_CODEBOOK_OFFSET : POSE_CODEBOOK_OFFSET + POSE_CODEBOOK_SIZE,
        ]
        return sample_pose_code_indices(
            pose_logits=pose_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )  # (1, 80) on CPU

    @torch.no_grad()
    def encode_canonical_pose(self, canonical_local_rot_mats: np.ndarray) -> torch.Tensor:
        """Convert canonical (+Y up, +Z forward) `local_rot_mats` -> AMASS `Rx(+90)` -> 80 VQ codes."""
        if self.pose_vqvae is None:
            raise RuntimeError("PoseVQVAE is not loaded.")

        arr = np.asarray(canonical_local_rot_mats, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4 or arr.shape[-2:] != (3, 3) or arr.shape[1] < 22:
            raise ValueError(
                f"Expected canonical local_rot_mats shape (T, >=22, 3, 3), got {arr.shape}."
            )
        body_22 = arr[:1, :22, :, :]
        amass_22 = canonical_to_amass_rot_mats(body_22)
        rot_tensor = torch.from_numpy(amass_22)
        return self.pose_vqvae.encode(rot_tensor)  # (1, 80)

    @torch.no_grad()
    def decode_pose_codes(
        self,
        code_indices: torch.Tensor,
        ground_feet: bool = True,
    ) -> dict[str, np.ndarray]:
        """Decode `(1, 80)` VQ codes -> AMASS rotmats -> `Rx(-90)` canonical 1-frame `float32` dict."""
        if self.pose_vqvae is None:
            raise RuntimeError("PoseVQVAE is not loaded.")

        amass_rot_mats = self.pose_vqvae.decode(code_indices).detach().cpu().numpy()  # (1, 22, 3, 3)
        return canonicalize_unipose_sample(
            amass_local_rot_mats=amass_rot_mats,
            skeleton_mode=self.skeleton.skeleton_name,
            hand_pose_mode=self.hand_pose_mode,
            ground_feet=ground_feet,
        )

    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        mode: str = "text_to_pose",
        start_pose_local_rot_mats: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 0,
        ground_feet: bool = True,
    ) -> list[dict[str, np.ndarray]]:
        """Generate 1-frame canonical SMPL-H poses for `text_to_pose` or `pose_edit`."""
        if not self.is_loaded:
            raise RuntimeError("UniPoseEngine.load() must be called before generate().")
        if mode not in ("text_to_pose", "pose_edit"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'text_to_pose' or 'pose_edit'.")

        start_codes: Optional[torch.Tensor] = None
        if mode == "pose_edit":
            if start_pose_local_rot_mats is None:
                raise ValueError("start_pose_local_rot_mats is required for mode='pose_edit'.")
            start_codes = self.encode_canonical_pose(start_pose_local_rot_mats)

        samples: list[dict[str, np.ndarray]] = []
        for idx, prompt in enumerate(prompts):
            if mode == "text_to_pose":
                formatted = build_text_to_pose_prompt(prompt)
            else:
                assert start_codes is not None
                formatted = build_pose_edit_prompt(prompt, start_codes[0])

            sample_seed = None if seed is None else int(seed) + idx
            codes = self._generate_pose_codes_single(
                prompt_text=formatted,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                seed=sample_seed,
            )
            samples.append(self.decode_pose_codes(codes, ground_feet=ground_feet))
        return samples
