# uni-pose-container

Self-contained container runtime and `motion-api/v1` HTTP server for **UniPose** (*"UniPose: A Unified Multimodal Framework for Human Pose Comprehension, Generation and Editing"*, CVPR 2025 Highlight, [`VIPL-VISMOD/UniPose`](https://github.com/VIPL-VISMOD/UniPose)).

Supports **single-frame 3D human pose generation (`text_to_pose`)** and **instruction-driven 3D pose editing (`pose_edit`)** on both **Intel Arc XPU** (including 12 GB Arc B580 via TorchAO INT8) and **NVIDIA CUDA**, without `llava`, `flash-attn`, `bitsandbytes`, `deepspeed`, `chumpy`, or gated `SMPLH_NEUTRAL.npz` body-model files.

## Highlights

- **Pure PyTorch + Modern `transformers.MistralForCausalLM`**: Vendors UniPose's 22-joint `PoseVQVAE` (`TokenHMREncoder` + `TokenHMRDecoder` + `QuantizeEMAReset`) and implements the 80-token bidirectional-mask parallel pose decoding loop directly on `MistralForCausalLM`.
- **Fixes upstream GitHub #4**: Loads base `liuhaotian/llava-v1.6-mistral-7b` (`vocab=32000`), resizes embeddings to `34132`, strips `base_model.model.` from `non_lora_trainables.bin`, and merges `L-yiheng/UniPose` PEFT LoRA (`r=64`).
- **Fits in 12 GB VRAM (Arc B580 XPU / RTX 3060+ CUDA)**: TorchAO `Int8WeightOnlyConfig()` keeps `embed_tokens` and `lm_head` in BF16 while quantizing transformer linear layers (~8.2–8.5 GB total VRAM). Automatically falls back to CPU offload for BF16 Mistral-7B when GPU VRAM < 18 GiB and no INT8 cache exists.
- **Canonical `motion-api/v1` Wire Contract**:
  - `GET /health`, `GET /skeleton`, `POST /generate` (default `format="npz"`), `GET /files`, `GET /files/{filename}`, and full `/poses` CRUD accepting both `smplh_22` (22-joint) and `smplh_52` (52-joint) `.npz` archives.
  - Bridges UniPose's AMASS root convention (`+Z` up, `-Y` forward) to canonical `+Y` up, `+Z` forward, right-handed meters via `Rx(-90°)` on output and `Rx(+90°)` on `pose_edit` input.
  - Analytical forward kinematics with neutral SMPL-H rest offsets and optional pelvis foot grounding (`options.ground_feet`, default `true`).
  - Supports deterministic greedy decoding (`temperature=0.0`) or seeded `temperature` / `top_p` / `top_k` sampling over the 80 pose-token logits `[32000..34048)`.

## Quick Start

All weights are **ungated** (no `HF_TOKEN` required):
- `L-yiheng/UniPose` (~948 MB)
- `liuhaotian/llava-v1.6-mistral-7b` (~15.1 GB safetensors)
- `pose_vqvae/best_MPJPE.ckpt` (~143 MiB, Google Drive ID `1S0khLj-45asaGFqAYYrw_iQ0hniqjL5j`)

```bash
# 1. Build container image (auto-detects xpu or cuda)
./uni-pose-ctl build

# 2. Download models + build cached TorchAO INT8 Mistral-7B (~7.8 GiB on disk, ~8.5 GiB VRAM)
./uni-pose-ctl build-int8

# (Optional: download raw models only without INT8 quantization)
./uni-pose-ctl download-models

# 3. Start the HTTP API server on port 8003
./uni-pose-ctl serve

# 4. Check server readiness
./uni-pose-ctl health
```

### Docker / Podman Compose

```bash
# Intel Arc XPU
podman compose --profile xpu up --build

# NVIDIA CUDA
docker compose --profile cuda up --build
```

### CLI Generation & Editing

```bash
# Text-to-pose -> ./data/outputs/archer.npz
./uni-pose-ctl generate "a person drawing a bow and arrow" --output archer

# Pose-edit starting from an existing canonical 22- or 52-joint .npz
./uni-pose-ctl generate "raise both arms overhead" \
  --start-pose /data/outputs/archer.npz \
  --temperature 0.7 --seed 42 --output archer_edited
```

### HTTP Example

```bash
# Single HTTP call returning canonical 1-frame float32 .npz
curl -sS -X POST http://127.0.0.1:8003/generate \
  -H "Content-Type: application/json" \
  -d '{"mode":"text_to_pose","prompt":"a person crouching in a ready stance"}' \
  --output crouch.npz
```

See [API.md](./API.md) for the complete `motion-api/v1` endpoint specification.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `UNIPOSE_BACKEND` | auto (`xpu`/`cuda`) | Force container backend in `uni-pose-ctl` |
| `UNIPOSE_PORT` | `8003` | HTTP server port |
| `UNIPOSE_SKELETON` | `smplh_22` | Output skeleton (`smplh_22` or `smplh_52`) |
| `UNIPOSE_HAND_POSE_MODE` | `identity` | Hand joint pose when `smplh_52` (`identity` or `neutral_mean`) |
| `UNIPOSE_INT8_GPU` | `1` | Use cached TorchAO INT8 Mistral-7B on GPU (`0` disables) |
| `UNIPOSE_LLM_DEVICE` | auto | Force `cpu` or `gpu` placement for Mistral-7B |
| `LOCAL_CACHE` | `false` | Skip online Hugging Face / Google Drive checks |
| `HF_TOKEN` | *(optional)* | Optional Hugging Face token (all UniPose repos are ungated) |

## License

Apache-2.0 — see [LICENSE](./LICENSE). Upstream UniPose weights and code are released under Apache-2.0 by VIPL-VISMOD.
