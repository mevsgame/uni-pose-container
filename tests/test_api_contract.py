"""Comprehensive contract, skeleton math, PoseVQVAE, and engine tests for uni-pose-container."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ["UNIPOSE_SKIP_MODEL_LOAD"] = "1"

import api_server  # noqa: E402
from int8_model import (  # noqa: E402
    AUTO_CPU_OFFLOAD_VRAM_GIB,
    META_FILENAME,
    STATE_DICT_FILENAME,
    select_runtime_strategy,
    strip_non_lora_keys,
)
from pose_vqvae import (  # noqa: E402
    PoseVQVAE,
    load_pose_vqvae,
    torch_matrix_to_rotation_6d,
    torch_rotation_6d_to_matrix,
)
from smplh_skeleton import (  # noqa: E402
    FOOT_JOINT_INDICES,
    RX_MINUS_90,
    RX_PLUS_90,
    SMPLH_22_JOINT_NAMES,
    SMPLH_22_JOINT_PARENTS,
    SMPLH_22_REST_POSITIONS,
    SMPLH_52_JOINT_NAMES,
    SMPLH_52_JOINT_PARENTS,
    SMPLH_52_REST_POSITIONS,
    amass_to_canonical_rot_mats,
    axis_angle_to_rotation_matrix,
    canonical_to_amass_rot_mats,
    canonicalize_unipose_sample,
    compute_global_rot_mats,
    compute_posed_joints,
    get_skeleton_spec,
    ground_pose_feet,
    matrix_to_rotation_6d,
    pad_or_slice_local_rot_mats,
    rotation_6d_to_matrix,
    rotation_matrix_to_quat_xyzw,
)
from unipose_engine import (  # noqa: E402
    DEFAULT_MODEL,
    NUM_POSE_TOKENS,
    POSE_BEGIN_TOKEN_ID,
    POSE_CODEBOOK_OFFSET,
    POSE_CODEBOOK_SIZE,
    UNIPOSE_VOCAB_SIZE,
    UniPoseEngine,
    build_bidirectional_pose_mask,
    build_pose_edit_prompt,
    build_text_to_pose_prompt,
    format_pose_tokens_string,
    sample_pose_code_indices,
)


# ---------------------------------------------------------------------------
# Deterministic mock Mistral LLM + Tokenizer paired with REAL PoseVQVAE
# ---------------------------------------------------------------------------


class MockUniPoseTokenizer:
    """Minimal deterministic tokenizer matching UniPose's special token IDs."""

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        # Hash words into base vocab range [10..30000) so different prompts produce distinct IDs.
        tokens = [self.bos_token_id]
        for word in text.split():
            tok_id = 10 + (sum(ord(ch) * (idx + 1) for idx, ch in enumerate(word)) % 29000)
            tokens.append(tok_id)
        return {"input_ids": torch.tensor([tokens], dtype=torch.long)}


class MockMistralForUniPose(nn.Module):
    """Lightweight mock implementing the exact forward interface used by `UniPoseEngine`."""

    def __init__(self, vocab_size: int = UNIPOSE_VOCAB_SIZE, hidden_size: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            g = torch.Generator().manual_seed(123)
            self.embed_tokens.weight.copy_(torch.randn(vocab_size, hidden_size, generator=g) * 0.1)
        self.recorded_masks: list[torch.Tensor] = []
        self.recorded_prompts_lens: list[int] = []

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        _ = (position_ids, past_key_values, use_cache, return_dict)
        if input_ids is not None:
            # Autoregressive prefix step: emit `<pose_id_2048>` immediately.
            bs, seq_len = input_ids.shape
            logits = torch.full((bs, seq_len, self.vocab_size), -10.0, dtype=torch.float32)
            logits[:, -1, POSE_BEGIN_TOKEN_ID] = 25.0
            return SimpleNamespace(logits=logits, past_key_values=None)

        assert inputs_embeds is not None
        assert attention_mask is not None
        self.recorded_masks.append(attention_mask.detach().clone())
        bs, seq_len, _ = inputs_embeds.shape
        self.recorded_prompts_lens.append(seq_len)

        # Derive deterministic, input-sensitive logits across pose codebook [32000..34048).
        summary = inputs_embeds.to(torch.float32).sum(dim=1)  # (B, H)
        logits = torch.full((bs, seq_len, self.vocab_size), -5.0, dtype=torch.float32)
        for b in range(bs):
            base_val = int(abs(float(summary[b, 0].item())) * 1000.0) % POSE_CODEBOOK_SIZE
            for q in range(NUM_POSE_TOKENS):
                pos = seq_len - NUM_POSE_TOKENS + q
                # Create a sharp-but-non-degenerate distribution over 8 nearby codes for sampling tests.
                for offset in range(8):
                    code = (base_val + q * 7 + offset * 13) % POSE_CODEBOOK_SIZE
                    logits[b, pos, POSE_CODEBOOK_OFFSET + code] = 6.0 - 0.5 * offset
        return SimpleNamespace(logits=logits, past_key_values=None)


def _build_seeded_pose_vqvae() -> PoseVQVAE:
    torch.manual_seed(2025)
    vqvae = PoseVQVAE()
    with torch.no_grad():
        vqvae.quantizer.codebook.copy_(torch.randn_like(vqvae.quantizer.codebook) * 0.5)
    vqvae.eval()
    return vqvae


def _make_canonical_npz_bytes(num_joints: int = 22, num_frames: int = 1, seed: int = 11) -> bytes:
    rng = np.random.default_rng(seed)
    aa = rng.normal(scale=0.35, size=(num_frames, num_joints, 3)).astype(np.float32)
    local_rots = axis_angle_to_rotation_matrix(aa)
    spec = get_skeleton_spec("smplh_52" if num_joints == 52 else "smplh_22")
    rest = SMPLH_52_REST_POSITIONS[:num_joints]
    global_rots = compute_global_rot_mats(local_rots, spec.joint_parents)
    roots = np.broadcast_to(rest[0][None, :], (num_frames, 3)).copy().astype(np.float32)
    posed = compute_posed_joints(local_rots, roots, rest, spec.joint_parents, global_rots)
    buf = io.BytesIO()
    np.savez(
        buf,
        posed_joints=posed,
        root_positions=roots,
        local_rot_mats=local_rots,
        global_rot_mats=global_rots,
    )
    return buf.getvalue()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_dir = tmp_path / "outputs"
    poses_dir = tmp_path / "poses"
    monkeypatch.setenv("UNIPOSE_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("UNIPOSE_POSES_DIR", str(poses_dir))
    monkeypatch.setattr(api_server, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(api_server, "POSES_DIR", poses_dir)

    mock_llm = MockMistralForUniPose()
    mock_tok = MockUniPoseTokenizer()
    real_vqvae = _build_seeded_pose_vqvae()
    engine = UniPoseEngine(
        model_name=DEFAULT_MODEL,
        skeleton_mode="smplh_22",
        llm=mock_llm,
        tokenizer=mock_tok,
        pose_vqvae=real_vqvae,
    )
    api_server._STATE["engine"] = engine
    with TestClient(api_server.app) as test_client:
        yield test_client, engine, mock_llm, out_dir, poses_dir
    api_server._STATE["engine"] = None


# ---------------------------------------------------------------------------
# 1. Row-major rot6d, AMASS bridge, FK & foot grounding tests
# ---------------------------------------------------------------------------


def test_smplh_22_and_52_topology_and_rest_symmetry():
    assert len(SMPLH_22_JOINT_NAMES) == 22
    assert len(SMPLH_22_JOINT_PARENTS) == 22
    assert len(SMPLH_52_JOINT_NAMES) == 52
    assert len(SMPLH_52_JOINT_PARENTS) == 52
    assert SMPLH_22_JOINT_NAMES[0] == "Pelvis"
    assert SMPLH_22_JOINT_PARENTS[0] == -1
    for j in range(1, 52):
        assert 0 <= SMPLH_52_JOINT_PARENTS[j] < j

    assert SMPLH_22_REST_POSITIONS.shape == (22, 3)
    assert SMPLH_52_REST_POSITIONS.shape == (52, 3)
    # Left/right symmetry across X = 0 for hips, knees, ankles, feet, shoulders, elbows, wrists
    for l_idx, r_idx in ((1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21)):
        assert SMPLH_52_REST_POSITIONS[l_idx, 0] > 0.0
        assert np.isclose(SMPLH_52_REST_POSITIONS[l_idx, 0], -SMPLH_52_REST_POSITIONS[r_idx, 0])
        assert np.allclose(SMPLH_52_REST_POSITIONS[l_idx, 1:], SMPLH_52_REST_POSITIONS[r_idx, 1:])


def test_pytorch3d_row_major_rot6d_roundtrip_and_orthogonality():
    rng = np.random.default_rng(7)
    aa = rng.normal(scale=1.3, size=(8, 22, 3)).astype(np.float32)
    expected = axis_angle_to_rotation_matrix(aa)

    # NumPy row-major round-trip
    d6_np = matrix_to_rotation_6d(expected)
    assert d6_np.shape == (8, 22, 6)
    # Explicitly verify row-major packing: first 3 entries == row 0, next 3 == row 1
    assert np.allclose(d6_np[..., :3], expected[..., 0, :], atol=1e-6)
    assert np.allclose(d6_np[..., 3:], expected[..., 1, :], atol=1e-6)

    recovered_np = rotation_6d_to_matrix(d6_np)
    assert recovered_np.dtype == np.float32
    assert np.allclose(recovered_np, expected, atol=1e-5)

    # Verify SO(3): R^T R = I and det(R) = +1
    RtR = np.einsum("...ji,...jk->...ik", recovered_np, recovered_np)
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), RtR.shape)
    assert np.allclose(RtR, eye, atol=1e-5)
    assert np.allclose(np.linalg.det(recovered_np), 1.0, atol=1e-5)

    # Verify PyTorch implementation matches NumPy and works cleanly on BF16 inputs (computed in FP32)
    d6_pt = torch_matrix_to_rotation_6d(torch.from_numpy(expected))
    rec_pt = torch_rotation_6d_to_matrix(d6_pt.to(torch.bfloat16))
    assert rec_pt.dtype == torch.float32
    assert np.allclose(rec_pt.numpy(), expected, atol=2e-2)

    # Verify degenerate zero input still yields valid SO(3)
    deg = rotation_6d_to_matrix(np.zeros((2, 6), dtype=np.float32))
    assert np.allclose(np.linalg.det(deg), 1.0, atol=1e-5)


def test_amass_coordinate_bridge_roundtrip_and_axis_mapping():
    # Rx(+90) maps canonical +Y up -> +Z up and +Z forward -> -Y forward
    assert np.allclose(RX_PLUS_90 @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-6)
    assert np.allclose(RX_PLUS_90 @ np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), atol=1e-6)
    assert np.allclose(RX_MINUS_90 @ RX_PLUS_90, np.eye(3), atol=1e-6)

    rng = np.random.default_rng(42)
    canon = axis_angle_to_rotation_matrix(rng.normal(scale=0.9, size=(1, 22, 3)).astype(np.float32))
    amass = canonical_to_amass_rot_mats(canon)
    recovered = amass_to_canonical_rot_mats(amass)
    assert np.allclose(recovered, canon, atol=1e-6)
    # Child joints 1..21 must be untouched by root coordinate bridge
    assert np.allclose(amass[:, 1:], canon[:, 1:], atol=1e-6)


def test_fk_bone_lengths_and_foot_grounding():
    rng = np.random.default_rng(99)
    amass_rots = axis_angle_to_rotation_matrix(rng.normal(scale=0.6, size=(1, 22, 3)).astype(np.float32))
    # Stand upright by setting AMASS root = Rx(+90) -> canonical root = I
    amass_rots[0, 0] = RX_PLUS_90

    grounded = canonicalize_unipose_sample(amass_rots, skeleton_mode="smplh_22", ground_feet=True)
    ungrounded = canonicalize_unipose_sample(amass_rots, skeleton_mode="smplh_22", ground_feet=False)

    assert grounded["posed_joints"].shape == (1, 22, 3)
    assert grounded["root_positions"].shape == (1, 3)
    assert grounded["local_rot_mats"].shape == (1, 22, 3, 3)
    assert grounded["global_rot_mats"].shape == (1, 22, 3, 3)
    for arr in grounded.values():
        assert arr.dtype == np.float32

    # Minimum foot Y must be exactly 0.0 when ground_feet=True
    min_foot_y = float(np.min(grounded["posed_joints"][0, list(FOOT_JOINT_INDICES), 1]))
    assert np.isclose(min_foot_y, 0.0, atol=1e-6)
    assert np.allclose(grounded["posed_joints"][0, 0], grounded["root_positions"][0], atol=1e-6)

    # All bone lengths must match neutral rest bone lengths identically under arbitrary rotations
    for j in range(1, 22):
        p = SMPLH_22_JOINT_PARENTS[j]
        rest_len = np.linalg.norm(SMPLH_22_REST_POSITIONS[j] - SMPLH_22_REST_POSITIONS[p])
        posed_len = np.linalg.norm(grounded["posed_joints"][0, j] - grounded["posed_joints"][0, p])
        assert np.isclose(posed_len, rest_len, atol=1e-5)

    # Ungrounded keeps rest pelvis height
    assert np.allclose(ungrounded["root_positions"][0], SMPLH_22_REST_POSITIONS[0], atol=1e-6)

    # Ground helper directly
    shifted_p, shifted_r = ground_pose_feet(ungrounded["posed_joints"], ungrounded["root_positions"])
    assert np.allclose(shifted_p, grounded["posed_joints"], atol=1e-6)
    assert np.allclose(shifted_r, grounded["root_positions"], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Real PoseVQVAE shape, SO(3), and checkpoint compatibility tests
# ---------------------------------------------------------------------------


def test_pose_vqvae_encode_decode_forward_and_ckpt_loading(tmp_path: Path):
    vqvae = _build_seeded_pose_vqvae()
    assert vqvae.codebook_size == 2048
    assert vqvae.token_num == 80
    assert vqvae.num_joints == 22

    # Verify encode/decode/forward shapes and SO(3) outputs
    rng = np.random.default_rng(5)
    rots = torch.from_numpy(axis_angle_to_rotation_matrix(rng.normal(scale=0.5, size=(2, 22, 3))))
    codes = vqvae.encode(rots)
    assert codes.shape == (2, 80)
    assert codes.dtype == torch.long
    assert int(codes.min()) >= 0 and int(codes.max()) < 2048

    decoded = vqvae.decode(codes)
    assert decoded.shape == (2, 22, 3, 3)
    assert decoded.dtype == torch.float32
    dets = torch.linalg.det(decoded)
    assert torch.allclose(dets, torch.ones_like(dets), atol=1e-4)

    fwd = vqvae(rots)
    assert fwd["pred_body_pose_rotmat"].shape == (2, 22, 3, 3)
    assert fwd["code_idx"].shape == (2, 80)
    assert torch.equal(fwd["code_idx"], codes)

    # Verify Lightning `best_MPJPE.ckpt`-style checkpoint loading (with extra body_model & loss keys)
    fake_ckpt = {
        "state_dict": {
            **vqvae.state_dict(),
            "body_model.v_template": torch.zeros(10, 3),
            "loss.weight": torch.tensor(1.0),
        }
    }
    ckpt_path = tmp_path / "best_MPJPE.ckpt"
    torch.save(fake_ckpt, ckpt_path)

    reloaded = load_pose_vqvae(ckpt_path, device="cpu", dtype=torch.float32)
    reloaded_decoded = reloaded.decode(codes)
    assert torch.allclose(reloaded_decoded, decoded, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Bidirectional attention mask, sampling, int8 helpers & engine tests
# ---------------------------------------------------------------------------


def test_bidirectional_pose_mask_and_seeded_sampling():
    prefix_len = 12
    mask = build_bidirectional_pose_mask(prefix_len=prefix_len, num_pose_tokens=80)
    total_len = prefix_len + 1 + 80
    assert mask.shape == (1, 1, total_len, total_len)

    m = mask[0, 0]
    # Prefix tokens are strictly causal
    assert m[0, 0] == 0.0
    assert m[0, 1] < -1e20
    # <pose_id_2048> at index `prefix_len` attends to prefix + itself, NOT to the 80 queries
    assert torch.all(m[prefix_len, : prefix_len + 1] == 0.0)
    assert torch.all(m[prefix_len, prefix_len + 1 :] < -1e20)
    # All 80 pose queries attend to full prefix + <pose_id_2048> + bidirectionally to ALL 80 queries
    assert torch.all(m[prefix_len + 1 :, :] == 0.0)

    # Seeded sampling determinism & diversity
    g = torch.Generator().manual_seed(77)
    logits = torch.randn(1, 80, 2048, generator=g)
    greedy_a = sample_pose_code_indices(logits, temperature=0.0)
    greedy_b = sample_pose_code_indices(logits, temperature=0.0)
    assert torch.equal(greedy_a, greedy_b)
    assert torch.equal(greedy_a, logits.argmax(dim=-1))

    s1_a = sample_pose_code_indices(logits, temperature=0.9, top_p=0.9, top_k=50, seed=1234)
    s1_b = sample_pose_code_indices(logits, temperature=0.9, top_p=0.9, top_k=50, seed=1234)
    s2 = sample_pose_code_indices(logits, temperature=0.9, top_p=0.9, top_k=50, seed=5678)
    assert torch.equal(s1_a, s1_b)
    assert not torch.equal(s1_a, s2)


def test_int8_model_helpers_and_low_vram_auto_cpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # strip_non_lora_keys removes base_model.model. prefix and filters vision/mm_projector weights
    raw = {
        "base_model.model.model.embed_tokens.weight": torch.zeros(34132, 8),
        "base_model.model.lm_head.weight": torch.zeros(34132, 8),
        "base_model.model.model.mm_projector.0.weight": torch.zeros(8, 8),
    }
    valid = {"model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}
    stripped = strip_non_lora_keys(raw, valid)
    assert set(stripped.keys()) == {"model.embed_tokens.weight", "lm_head.weight"}

    # Strategy: explicit default int8 with missing cache -> auto-build on first boot
    monkeypatch.delenv("MOTION_QUANT", raising=False)
    monkeypatch.delenv("MOTION_BACKEND", raising=False)
    monkeypatch.delenv("UNIPOSE_LLM_DEVICE", raising=False)
    empty_cache = tmp_path / "empty_cache"
    strat_default = select_runtime_strategy(cache_dir=empty_cache, requested_device="xpu:0")
    assert strat_default["mode"] == "int8_gpu"
    assert strat_default["llm_device"] == "xpu:0"
    assert strat_default["auto_build_cache"] is True

    # Strategy: explicit bf16 on GPU
    strat_bf16 = select_runtime_strategy(
        cache_dir=empty_cache,
        requested_device="cuda:0",
        quant="bf16",
    )
    assert strat_bf16["mode"] == "bf16_gpu"
    assert strat_bf16["llm_device"] == "cuda:0"
    assert strat_bf16["auto_build_cache"] is False

    # Strategy: INT8 cache present -> INT8 on 12 GiB GPU without rebuild
    int8_cache = tmp_path / "int8_cache"
    int8_cache.mkdir()
    (int8_cache / STATE_DICT_FILENAME).write_bytes(b"stub")
    (int8_cache / "config.json").write_text("{}", encoding="utf-8")
    (int8_cache / META_FILENAME).write_text("{}", encoding="utf-8")
    strat_int8 = select_runtime_strategy(cache_dir=int8_cache, requested_device="xpu:0", quant="int8")
    assert strat_int8["mode"] == "int8_gpu"
    assert strat_int8["int8_llm"] is True
    assert strat_int8["llm_device"] == "xpu:0"
    assert strat_int8["auto_build_cache"] is False


def test_engine_text_to_pose_and_pose_edit_with_mock_llm():
    mock_llm = MockMistralForUniPose()
    engine = UniPoseEngine(
        skeleton_mode="smplh_22",
        llm=mock_llm,
        tokenizer=MockUniPoseTokenizer(),
        pose_vqvae=_build_seeded_pose_vqvae(),
    )

    # Prompt formatting sanity
    assert build_text_to_pose_prompt("walking").startswith("[INST] Could you generate the SMPL pose")
    pose_str = format_pose_tokens_string([0, 42, 2047])
    assert pose_str == "<pose_id_2048><pose_id_0><pose_id_42><pose_id_2047><pose_id_2049>"
    assert "<pose_id_2048>" in build_pose_edit_prompt("raise left hand", [1] * 80)

    # text_to_pose
    res = engine.generate(["a person waving"], mode="text_to_pose", seed=42, temperature=0.8)
    assert len(res) == 1
    assert res[0]["posed_joints"].shape == (1, 22, 3)
    assert len(mock_llm.recorded_masks) == 1
    assert mock_llm.recorded_masks[0].ndim == 4

    # pose_edit accepting 52-joint input (auto-sliced to 22 + Rx(+90) -> PoseVQVAE.encode)
    with np.load(io.BytesIO(_make_canonical_npz_bytes(num_joints=52, num_frames=1))) as src:
        start_52 = src["local_rot_mats"]
    edited = engine.generate(
        ["raise both arms"],
        mode="pose_edit",
        start_pose_local_rot_mats=start_52,
        seed=7,
        temperature=0.5,
    )
    assert len(edited) == 1
    assert edited[0]["local_rot_mats"].shape == (1, 22, 3, 3)
    assert np.isclose(np.min(edited[0]["posed_joints"][0, list(FOOT_JOINT_INDICES), 1]), 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. FastAPI `motion-api/v1` endpoint, headers, error & /poses CRUD tests
# ---------------------------------------------------------------------------


def test_health_loading_and_ready_and_skeleton_contract(client):
    test_client, engine, _, _, _ = client

    # Ready state
    resp = test_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["api_version"] == "1.0"
    assert body["provider"] == "uni-pose"
    assert body["model"] == "unipose-mistral-7b"
    assert body["available_models"] == ["unipose-mistral-7b"]
    assert body["fps"] == 30.0
    assert body["num_joints"] == 22
    for key in ("status", "api_version", "provider", "model", "device", "backend", "gpu", "fps", "num_joints"):
        assert body[key] is not None

    caps = body["capabilities"]
    assert caps["modes"] == ["text_to_pose", "pose_edit"]
    assert caps["default_mode"] == "text_to_pose"
    assert caps["formats"] == ["npz", "links", "json"]
    assert caps["supports_prompt"] is True
    assert caps["supports_multi_prompt"] is False
    assert caps["supports_seed"] is True
    assert caps["supports_num_samples"] is True
    assert caps["supports_steps"] is False
    assert caps["supports_cfg"] is False
    assert caps["supports_post_processing"] is False
    assert caps["supports_poses"] is True
    assert caps["supports_pose_sequence"] is False
    assert caps["supports_constraints"] is False
    assert caps["supports_bvh"] is False
    assert caps["min_frames"] == 1
    assert caps["max_frames"] == 1
    assert caps["default_num_frames"] == 1
    assert caps["default_steps"] is None
    assert caps["extra_params"] == ["temperature", "top_p", "top_k", "ground_feet"]

    # Skeleton matches health
    skel_resp = test_client.get("/skeleton")
    assert skel_resp.status_code == 200
    skel = skel_resp.json()
    assert skel["skeleton_name"] == "smplh_22"
    assert skel["num_joints"] == body["num_joints"] == 22
    assert skel["fps"] == 30.0
    assert skel["root_idx"] == 0
    assert skel["joint_names"] == list(SMPLH_22_JOINT_NAMES)
    assert skel["joint_parents"] == list(SMPLH_22_JOINT_PARENTS)
    assert skel["coordinate_system"] == {
        "up_axis": "pos_y",
        "forward_axis": "pos_z",
        "handedness": "right",
        "units_to_metres": 1.0,
    }

    # Loading state -> 200 on /health (non-null fields) and 503 on /generate
    api_server._STATE["engine"] = None
    try:
        loading = test_client.get("/health").json()
        assert loading["status"] == "loading"
        for key in ("status", "api_version", "provider", "model", "device", "backend", "gpu", "fps", "num_joints"):
            assert loading[key] is not None
        gen_503 = test_client.post("/generate", json={"prompt": "standing"})
        assert gen_503.status_code == 503
    finally:
        api_server._STATE["engine"] = engine


def test_generate_default_npz_links_json_headers_and_batch(client):
    test_client, _, _, out_dir, _ = client

    # 1. Default format == "npz" (single HTTP call)
    resp = test_client.post("/generate", json={"prompt": "a person standing upright", "filename": "hero_idle"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/octet-stream"
    for h in (
        "X-Generation-Time-Ms",
        "X-Motion-Provider",
        "X-Motion-Model",
        "X-Motion-Fps",
        "X-Motion-Num-Frames",
        "X-Motion-Skeleton",
    ):
        assert h in resp.headers
    assert resp.headers["X-Motion-Provider"] == "uni-pose"
    assert resp.headers["X-Motion-Model"] == "unipose-mistral-7b"
    assert resp.headers["X-Motion-Fps"] == "30.0"
    assert resp.headers["X-Motion-Num-Frames"] == "1"
    assert resp.headers["X-Motion-Skeleton"] == "smplh_22"

    with np.load(io.BytesIO(resp.content), allow_pickle=False) as data:
        assert set(data.files) == {"posed_joints", "root_positions", "local_rot_mats", "global_rot_mats"}
        assert data["posed_joints"].shape == (1, 22, 3)
        assert data["root_positions"].shape == (1, 3)
        assert data["local_rot_mats"].shape == (1, 22, 3, 3)
        assert data["global_rot_mats"].shape == (1, 22, 3, 3)
        for k in data.files:
            assert data[k].dtype == np.float32

    # 2. format="links" + /files + /files/{filename}
    links_resp = test_client.post(
        "/generate",
        json={"prompt": "a person crouching", "format": "links", "filename": "crouch_01"},
    )
    assert links_resp.status_code == 200
    assert links_resp.headers["X-Motion-Provider"] == "uni-pose"
    links = links_resp.json()
    assert links["provider"] == "uni-pose"
    assert links["num_frames"] == 1
    assert links["bvh_url"] is None and links["local_bvh"] is None
    assert (out_dir / links["local_npz"]).is_file()

    files_resp = test_client.get("/files")
    assert files_resp.status_code == 200
    assert "crouch_01.npz" in files_resp.json()["files"]

    dl_resp = test_client.get("/files/crouch_01.npz")
    assert dl_resp.status_code == 200
    assert test_client.get("/files/missing.npz").status_code == 404
    assert test_client.get("/files/bad.txt").status_code == 400

    # 3. format="json" + num_samples=2 with seeded sampling
    json_resp = test_client.post(
        "/generate",
        json={
            "prompt": "a person jumping",
            "format": "json",
            "num_samples": 2,
            "seed": 100,
            "options": {"temperature": 0.8, "top_p": 0.9, "top_k": 8, "ground_feet": True},
        },
    )
    assert json_resp.status_code == 200
    assert json_resp.headers["X-Motion-Num-Frames"] == "1"
    jdata = json_resp.json()
    assert jdata["num_samples"] == 2
    assert len(jdata["samples"]) == 2
    assert len(jdata["samples"][0]["local_rot_quats_xyzw"]) == 1
    assert len(jdata["samples"][0]["local_rot_quats_xyzw"][0]) == 22

    # Batch > 1 with format="npz" -> 400
    batch_npz = test_client.post("/generate", json={"prompt": "test", "num_samples": 2, "format": "npz"})
    assert batch_npz.status_code == 400


def test_generate_unsupported_feature_and_validation_errors(client):
    test_client, _, _, _, _ = client

    cases = [
        ({"mode": "text_to_motion", "prompt": "walk"}, "mode"),
        ({"prompt": "walk", "format": "bvh"}, "bvh"),
        ({"prompt": "walk", "options": {"include_bvh": True}}, "bvh"),
        ({"prompt": "walk", "format": "fbx"}, "format"),
        ({"mode": "text_to_pose", "prompt": "walk", "start_pose": "idle"}, "poses"),
        ({"mode": "pose_edit", "prompt": "walk", "start_pose": "idle", "end_pose": "idle"}, "poses"),
        ({"prompt": "walk", "context_poses": ["idle"]}, "pose_sequence"),
        ({"prompt": "walk", "target_poses": ["idle"]}, "pose_sequence"),
        ({"prompt": "walk", "constraints": [{"type": "root2d"}]}, "constraints"),
        ({"prompt": "walk", "multi_prompt": True}, "multi_prompt"),
        ({"prompt": "walk", "steps": 20}, "steps"),
        ({"prompt": "walk", "diffusion_steps": 20}, "steps"),
        ({"prompt": "walk", "cfg_weight": 5.0}, "cfg"),
        ({"prompt": "walk", "cfg_scale": 5.0}, "cfg"),
        ({"prompt": "walk", "post_processing": True}, "post_processing"),
    ]
    for payload, expected_feature in cases:
        resp = test_client.post("/generate", json=payload)
        assert resp.status_code == 400, f"Expected 400 for {payload}, got {resp.status_code}: {resp.text}"
        assert resp.json().get("unsupported_feature") == expected_feature

    # num_frames != 1 -> 400
    assert test_client.post("/generate", json={"prompt": "stand", "num_frames": 30}).status_code == 400
    assert test_client.post("/generate", json={"prompt": "stand", "duration": 2.0}).status_code == 400
    # pose_edit missing start_pose -> 400
    assert test_client.post("/generate", json={"mode": "pose_edit", "prompt": "raise arm"}).status_code == 400
    # pose_edit missing file -> 404
    assert (
        test_client.post(
            "/generate",
            json={"mode": "pose_edit", "prompt": "raise arm", "start_pose": "nonexistent"},
        ).status_code
        == 404
    )


def test_poses_crud_22_and_52_joints_and_pose_edit_end_to_end(client):
    test_client, _, _, out_dir, _ = client

    # Initially empty
    assert test_client.get("/poses").json()["poses"] == []

    # Upload 22-joint .npz
    npz_22 = _make_canonical_npz_bytes(num_joints=22, num_frames=3, seed=1)
    up22 = test_client.post(
        "/poses/upload",
        data={"name": "stance_22", "frame": "1"},
        files={"file": ("stance_22.npz", npz_22, "application/octet-stream")},
    )
    assert up22.status_code == 200
    assert up22.json()["name"] == "stance_22"
    assert up22.json()["num_joints"] == 22
    assert up22.json()["num_frames"] == 1

    # Upload 52-joint .npz (e.g. from SMPL-H 52 container)
    npz_52 = _make_canonical_npz_bytes(num_joints=52, num_frames=2, seed=2)
    up52 = test_client.post(
        "/poses/upload",
        data={"name": "stance_52", "frame": "0"},
        files={"file": ("stance_52.npz", npz_52, "application/octet-stream")},
    )
    assert up52.status_code == 200
    assert up52.json()["num_joints"] == 52

    # Save pose via POST /poses from /data/outputs/
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clip.npz").write_bytes(npz_52)
    saved = test_client.post("/poses", json={"name": "from_output", "file": "clip.npz", "frame": 1})
    assert saved.status_code == 200
    assert saved.json()["num_joints"] == 52

    listed = test_client.get("/poses").json()["poses"]
    assert {p["name"] for p in listed} == {"stance_22", "stance_52", "from_output"}

    # Run pose_edit with BOTH 22-joint (string ref) and 52-joint ({file, frame} ref)
    edit_22 = test_client.post(
        "/generate",
        json={
            "mode": "pose_edit",
            "prompt": "bend both knees slightly",
            "start_pose": "stance_22",
            "seed": 12,
            "options": {"temperature": 0.5},
        },
    )
    assert edit_22.status_code == 200
    assert edit_22.headers["X-Motion-Skeleton"] == "smplh_22"
    with np.load(io.BytesIO(edit_22.content), allow_pickle=False) as d22:
        assert d22["posed_joints"].shape == (1, 22, 3)

    edit_52 = test_client.post(
        "/generate",
        json={
            "mode": "pose_edit",
            "prompt": "raise right arm",
            "start_pose": {"file": "stance_52", "frame": 0},
            "format": "json",
        },
    )
    assert edit_52.status_code == 200
    assert edit_52.json()["mode"] == "pose_edit"
    assert edit_52.json()["num_frames"] == 1

    # Delete poses and confirm 404 on second delete
    assert test_client.delete("/poses/stance_22").status_code == 200
    assert test_client.delete("/poses/stance_22").status_code == 404
    remaining = {p["name"] for p in test_client.get("/poses").json()["poses"]}
    assert remaining == {"stance_52", "from_output"}


def test_pad_or_slice_smplh_52_hand_modes():
    eye_22 = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 22, 3, 3)).copy()
    padded_id = pad_or_slice_local_rot_mats(eye_22, skeleton_mode="smplh_52", hand_pose_mode="identity")
    padded_mean = pad_or_slice_local_rot_mats(eye_22, skeleton_mode="smplh_52", hand_pose_mode="neutral_mean")
    assert padded_id.shape == (1, 52, 3, 3)
    assert padded_mean.shape == (1, 52, 3, 3)
    assert np.allclose(padded_id[0, 22:], np.eye(3), atol=1e-6)
    assert not np.allclose(padded_mean[0, 22:], np.eye(3), atol=1e-3)
    sliced = pad_or_slice_local_rot_mats(padded_mean, skeleton_mode="smplh_22")
    assert np.allclose(sliced, eye_22, atol=1e-6)


def test_real_mistral_for_causal_lm_bidirectional_pose_decode(tmp_path: Path):
    transformers = pytest.importorskip("transformers")
    from int8_model import build_mistral_config_from_llava_json

    llava_cfg_dir = tmp_path / "llava_base"
    llava_cfg_dir.mkdir()
    (llava_cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llava_mistral",
                "vocab_size": 32000,
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "rope_theta": 1000000.0,
                "sliding_window": None,
                "mm_vision_tower": "openai/clip-vit-large-patch14-336",
            }
        ),
        encoding="utf-8",
    )
    parsed_cfg = build_mistral_config_from_llava_json(llava_cfg_dir)
    assert parsed_cfg.model_type == "mistral"
    assert parsed_cfg.vocab_size == 32000

    for attn_impl in ("sdpa", "eager"):
        tiny_cfg = transformers.MistralConfig(
            vocab_size=UNIPOSE_VOCAB_SIZE,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            sliding_window=None,
            attn_implementation=attn_impl,
        )
        model = transformers.MistralForCausalLM(tiny_cfg).eval()
        engine = UniPoseEngine(
            llm=model,
            tokenizer=MockUniPoseTokenizer(),
            pose_vqvae=_build_seeded_pose_vqvae(),
        )
        out = engine.generate(["a person balancing on one leg"], mode="text_to_pose", seed=7, temperature=0.6)
        assert len(out) == 1
        assert out[0]["posed_joints"].shape == (1, 22, 3)
        assert out[0]["local_rot_mats"].shape == (1, 22, 3, 3)
        assert np.isclose(np.min(out[0]["posed_joints"][0, list(FOOT_JOINT_INDICES), 1]), 0.0, atol=1e-6)


def test_explicit_motion_quant_and_backend_strategy(tmp_path: Path, monkeypatch):
    from int8_model import resolve_motion_backend, resolve_motion_quant, select_runtime_strategy

    monkeypatch.delenv("MOTION_QUANT", raising=False)
    monkeypatch.delenv("MOTION_BACKEND", raising=False)
    assert resolve_motion_quant() == "int8"

    monkeypatch.setenv("MOTION_QUANT", "bf16")
    monkeypatch.setenv("MOTION_BACKEND", "nvidia")
    assert resolve_motion_quant() == "bf16"
    assert resolve_motion_backend("auto") == "cuda:0"
    strat = select_runtime_strategy(cache_dir=tmp_path, requested_device="auto")
    assert strat["mode"] == "bf16_gpu"
    assert strat["quantization"] == "bf16"
    assert strat["llm_device"] == "cuda:0"

    monkeypatch.setenv("MOTION_QUANT", "int8")
    monkeypatch.setenv("MOTION_BACKEND", "xpu")
    strat_int8 = select_runtime_strategy(cache_dir=tmp_path, requested_device="auto")
    assert strat_int8["mode"] == "int8_gpu"
    assert strat_int8["quantization"] == "int8"
    assert strat_int8["llm_device"] == "xpu:0"
    assert strat_int8["auto_build_cache"] is True

    monkeypatch.setenv("MOTION_QUANT", "int4")
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        select_runtime_strategy(cache_dir=tmp_path, requested_device="auto")

    monkeypatch.setenv("MOTION_BACKEND", "cuda")
    strat_int4 = select_runtime_strategy(cache_dir=tmp_path, int4_cache_dir=tmp_path, requested_device="auto")
    assert strat_int4["mode"] == "int4_gpu"
    assert strat_int4["auto_build_cache"] is True

    monkeypatch.setenv("MOTION_QUANT", "cpu")
    strat_cpu = select_runtime_strategy(cache_dir=tmp_path, requested_device="auto")
    assert strat_cpu["mode"] == "bf16_cpu"
    assert strat_cpu["llm_device"] == "cpu"

    monkeypatch.setenv("MOTION_QUANT", "int6")
    with pytest.raises(ValueError, match="Unsupported MOTION_QUANT"):
        resolve_motion_quant()


def test_health_exposes_quantization(client):
    test_client, _, _, _, engine = client
    health = test_client.get("/health").json()
    assert health["quantization"] in ("bf16", "int8", "int4", "cpu")
    assert health["startup"]["stage"] == "ready"
    assert health["startup"]["error"] is None

    # Loading & error startup heartbeat states
    orig_engine = api_server._STATE["engine"]
    try:
        api_server._STATE["engine"] = None
        api_server._set_startup("downloading", "Downloading Mistral-7B...")
        h_load = test_client.get("/health").json()
        assert h_load["status"] == "loading"
        assert h_load["startup"]["stage"] == "downloading"
        assert "Downloading" in h_load["startup"]["message"]
        assert test_client.post("/generate", json={"prompt": "standing"}).status_code == 503

        api_server._set_startup("error", "Startup failed: disk full", error="disk full")
        h_err = test_client.get("/health").json()
        assert h_err["status"] == "error"
        assert h_err["startup"]["error"] == "disk full"
        r_err = test_client.post("/generate", json={"prompt": "standing"})
        assert r_err.status_code == 503
        assert "disk full" in r_err.json()["detail"]
    finally:
        api_server._STATE["engine"] = orig_engine
        api_server._set_startup("ready", "Ready")


