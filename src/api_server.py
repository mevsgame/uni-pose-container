"""FastAPI server implementing the canonical `motion-api/v1` contract for UniPose."""

from __future__ import annotations

import io
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from smplh_skeleton import (
    FPS,
    compute_global_rot_mats,
    compute_posed_joints,
    get_rest_positions,
    get_skeleton_spec,
    rotation_matrix_to_quat_xyzw,
)
from unipose_engine import AVAILABLE_MODELS, DEFAULT_MODEL, UniPoseEngine

API_VERSION = "1.0"
PROVIDER_ID = "uni-pose"

OUTPUT_DIR = Path(os.environ.get("UNIPOSE_OUTPUT_DIR") or "/data/outputs")
POSES_DIR = Path(os.environ.get("UNIPOSE_POSES_DIR") or "/data/poses")

_POSE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def _get_output_dir(create: bool = True) -> Path:
    out_dir = Path(os.environ.get("UNIPOSE_OUTPUT_DIR") or str(OUTPUT_DIR))
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _get_poses_dir(create: bool = True) -> Path:
    poses_dir = Path(os.environ.get("UNIPOSE_POSES_DIR") or str(POSES_DIR))
    if create:
        poses_dir.mkdir(parents=True, exist_ok=True)
    return poses_dir


_STATE: dict[str, Any] = {
    "engine": None,
    "configured_model": os.environ.get("UNIPOSE_MODEL") or DEFAULT_MODEL,
    "skeleton_mode": os.environ.get("UNIPOSE_SKELETON") or "smplh_22",
    "lock": threading.Lock(),
}


class UnsupportedFeatureError(Exception):
    """Raised when a client requests a feature not supported by UniPose."""

    def __init__(self, detail: str, unsupported_feature: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.unsupported_feature = unsupported_feature
        self.status_code = status_code


class BadRequestError(Exception):
    """Raised for invalid request payloads (HTTP 400)."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class NotFoundError(Exception):
    """Raised when a referenced file or pose does not exist (HTTP 404)."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _capabilities_dict() -> dict[str, Any]:
    return {
        "modes": ["text_to_pose", "pose_edit"],
        "default_mode": "text_to_pose",
        "formats": ["npz", "links", "json"],
        "supports_prompt": True,
        "supports_multi_prompt": False,
        "supports_seed": True,
        "supports_num_samples": True,
        "supports_steps": False,
        "supports_cfg": False,
        "supports_post_processing": False,
        "supports_poses": True,
        "supports_pose_sequence": False,
        "supports_constraints": False,
        "supports_bvh": False,
        "min_frames": 1,
        "max_frames": 1,
        "default_num_frames": 1,
        "default_steps": None,
        "extra_params": ["temperature", "top_p", "top_k", "ground_feet"],
    }


def _active_skeleton():
    engine = _STATE.get("engine")
    if engine is not None:
        return engine.skeleton
    return get_skeleton_spec(_STATE["skeleton_mode"])


_STARTUP_LOCK = threading.Lock()
_STARTUP: dict[str, Any] = {
    "stage": "initializing",
    "message": "Starting server...",
    "started_at": time.monotonic(),
    "error": None,
}


def _set_startup(stage: str, message: str, error: Optional[str] = None) -> None:
    with _STARTUP_LOCK:
        _STARTUP["stage"] = stage
        _STARTUP["message"] = message
        _STARTUP["error"] = error


def _startup_snapshot() -> dict[str, Any]:
    with _STARTUP_LOCK:
        return {
            "stage": _STARTUP["stage"],
            "message": _STARTUP["message"],
            "elapsed_secs": round(max(0.0, time.monotonic() - float(_STARTUP["started_at"])), 1),
            "error": _STARTUP["error"],
        }


def _background_load_engine() -> None:
    try:
        t0 = time.perf_counter()
        _set_startup("initializing", "Initializing UniPose engine...")
        engine = UniPoseEngine(
            model_name=_STATE["configured_model"],
            skeleton_mode=_STATE["skeleton_mode"],
        )
        engine.load(status_cb=_set_startup)
        _STATE["engine"] = engine
        _set_startup("ready", "Ready")
        print(
            f"[uni-pose-api] Loaded {engine.model_id} on {engine.device} "
            f"(int8_llm={engine.int8_llm}, skeleton={engine.skeleton.skeleton_name}) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    except Exception as exc:
        _set_startup("error", f"Startup failed: {exc}", error=str(exc))
        print(f"[uni-pose-api] Startup failed: {exc}", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("UNIPOSE_SKIP_MODEL_LOAD", "0") == "1" or _STATE.get("engine") is not None:
        if _STATE.get("engine") is not None:
            _set_startup("ready", "Ready")
        yield
        return

    _get_output_dir(create=True)
    _get_poses_dir(create=True)
    with _STARTUP_LOCK:
        _STARTUP["started_at"] = time.monotonic()
    _set_startup("initializing", "Starting UniPose background loader...")
    loader = threading.Thread(target=_background_load_engine, name="unipose-loader", daemon=True)
    loader.start()
    yield
    _STATE["engine"] = None


app = FastAPI(
    title="UniPose 3D Pose Generation & Editing API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(UnsupportedFeatureError)
async def _unsupported_feature_handler(_request: Request, exc: UnsupportedFeatureError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "unsupported_feature": exc.unsupported_feature,
        },
    )


@app.exception_handler(BadRequestError)
async def _bad_request_handler(_request: Request, exc: BadRequestError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


@app.exception_handler(NotFoundError)
async def _not_found_handler(_request: Request, exc: NotFoundError):
    return JSONResponse(
        status_code=404,
        content={"detail": exc.detail},
    )


class PoseRef(BaseModel):
    file: str = Field(..., description="Saved pose name or output .npz filename.")
    frame: int = Field(0, description="Frame index to extract (default 0).")


class SavePoseRequest(BaseModel):
    name: str = Field(..., description="Pose identifier to save under /poses.")
    file: str = Field(..., description="Source .npz filename in /data/outputs or /data/poses.")
    frame: int = Field(0, description="Frame index to extract from the source .npz.")


class GenerateRequest(BaseModel):
    mode: Optional[str] = Field(
        None,
        description="Generation mode: 'text_to_pose' (default) or 'pose_edit'.",
    )
    prompt: Optional[str] = Field(None, description="Single text prompt describing or editing the pose.")
    prompts: Optional[list[str]] = Field(None, description="Batch of independent text prompts.")
    multi_prompt: Optional[bool] = Field(
        None,
        description="Unsupported sequential prompt stitching (rejected with 400 if True).",
    )
    duration: Optional[float] = Field(None, description="Unsupported unless corresponding to 1 frame.")
    durations: Optional[list[float]] = Field(None, description="Unsupported unless all entries correspond to 1 frame.")
    num_frames: Optional[Union[int, list[int]]] = Field(
        None,
        description="Must be 1 (or omitted) for UniPose single-frame static poses.",
    )
    num_samples: int = Field(1, ge=1, le=16, description="Number of pose samples to generate.")
    seed: Optional[int] = Field(None, description="Optional RNG seed (used when temperature > 0).")
    steps: Optional[int] = Field(None, description="Unsupported by UniPose (returns HTTP 400).")
    diffusion_steps: Optional[int] = Field(None, description="Unsupported by UniPose (returns HTTP 400).")
    cfg_weight: Optional[Union[float, list[float]]] = Field(
        None,
        description="Unsupported by UniPose (returns HTTP 400).",
    )
    cfg_scale: Optional[Union[float, list[float]]] = Field(
        None,
        description="Unsupported by UniPose (returns HTTP 400).",
    )
    post_processing: Optional[bool] = Field(
        None,
        description="Unsupported by UniPose (returns HTTP 400).",
    )
    start_pose: Optional[Union[str, PoseRef]] = Field(
        None,
        description="Source pose for mode='pose_edit' (saved pose name or {file, frame}).",
    )
    end_pose: Optional[Any] = Field(None, description="Unsupported by UniPose (returns HTTP 400).")
    context_poses: Optional[list[Any]] = Field(None, description="Unsupported by UniPose (returns HTTP 400).")
    target_poses: Optional[list[Any]] = Field(None, description="Unsupported by UniPose (returns HTTP 400).")
    constraints: Optional[list[dict[str, Any]]] = Field(
        None,
        description="Unsupported by UniPose (returns HTTP 400).",
    )
    options: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider options: temperature (float=0.0), top_p (float=0.9), top_k (int=0), ground_feet (bool=True).",
    )
    format: str = Field(
        "npz",
        description="Output format: 'npz' (default, direct binary), 'links', or 'json'.",
    )
    filename: Optional[str] = Field(None, description="Optional filename stem for output files.")


def _sanitize_stem(raw: Optional[str]) -> str:
    if raw:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw.strip())[:64].strip("_")
        if cleaned:
            return cleaned
    return f"pose_{int(time.time())}_{uuid.uuid4().hex[:6]}"


def _validate_pose_name(raw: str) -> str:
    name = raw.strip()
    if name.endswith(".npz"):
        name = name[:-4]
    if not _POSE_NAME_RE.match(name) or ".." in name:
        raise BadRequestError(
            "Invalid pose name: use 1-64 alphanumeric, '.', '_', or '-' characters."
        )
    return name


def _serialize_npz_bytes(sample: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(
        buf,
        posed_joints=np.ascontiguousarray(sample["posed_joints"], dtype=np.float32),
        root_positions=np.ascontiguousarray(sample["root_positions"], dtype=np.float32),
        local_rot_mats=np.ascontiguousarray(sample["local_rot_mats"], dtype=np.float32),
        global_rot_mats=np.ascontiguousarray(sample["global_rot_mats"], dtype=np.float32),
    )
    return buf.getvalue()


def _motion_headers(
    gen_ms: float,
    model_id: str,
    fps: float,
    num_frames: int,
    skeleton_name: str,
) -> dict[str, str]:
    return {
        "X-Generation-Time-Ms": f"{gen_ms:.1f}",
        "X-Motion-Provider": PROVIDER_ID,
        "X-Motion-Model": model_id,
        "X-Motion-Fps": f"{fps:.1f}",
        "X-Motion-Num-Frames": str(int(num_frames)),
        "X-Motion-Skeleton": skeleton_name,
    }


def _extract_canonical_pose_frame(npz_bytes_or_path: bytes | Path, frame: int = 0) -> dict[str, np.ndarray]:
    """Load an `.npz` file (22-joint `smplh_22` or 52-joint `smplh_52`) and extract 1 canonical frame."""
    try:
        if isinstance(npz_bytes_or_path, bytes):
            archive = np.load(io.BytesIO(npz_bytes_or_path), allow_pickle=False)
        else:
            archive = np.load(npz_bytes_or_path, allow_pickle=False)
    except Exception as exc:
        raise BadRequestError(f"Failed to read .npz archive: {exc}") from exc

    with archive:
        if "local_rot_mats" not in archive:
            raise BadRequestError("Pose .npz must contain 'local_rot_mats' array.")

        raw_local = np.asarray(archive["local_rot_mats"], dtype=np.float32)
        if raw_local.ndim == 3:
            raw_local = raw_local[None, ...]
        if raw_local.ndim != 4 or raw_local.shape[-2:] != (3, 3):
            raise BadRequestError(
                f"Expected 'local_rot_mats' shape (T, J, 3, 3) or (J, 3, 3), got {raw_local.shape}."
            )

        num_frames, num_joints = raw_local.shape[0], raw_local.shape[1]
        if num_joints not in (22, 52):
            raise BadRequestError(
                f"Unsupported skeleton joint count {num_joints}; expected 22 (smplh_22) or 52 (smplh_52)."
            )
        if num_frames == 0:
            raise BadRequestError("Pose .npz contains zero frames.")
        if frame < -num_frames or frame >= num_frames:
            raise BadRequestError(
                f"Frame index {frame} out of range for pose with {num_frames} frame(s)."
            )

        local_frame = np.ascontiguousarray(raw_local[frame : frame + 1], dtype=np.float32)
        if local_frame.shape[0] == 0:
            local_frame = np.ascontiguousarray(raw_local[frame][None, ...], dtype=np.float32)

        spec = get_skeleton_spec("smplh_52" if num_joints == 52 else "smplh_22")
        rest = get_rest_positions(spec.skeleton_name)

        if "global_rot_mats" in archive:
            raw_global = np.asarray(archive["global_rot_mats"], dtype=np.float32)
            if raw_global.ndim == 3:
                raw_global = raw_global[None, ...]
            global_frame = np.ascontiguousarray(raw_global[frame][None, ...], dtype=np.float32)
        else:
            global_frame = compute_global_rot_mats(local_frame, spec.joint_parents)

        if "root_positions" in archive:
            raw_root = np.asarray(archive["root_positions"], dtype=np.float32)
            if raw_root.ndim == 1:
                raw_root = raw_root[None, ...]
            root_frame = np.ascontiguousarray(raw_root[frame][None, ...], dtype=np.float32)
        else:
            root_frame = np.ascontiguousarray(rest[0][None, :], dtype=np.float32)

        if "posed_joints" in archive:
            raw_posed = np.asarray(archive["posed_joints"], dtype=np.float32)
            if raw_posed.ndim == 2:
                raw_posed = raw_posed[None, ...]
            posed_frame = np.ascontiguousarray(raw_posed[frame][None, ...], dtype=np.float32)
        else:
            posed_frame = compute_posed_joints(
                local_rot_mats=local_frame,
                root_positions=root_frame,
                rest_positions=rest,
                joint_parents=spec.joint_parents,
                global_rot_mats=global_frame,
            )

    return {
        "posed_joints": posed_frame,
        "root_positions": root_frame,
        "local_rot_mats": local_frame,
        "global_rot_mats": global_frame,
    }


def _resolve_safe_npz_path(file_ref: str) -> Path:
    """Resolve a pose name or filename inside `/data/poses` or `/data/outputs` safely."""
    cleaned = file_ref.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise BadRequestError(f"Invalid pose/file reference: {file_ref!r}.")

    poses_dir = _get_poses_dir(create=False).resolve()
    out_dir = _get_output_dir(create=False).resolve()
    filename = cleaned if cleaned.endswith(".npz") else f"{cleaned}.npz"

    candidates = [
        (poses_dir, poses_dir / filename),
        (out_dir, out_dir / filename),
    ]
    for root, candidate in candidates:
        resolved = candidate.resolve()
        if resolved.parent == root and resolved.is_file():
            return resolved

    raise NotFoundError(f"Pose or file not found: {file_ref!r}.")


def _resolve_start_pose_local_rot_mats(start_pose: Union[str, PoseRef]) -> np.ndarray:
    if isinstance(start_pose, str):
        ref_file = start_pose
        frame = 0
    else:
        ref_file = start_pose.file
        frame = int(start_pose.frame)

    target = _resolve_safe_npz_path(ref_file)
    pose = _extract_canonical_pose_frame(target, frame=frame)
    return pose["local_rot_mats"]


def _validate_single_frame(req: GenerateRequest) -> int:
    provided = sum(x is not None for x in (req.duration, req.durations, req.num_frames))
    if provided > 1:
        raise BadRequestError("Provide at most one of 'duration', 'durations', or 'num_frames'.")

    if req.num_frames is not None:
        values = req.num_frames if isinstance(req.num_frames, list) else [req.num_frames]
        if not values or any(int(v) != 1 for v in values):
            raise BadRequestError(
                "UniPose only supports single-frame static poses ('num_frames' must be 1)."
            )
        return 1

    if req.duration is not None:
        if req.duration <= 0 or int(round(req.duration * FPS)) != 1:
            raise BadRequestError(
                "UniPose only supports single-frame static poses (num_frames == 1)."
            )
        return 1

    if req.durations is not None:
        if not req.durations or any(d <= 0 or int(round(d * FPS)) != 1 for d in req.durations):
            raise BadRequestError(
                "UniPose only supports single-frame static poses (num_frames == 1)."
            )
        return 1

    return 1


def _resolve_prompts(req: GenerateRequest) -> list[str]:
    if req.prompt is not None and req.prompts is not None:
        raise BadRequestError("Provide either 'prompt' or 'prompts', not both.")
    if req.prompt is None and req.prompts is None:
        raise BadRequestError("A non-empty 'prompt' or 'prompts' is required.")

    if req.prompt is not None:
        cleaned = req.prompt.strip()
        if not cleaned:
            raise BadRequestError("'prompt' must be non-empty.")
        return [cleaned] * req.num_samples

    assert req.prompts is not None
    cleaned_list = [p.strip() for p in req.prompts if isinstance(p, str) and p.strip()]
    if len(cleaned_list) != len(req.prompts) or not cleaned_list:
        raise BadRequestError("'prompts' must be a non-empty list of non-empty strings.")
    if len(cleaned_list) == 1:
        return [cleaned_list[0]] * req.num_samples
    if req.num_samples == 1:
        return cleaned_list
    return [p for p in cleaned_list for _ in range(req.num_samples)]


def _parse_sampling_options(options: dict[str, Any]) -> tuple[float, float, int, bool]:
    try:
        temperature = float(options.get("temperature", 0.0))
        top_p = float(options.get("top_p", 0.9))
        top_k = int(options.get("top_k", 0))
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid sampling option type: {exc}") from exc

    if temperature < 0.0:
        raise BadRequestError("'options.temperature' must be >= 0.0.")
    if not (0.0 < top_p <= 1.0):
        raise BadRequestError("'options.top_p' must be in (0.0, 1.0].")
    if top_k < 0:
        raise BadRequestError("'options.top_k' must be >= 0.")

    ground_feet = bool(options.get("ground_feet", True))
    return temperature, top_p, top_k, ground_feet


@app.get("/health")
def health() -> dict[str, Any]:
    engine = _STATE.get("engine")
    skeleton = _active_skeleton()
    startup = _startup_snapshot()
    if engine is None:
        status = "error" if startup["error"] is not None else "loading"
        return {
            "status": status,
            "api_version": API_VERSION,
            "provider": PROVIDER_ID,
            "model": _STATE["configured_model"],
            "available_models": list(AVAILABLE_MODELS),
            "device": "cpu",
            "backend": "cpu",
            "gpu": "error" if status == "error" else "loading",
            "int8_llm": False,
            "quantization": os.environ.get("MOTION_QUANT") or "int8",
            "fps": skeleton.fps,
            "num_joints": skeleton.num_joints,
            "vram_allocated_mb": 0.0,
            "vram_total_mb": 0.0,
            "startup": startup,
            "capabilities": _capabilities_dict(),
        }

    alloc_mb, total_mb, gpu_name = engine.vram_stats()
    return {
        "status": "ready",
        "api_version": API_VERSION,
        "provider": PROVIDER_ID,
        "model": engine.model_id,
        "available_models": list(AVAILABLE_MODELS),
        "device": engine.device,
        "backend": engine.backend,
        "gpu": gpu_name,
        "int8_llm": bool(engine.int8_llm),
        "quantization": getattr(engine, "quantization", "int8"),
        "fps": skeleton.fps,
        "num_joints": skeleton.num_joints,
        "vram_allocated_mb": round(alloc_mb, 1),
        "vram_total_mb": round(total_mb, 1),
        "startup": {
            "stage": "ready",
            "message": "Ready",
            "elapsed_secs": startup["elapsed_secs"],
            "error": None,
        },
        "capabilities": _capabilities_dict(),
    }


@app.get("/skeleton")
def skeleton() -> dict[str, Any]:
    return _active_skeleton().to_api_dict()


@app.post("/generate")
def generate(req: GenerateRequest, request: Request) -> Response:
    engine = _STATE.get("engine")
    if engine is None:
        startup = _startup_snapshot()
        detail = (
            f"Startup failed: {startup['error']}"
            if startup["error"] is not None
            else f"Model is still loading ({startup['stage']}): {startup['message']}"
        )
        return JSONResponse(
            status_code=503,
            content={"detail": detail},
        )

    mode = req.mode if req.mode is not None else "text_to_pose"
    if mode not in ("text_to_pose", "pose_edit"):
        raise UnsupportedFeatureError(
            f"Unsupported mode {mode!r}. UniPose supports 'text_to_pose' and 'pose_edit'.",
            unsupported_feature="mode",
        )
    if req.format == "bvh" or bool(req.options.get("include_bvh", False)):
        raise UnsupportedFeatureError(
            "UniPose container does not support BVH export.",
            unsupported_feature="bvh",
        )
    if req.format not in ("npz", "links", "json"):
        raise UnsupportedFeatureError(
            f"Unsupported format {req.format!r}. Supported formats: npz, links, json.",
            unsupported_feature="format",
        )
    if req.multi_prompt is True or req.options.get("multi_prompt") is True:
        raise UnsupportedFeatureError(
            "UniPose does not support sequential multi-prompt stitching.",
            unsupported_feature="multi_prompt",
        )
    if req.context_poses or req.target_poses:
        raise UnsupportedFeatureError(
            "UniPose does not support context_poses/target_poses sequence conditioning.",
            unsupported_feature="pose_sequence",
        )
    if req.constraints:
        raise UnsupportedFeatureError(
            "UniPose does not support kinematic constraints.",
            unsupported_feature="constraints",
        )
    if req.end_pose is not None:
        raise UnsupportedFeatureError(
            "UniPose does not support end_pose conditioning.",
            unsupported_feature="poses",
        )
    if mode == "text_to_pose" and req.start_pose is not None:
        raise UnsupportedFeatureError(
            "start_pose is only supported in mode='pose_edit', not 'text_to_pose'.",
            unsupported_feature="poses",
        )
    if req.steps is not None or req.diffusion_steps is not None:
        raise UnsupportedFeatureError(
            "UniPose is an autoregressive LLM + VQ-VAE model and does not support diffusion steps.",
            unsupported_feature="steps",
        )
    if req.cfg_weight is not None or req.cfg_scale is not None:
        raise UnsupportedFeatureError(
            "UniPose does not support classifier-free guidance (cfg_weight / cfg_scale).",
            unsupported_feature="cfg",
        )
    if req.post_processing is not None:
        raise UnsupportedFeatureError(
            "UniPose does not support temporal post_processing (use options.ground_feet instead).",
            unsupported_feature="post_processing",
        )

    _validate_single_frame(req)
    prompt_list = _resolve_prompts(req)
    batch_size = len(prompt_list)
    if req.format == "npz" and batch_size > 1:
        raise BadRequestError(
            "format='npz' only supports single-sample requests (batch_size == 1); "
            "use format='links' or format='json' for multiple samples."
        )

    start_pose_rot_mats: Optional[np.ndarray] = None
    if mode == "pose_edit":
        if req.start_pose is None:
            raise BadRequestError("'start_pose' is required when mode='pose_edit'.")
        start_pose_rot_mats = _resolve_start_pose_local_rot_mats(req.start_pose)

    temperature, top_p, top_k, ground_feet = _parse_sampling_options(req.options)

    t0 = time.perf_counter()
    with _STATE["lock"]:
        samples = engine.generate(
            prompts=prompt_list,
            mode=mode,
            start_pose_local_rot_mats=start_pose_rot_mats,
            seed=req.seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            ground_feet=ground_feet,
        )
    gen_ms = (time.perf_counter() - t0) * 1000.0

    spec = engine.skeleton
    actual_frames = int(samples[0]["posed_joints"].shape[0])
    headers = _motion_headers(
        gen_ms=gen_ms,
        model_id=engine.model_id,
        fps=spec.fps,
        num_frames=actual_frames,
        skeleton_name=spec.skeleton_name,
    )
    stem = _sanitize_stem(req.filename)

    if req.format == "npz":
        npz_bytes = _serialize_npz_bytes(samples[0])
        return Response(
            content=npz_bytes,
            media_type="application/octet-stream",
            headers={
                **headers,
                "Content-Disposition": f'attachment; filename="{stem}.npz"',
            },
        )

    if req.format == "links":
        out_dir = _get_output_dir(create=True)
        base_url = str(request.base_url).rstrip("/")

        if batch_size == 1:
            npz_name = f"{stem}.npz"
            (out_dir / npz_name).write_bytes(_serialize_npz_bytes(samples[0]))
            payload = {
                "id": stem,
                "provider": PROVIDER_ID,
                "model": engine.model_id,
                "mode": mode,
                "prompt": prompt_list[0],
                "fps": spec.fps,
                "num_frames": actual_frames,
                "generation_time_ms": round(gen_ms, 1),
                "npz_url": f"{base_url}/files/{npz_name}",
                "local_npz": npz_name,
                "bvh_url": None,
                "local_bvh": None,
            }
            return JSONResponse(content=payload, headers=headers)

        sample_entries = []
        for idx, sample in enumerate(samples):
            s_id = f"{stem}_{idx:02d}"
            npz_name = f"{s_id}.npz"
            (out_dir / npz_name).write_bytes(_serialize_npz_bytes(sample))
            sample_entries.append(
                {
                    "sample_index": idx,
                    "id": s_id,
                    "num_frames": int(sample["posed_joints"].shape[0]),
                    "npz_url": f"{base_url}/files/{npz_name}",
                    "local_npz": npz_name,
                    "bvh_url": None,
                    "local_bvh": None,
                }
            )
        payload = {
            "id": stem,
            "provider": PROVIDER_ID,
            "model": engine.model_id,
            "mode": mode,
            "prompts": prompt_list,
            "fps": spec.fps,
            "num_samples": batch_size,
            "generation_time_ms": round(gen_ms, 1),
            "samples": sample_entries,
        }
        return JSONResponse(content=payload, headers=headers)

    # format == "json"
    def _sample_to_json_arrays(sample: dict[str, np.ndarray]) -> dict[str, Any]:
        quats = rotation_matrix_to_quat_xyzw(sample["local_rot_mats"])
        return {
            "root_positions": np.round(sample["root_positions"], 5).tolist(),
            "posed_joints": np.round(sample["posed_joints"], 5).tolist(),
            "local_rot_quats_xyzw": np.round(quats, 5).tolist(),
        }

    if batch_size == 1:
        payload = {
            "id": stem,
            "provider": PROVIDER_ID,
            "model": engine.model_id,
            "mode": mode,
            "prompt": prompt_list[0],
            "fps": spec.fps,
            "num_frames": actual_frames,
            "generation_time_ms": round(gen_ms, 1),
            "joint_names": list(spec.joint_names),
            "joint_parents": list(spec.joint_parents),
            **_sample_to_json_arrays(samples[0]),
        }
        return JSONResponse(content=payload, headers=headers)

    sample_payloads = [
        {
            "sample_index": idx,
            "id": f"{stem}_{idx:02d}",
            "num_frames": int(sample["posed_joints"].shape[0]),
            **_sample_to_json_arrays(sample),
        }
        for idx, sample in enumerate(samples)
    ]
    payload = {
        "id": stem,
        "provider": PROVIDER_ID,
        "model": engine.model_id,
        "mode": mode,
        "prompts": prompt_list,
        "fps": spec.fps,
        "num_samples": batch_size,
        "generation_time_ms": round(gen_ms, 1),
        "joint_names": list(spec.joint_names),
        "joint_parents": list(spec.joint_parents),
        "samples": sample_payloads,
    }
    return JSONResponse(content=payload, headers=headers)


@app.get("/files")
def list_files() -> dict[str, Any]:
    out_dir = _get_output_dir(create=True)
    files = sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.suffix == ".npz")
    return {"output_dir": str(out_dir), "files": files}


@app.get("/files/{filename}")
def download_file(filename: str) -> Response:
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".npz"):
        raise BadRequestError("Invalid filename.")
    out_dir = _get_output_dir(create=False).resolve()
    target = (out_dir / filename).resolve()
    if target.parent != out_dir or not target.is_file():
        return JSONResponse(status_code=404, content={"detail": f"File not found: {filename}"})
    return FileResponse(path=target, media_type="application/octet-stream", filename=filename)


@app.get("/poses")
def list_poses() -> dict[str, Any]:
    poses_dir = _get_poses_dir(create=True)
    entries = []
    for path in sorted(poses_dir.glob("*.npz")):
        num_frames = 1
        num_joints = 22
        try:
            with np.load(path, allow_pickle=False) as data:
                if "local_rot_mats" in data:
                    shape = data["local_rot_mats"].shape
                    if len(shape) == 4:
                        num_frames, num_joints = int(shape[0]), int(shape[1])
                    elif len(shape) == 3:
                        num_frames, num_joints = 1, int(shape[0])
        except Exception:
            pass
        entries.append(
            {
                "name": path.stem,
                "file": path.name,
                "num_frames": num_frames,
                "num_joints": num_joints,
            }
        )
    return {"poses_dir": str(poses_dir), "poses": entries}


@app.post("/poses")
def save_pose(req: SavePoseRequest) -> dict[str, Any]:
    safe_name = _validate_pose_name(req.name)
    src_path = _resolve_safe_npz_path(req.file)
    pose = _extract_canonical_pose_frame(src_path, frame=req.frame)

    poses_dir = _get_poses_dir(create=True)
    dest = poses_dir / f"{safe_name}.npz"
    dest.write_bytes(_serialize_npz_bytes(pose))
    num_joints = int(pose["local_rot_mats"].shape[1])
    return {
        "name": safe_name,
        "file": dest.name,
        "num_frames": 1,
        "num_joints": num_joints,
        "source_file": src_path.name,
        "frame": req.frame,
    }


@app.post("/poses/upload")
async def upload_pose(
    name: str = Form(...),
    file: UploadFile = File(...),
    frame: int = Form(0),
) -> dict[str, Any]:
    safe_name = _validate_pose_name(name)
    raw_bytes = await file.read()
    if not raw_bytes:
        raise BadRequestError("Uploaded file is empty.")

    pose = _extract_canonical_pose_frame(raw_bytes, frame=int(frame))
    poses_dir = _get_poses_dir(create=True)
    dest = poses_dir / f"{safe_name}.npz"
    dest.write_bytes(_serialize_npz_bytes(pose))
    num_joints = int(pose["local_rot_mats"].shape[1])
    return {
        "name": safe_name,
        "file": dest.name,
        "num_frames": 1,
        "num_joints": num_joints,
        "frame": int(frame),
    }


@app.delete("/poses/{name}")
def delete_pose(name: str) -> dict[str, Any]:
    safe_name = _validate_pose_name(name)
    poses_dir = _get_poses_dir(create=False).resolve()
    target = (poses_dir / f"{safe_name}.npz").resolve()
    if target.parent != poses_dir or not target.is_file():
        raise NotFoundError(f"Pose not found: {safe_name!r}.")
    target.unlink()
    return {"deleted": safe_name}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("UNIPOSE_HOST") or "0.0.0.0"
    port = int(os.environ.get("UNIPOSE_PORT") or "8003")
    uvicorn.run(app, host=host, port=port)
