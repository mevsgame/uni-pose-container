# UniPose Container HTTP API (`motion-api/v1`)

Default address: `http://127.0.0.1:8003` (configurable via `UNIPOSE_PORT`).

## Coordinate System & Skeleton

- **Skeleton**: `smplh_22` (22 SMPL-H body joints, default) or `smplh_52` (52 SMPL-H joints when `UNIPOSE_SKELETON=smplh_52`).
- **Coordinate System**: `+Y` up (`pos_y`), `+Z` forward (`pos_z`), right-handed, metres (`units_to_metres: 1.0`).
- **Coordinate Bridge**: UniPose's `PoseVQVAE` operates in AMASS space (`+Z` up, `-Y` forward). This server left-multiplies joint `0` (`Pelvis`) by `Rx(-90°)` on output and by `Rx(+90°)` on `pose_edit` input, so all `.npz` inputs and outputs share the canonical `+Y` up, `+Z` forward frame.
- **Rotation Convention**: `PoseVQVAE` uses PyTorch3D **row-major** 6D rotations (computed in `float32`). All exported `.npz` archives store full `float32` `3x3` SO(3) rotation matrices.

---

## `GET /health`

Returns server status, hardware/VRAM telemetry, and `motion-api/v1` capability advertisement. All fields are non-null in both `loading` and `ready` states (except `capabilities.default_steps: null`).

```json
{
  "status": "ready",
  "api_version": "1.0",
  "provider": "uni-pose",
  "model": "unipose-mistral-7b",
  "available_models": ["unipose-mistral-7b"],
  "device": "xpu:0",
  "backend": "xpu",
  "gpu": "Intel(R) Arc(TM) B580 Graphics",
  "int8_llm": true,
  "fps": 30.0,
  "num_joints": 22,
  "vram_allocated_mb": 8412.0,
  "vram_total_mb": 12288.0,
  "capabilities": {
    "modes": ["text_to_pose", "pose_edit"],
    "default_mode": "text_to_pose",
    "formats": ["npz", "links", "json"],
    "supports_prompt": true,
    "supports_multi_prompt": false,
    "supports_seed": true,
    "supports_num_samples": true,
    "supports_steps": false,
    "supports_cfg": false,
    "supports_post_processing": false,
    "supports_poses": true,
    "supports_pose_sequence": false,
    "supports_constraints": false,
    "supports_bvh": false,
    "min_frames": 1,
    "max_frames": 1,
    "default_num_frames": 1,
    "default_steps": null,
    "extra_params": ["temperature", "top_p", "top_k", "ground_feet"]
  }
}
```

---

## `GET /skeleton`

Returns exact skeleton topology matching `/health`'s `num_joints`.

```json
{
  "skeleton_name": "smplh_22",
  "fps": 30.0,
  "num_joints": 22,
  "root_idx": 0,
  "joint_names": ["Pelvis", "L_Hip", "R_Hip", "..."],
  "joint_parents": [-1, 0, 0, "..."],
  "coordinate_system": {
    "up_axis": "pos_y",
    "forward_axis": "pos_z",
    "handedness": "right",
    "units_to_metres": 1.0
  },
  "constraint_types": [],
  "end_effector_presets": {}
}
```

---

## `POST /generate`

Generates one or more single-frame (`T = 1`) 3D poses.

### Request Schema

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | `"text_to_pose" \| "pose_edit"` | `"text_to_pose"` | Generation mode |
| `prompt` | `string \| null` | `null` | Text description or edit instruction |
| `prompts` | `string[] \| null` | `null` | Batch of independent prompts (mutually exclusive with `prompt`) |
| `num_frames` | `1 \| null` | `1` | Must be `1` or omitted (any other value returns HTTP `400`) |
| `num_samples` | `int` (`1..16`) | `1` | Number of samples per prompt |
| `seed` | `int \| null` | `null` | RNG seed for sampling when `options.temperature > 0` |
| `start_pose` | `string \| {"file": string, "frame": int} \| null` | `null` | Required for `mode="pose_edit"`, rejected in `text_to_pose` |
| `options` | `object` | `{}` | `temperature` (`0.0`), `top_p` (`0.9`), `top_k` (`0`), `ground_feet` (`true`) |
| `format` | `"npz" \| "links" \| "json"` | `"npz"` | Response format |
| `filename` | `string \| null` | auto | Output filename stem |

### Response Headers (all successful formats)

- `X-Generation-Time-Ms`: float string
- `X-Motion-Provider`: `"uni-pose"`
- `X-Motion-Model`: `"unipose-mistral-7b"`
- `X-Motion-Fps`: `"30.0"`
- `X-Motion-Num-Frames`: `"1"`
- `X-Motion-Skeleton`: `"smplh_22"` (or `"smplh_52"`)

### Canonical `.npz` Arrays (`float32`, strictly numeric)

- `posed_joints`: `(1, J, 3)` world-space joint positions in metres
- `root_positions`: `(1, 3)` pelvis world position in metres
- `local_rot_mats`: `(1, J, 3, 3)` local SO(3) rotation matrices
- `global_rot_mats`: `(1, J, 3, 3)` world SO(3) rotation matrices

### Error Handling

- **HTTP `503`**: Model is still loading.
- **HTTP `400` with `{"detail": "...", "unsupported_feature": "<name>"}`**: Unsupported `mode`, `bvh`/`include_bvh`, `format`, `start_pose` in `text_to_pose`, `end_pose`, `context_poses`/`target_poses`, `constraints`, `multi_prompt`, `steps`/`diffusion_steps`, `cfg_weight`/`cfg_scale`, or `post_processing`.
- **HTTP `400`**: Missing prompt, missing `start_pose` in `pose_edit`, `num_frames != 1`, `format="npz"` with `batch_size > 1`, or invalid options.
- **HTTP `404`**: Referenced `start_pose` does not exist.

---

## Files & Reference Poses Endpoints

### `GET /files`
Lists generated `.npz` files in `/data/outputs`.

### `GET /files/{filename}`
Downloads a generated `.npz` file from `/data/outputs` (safe filename validation).

### `GET /poses`
Lists saved reference poses in `/data/poses`:
```json
{"poses_dir": "/data/poses", "poses": [{"name": "idle", "file": "idle.npz", "num_frames": 1, "num_joints": 22}]}
```

### `POST /poses`
Extracts a frame from a file in `/data/outputs` or `/data/poses` and saves it under `/data/poses/{name}.npz`. Accepts both `smplh_22` (22-joint) and `smplh_52` (52-joint) `.npz` archives.
```json
{"name": "archer", "file": "archer_out.npz", "frame": 0}
```

### `POST /poses/upload`
Multipart form upload (`name`, `file`, optional `frame=0`). Accepts both 22-joint and 52-joint `.npz` archives containing `local_rot_mats` (missing `posed_joints`/`root_positions`/`global_rot_mats` are filled via analytical FK).

### `DELETE /poses/{name}`
Deletes `/data/poses/{name}.npz` (`404` if missing).
