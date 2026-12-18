"""MoGe-2 inference worker. Runs under the runtime venv's python, NOT Blender's.

The Blender extension launches this as a subprocess:

    <runtime python> moge_worker.py --image IMG --out-dir DIR --checkpoint MODEL_PT

Writes <out-dir>/camera_params.json, <out-dir>/depth.png and
<out-dir>/depth.npy (each optionally prefixed with --prefix, e.g.
"<image stem>_" so multi-image folders stay self-identifying). The JSON
schema is consumed by camera_utils.load_camera_params().
"""

import argparse
import json
import time
from pathlib import Path

# Heavy imports dominate worker startup (~3s here); trace them so the
# timings block explains the whole subprocess wall time.
_T_MODULE = time.perf_counter()
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from moge.model.v2 import MoGeModel  # noqa: E402

try:
    import utils3d_moge as utils3d  # noqa: E402
except ImportError:
    import utils3d  # noqa: E402
_IMPORT_SECONDS = time.perf_counter() - _T_MODULE


def load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    """Read an image and convert it to a (3, H, W) tensor with RGB in [0, 1].

    Reads via bytes + imdecode: cv2.imread fails on non-ASCII paths on
    Windows (fopen uses the ANSI codepage), which broke e.g. Cyrillic
    folder names like "Лестницы 200110".
    """
    image_bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return torch.tensor(image_rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)


def save_depth_png(depth: np.ndarray, path: Path) -> None:
    """Save a depth map as a colorized 8-bit PNG (2nd..98th percentile
    stretch over the FINITE pixels). Textureless regions (overcast sky) can
    diverge to Inf/NaN in the model output; those render as the TOP color
    instead of collapsing the whole stretch to one flat color.

    Encodes to bytes and writes via Path: cv2.imwrite fails silently on
    non-ASCII paths on Windows.
    """
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        raise ValueError("depth map has no finite pixels")
    lo, hi = np.percentile(finite, [2, 98])
    depth_vis = np.clip((depth - lo) / max(hi - lo, 1e-8), 0, 1)
    depth_vis = np.where(np.isfinite(depth_vis), depth_vis, 1.0)
    ok, buf = cv2.imencode(
        ".png", cv2.applyColorMap((depth_vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
    if not ok:
        raise OSError(f"Cannot encode depth PNG: {path}")
    path.write_bytes(buf.tobytes())


def main() -> int:
    t_total = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prefix", default="",
                        help="prefix for the output file names "
                             "(e.g. '<image stem>_' keeps multi-image "
                             "folders self-identifying)")
    parser.add_argument("--device", default="auto",
                        help="auto (CUDA when available, else CPU), cuda, or cpu")
    args = parser.parse_args()

    # auto: GPU when torch finds it, else CPU - the resolved device is
    # recorded in the JSON ("device"). Explicit "cuda" fails loudly instead
    # of silently falling back (the user asked for the GPU).
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda but CUDA is unavailable "
                             "(torch.cuda.is_available() is False)")

    # Absolute paths: the worker may be launched from any cwd.
    image = args.image.expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(
            f"Cannot read image: {args.image!r} resolved to {image}, which is not a file")
    out_dir = args.out_dir.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model = MoGeModel.from_pretrained(str(checkpoint)).to(device)
    model.eval()
    model_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    image_tensor = load_image_tensor(image, device)
    image_seconds = time.perf_counter() - t0
    _, img_h, img_w = image_tensor.shape

    start = time.perf_counter()
    # MoGe's fp16 autocast region is CUDA-only in practice: on CPU,
    # conv2d receives fp16 inputs against fp32 bias and raises
    # "Input type (Half) and bias type (float) should be the same"
    # after minutes of encoder work. fp32 on CPU completes (slowly).
    output = model.infer(image_tensor, use_fp16=device.type != "cpu")
    elapsed = time.perf_counter() - start

    depth = output["depth"].detach().cpu().numpy()
    intrinsics = output["intrinsics"].detach().cpu().numpy()
    points = output["points"].detach().cpu().numpy()

    # MoGe returns normalized intrinsics (fx in width units, fy in height units,
    # cx/cy in [0, 1]); utils3d converts them to FOV in radians.
    fov_x, fov_y = utils3d.np.intrinsics_to_fov(intrinsics)

    # Stats over FINITE pixels only: textureless sky can diverge to
    # Inf/NaN; reporting it as depth would poison every consumer (median,
    # backdrop placement, sanity checks). The count rides along additively.
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        raise ValueError("MoGe-2 returned no finite depth pixels")
    pts = points[np.isfinite(points).all(axis=-1)]

    summary = {
        "image": str(image),
        "resolution": [img_w, img_h],
        "device": str(device),
        "inference_seconds": round(elapsed, 3),
        "intrinsics": intrinsics.tolist(),
        "intrinsics_px": {
            "fx": round(float(intrinsics[0, 0] * img_w), 2),
            "fy": round(float(intrinsics[1, 1] * img_h), 2),
            "cx": round(float(intrinsics[0, 2] * img_w), 2),
            "cy": round(float(intrinsics[1, 2] * img_h), 2),
        },
        "fov_x_deg": round(float(np.rad2deg(fov_x)), 2),
        "fov_y_deg": round(float(np.rad2deg(fov_y)), 2),
        "depth_m": {
            "min": round(float(finite.min()), 3),
            "median": round(float(np.median(finite)), 3),
            "max": round(float(finite.max()), 3),
            "nonfinite_pixels": int(depth.size - finite.size),
        },
        "points_range_m": {
            "x": [round(float(pts[..., 0].min()), 3), round(float(pts[..., 0].max()), 3)],
            "y": [round(float(pts[..., 1].min()), 3), round(float(pts[..., 1].max()), 3)],
            "z": [round(float(pts[..., 2].min()), 3), round(float(pts[..., 2].max()), 3)],
        },
    }

    t0 = time.perf_counter()
    prefix = args.prefix
    save_depth_png(depth, out_dir / f"{prefix}depth.png")
    # Raw float32 depth: the colormap PNG above is lossy (8-bit + percentile
    # stretch); reconstruction/anchors need the exact values in meters.
    np.save(out_dir / f"{prefix}depth.npy", depth)
    save_seconds = time.perf_counter() - t0

    # Phase timings ride along in the JSON (additive; older consumers ignore it).
    summary["timings"] = {
        "total_seconds": round(_IMPORT_SECONDS + time.perf_counter() - t_total, 3),
        "imports_seconds": round(_IMPORT_SECONDS, 3),
        "model_load_seconds": round(model_seconds, 3),
        "image_load_seconds": round(image_seconds, 3),
        "inference_seconds": round(elapsed, 3),
        "save_seconds": round(save_seconds, 3),
    }
    (out_dir / f"{prefix}camera_params.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())